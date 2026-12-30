"""Exact 6D rigid/semi-rigid monomer-COM Euler/Jacobi dimer PES sampler for CoChem-TORQ.

Implements Pipeline 6.0.0 intermolecular dimer sampling in exact Jacobi/Euler
coordinates ``q = (R, theta1, phi1, theta2, phi2, chi)`` with optional internal
monomer torsion ``tau_int`` (e.g., HCOOH O-H torsion for 6D ``S02 HCOOH···OCS``):

- Automatic linear-rotor roll-degeneracy reduction:
  * ``linear x linear`` (e.g., ``S01 H2···OCS``) -> 4D ``(R, theta1, theta2, chi)``
  * ``asym x linear`` (e.g., ``S02 HCOOH···OCS``) -> 5D rigid
    ``(R, theta1, phi1, theta2, chi)`` or 6D semi-rigid with ``tau_int``
  * ``asym x asym`` (e.g., ``HCOOH···SO2``, ``HCOOH···H2S``) -> full 6D
    ``(R, theta1, phi1, theta2, phi2, chi)``
- Exact point-group symmetry detection and canonicalization
  (``D_inf_h``, ``C_inf_v``, ``C2v``, ``Cs``, ``C1``) deterministically pruning
  redundant proper-rotation, global-mirror, and homodimer-exchange orientations.
- Exact van der Waals interatomic clash mask
  (``d_ij >= scale * (r_vdw_i + r_vdw_j)``).
- Stratified deterministic Sobol / Halton / Latin Hypercube sampling using
  Haar-uniform ``cos(theta)`` measure across radial shells.
- Active-learning ``F3A`` / ``F3B`` / ``F3C`` 2D slice export to provenance-rich
  JSON and multi-frame ``.xyz`` files.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import qmc

try:
    from cochem_torq.adaptive_pes_frame import (
        ATOMIC_MASSES_AMU,
        atomic_masses_from_symbols,
        build_principal_frame,
        compute_com,
        compute_inertia_tensor,
    )
except ImportError:  # pragma: no cover - direct src/cochem_torq import fallback
    from adaptive_pes_frame import (  # type: ignore[no-redef]
        ATOMIC_MASSES_AMU,
        atomic_masses_from_symbols,
        build_principal_frame,
        compute_com,
        compute_inertia_tensor,
    )

# ---------------------------------------------------------------------------
# Pipeline 6.0.0 Constants & van der Waals Radii (Bondi / Mantina, Angstroms)
# ---------------------------------------------------------------------------

MATRIX_VERSION_ID: str = "2026.12.21-v6.0.0-plus-invariant"
ORCA_VERSION: str = "7.0.0"
COCHEM_GCP_COMPUTE_FROZEN: int = 1
GRID_SCHEMA_ID: str = "cochem-torq-6d-pes-grid/1"

VDW_RADII_ANGSTROM: dict[str, float] = {
    "H": 1.20,
    "D": 1.20,
    "HE": 1.40,
    "LI": 1.82,
    "BE": 1.53,
    "B": 1.92,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "NE": 1.54,
    "NA": 2.27,
    "MG": 1.73,
    "AL": 1.84,
    "SI": 2.10,
    "P": 1.80,
    "S": 1.80,
    "CL": 1.75,
    "AR": 1.88,
    "K": 2.75,
    "CA": 2.31,
    "BR": 1.85,
    "KR": 2.02,
    "I": 1.98,
    "XE": 2.16,
}

RotorClass = Literal["atom", "linear", "symmetric_top", "asymmetric_top"]
PointGroupLabel = Literal["K_h", "D_inf_h", "C_inf_v", "C2v", "Cs", "C1"]
SamplerMethod = Literal["sobol", "halton", "lhs"]
SliceId = Literal["F3A", "F3B", "F3C"]

_ALL_DOF_NAMES: tuple[str, ...] = (
    "R",
    "theta1",
    "phi1",
    "theta2",
    "phi2",
    "chi",
    "tau_int",
)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InternalTorsionSpec:
    """Optional internal dihedral coordinate applied to one monomer (semi-rigid 6D)."""

    monomer_index: Literal[1, 2]
    dihedral_indices: tuple[int, int, int, int]
    moving_atom_indices: tuple[int, ...] | None = None
    range_deg: tuple[float, float] = (0.0, 360.0)
    label: str = "tau_int"


@dataclass(frozen=True)
class MonomerSpec:
    """Canonicalized monomer geometry, principal figure frame, and exact symmetries.

    In the canonical local frame ``(u_x, u_y, u_z)``:
    - COM is at ``(0, 0, 0)``.
    - ``u_z`` is the principal ``e_a`` axis (exact molecular symmetry axis for
      linear rotors so intrinsic roll ``R_z(phi)`` is identically degenerate).
    - ``canon_axes`` rows are ``[u_x, u_y, u_z]`` with ``det(canon_axes) == +1``.
    """

    name: str
    symbols: tuple[str, ...]
    coords_angstrom: np.ndarray
    masses_amu: np.ndarray
    charge: int
    multiplicity: int
    rotor_class: RotorClass
    point_group: PointGroupLabel
    canon_coords_angstrom: np.ndarray
    canon_axes: np.ndarray
    proper_symmetries: tuple[np.ndarray, ...]
    improper_symmetry: np.ndarray | None
    moments_amu_a2: np.ndarray

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    @property
    def is_atom(self) -> bool:
        return self.rotor_class == "atom"

    @property
    def is_linear(self) -> bool:
        return self.rotor_class == "linear"

    @property
    def is_achiral(self) -> bool:
        return self.improper_symmetry is not None


@dataclass(frozen=True)
class Jacobi6DCoord:
    """Exact 6D monomer-COM Euler/Jacobi coordinates (deg, R in Angstrom)."""

    r_angstrom: float
    theta1_deg: float = 0.0
    phi1_deg: float = 0.0
    theta2_deg: float = 0.0
    phi2_deg: float = 0.0
    chi_deg: float = 0.0
    tau_int_deg: float | None = None

    def as_dict(self) -> dict[str, float | None]:
        return {
            "R": float(self.r_angstrom),
            "theta1": float(self.theta1_deg),
            "phi1": float(self.phi1_deg),
            "theta2": float(self.theta2_deg),
            "phi2": float(self.phi2_deg),
            "chi": float(self.chi_deg),
            "tau_int": None if self.tau_int_deg is None else float(self.tau_int_deg),
        }

    def value_for(self, dof_name: str) -> float:
        mapping: dict[str, float | None] = self.as_dict()
        if dof_name not in mapping:
            raise KeyError(
                f"Unknown DOF name {dof_name!r}; expected one of {_ALL_DOF_NAMES}."
            )
        val = mapping[dof_name]
        if val is None:
            raise ValueError(f"DOF {dof_name!r} is not active on this coordinate.")
        return float(val)


@dataclass(frozen=True)
class VdwClashResult:
    """Exact interatomic van der Waals clash-mask evaluation."""

    clash_free: bool
    min_distance_angstrom: float
    min_vdw_ratio: float
    closest_pair: tuple[int, int]
    cutoff_at_closest_angstrom: float
    vdw_scale: float


@dataclass(frozen=True)
class SampledDimerPoint:
    """Single validated, canonicalized, clash-free dimer geometry sample."""

    point_id: str
    q: Jacobi6DCoord
    symbols: tuple[str, ...]
    coords_a_angstrom: np.ndarray
    coords_b_angstrom: np.ndarray
    vdw_check: VdwClashResult
    stratum_index: int
    slice_id: str | None = None

    @property
    def dimer_coords_angstrom(self) -> np.ndarray:
        return np.vstack([self.coords_a_angstrom, self.coords_b_angstrom])

    def geometry_sha256(self) -> str:
        lines = [
            f"{sym} {x:.10f} {y:.10f} {z:.10f}"
            for sym, (x, y, z) in zip(
                self.symbols, self.dimer_coords_angstrom, strict=True
            )
        ]
        return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Rotation & Dihedral Primitives (Exact SO(3))
# ---------------------------------------------------------------------------


def _rot_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _zyz_matrix(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Active ZYZ Euler rotation matrix R_z(alpha) @ R_y(beta) @ R_z(gamma)."""
    return np.asarray(
        _rot_z(alpha_deg) @ _rot_y(beta_deg) @ _rot_z(gamma_deg),
        dtype=np.float64,
    )


def _wrap_deg_360(angle_deg: float, tol: float = 1e-11) -> float:
    val = float(angle_deg) % 360.0
    if abs(val) < tol or abs(val - 360.0) < tol:
        return 0.0
    return val


def _extract_zyz_deg(
    rot: np.ndarray, *, pole_tol: float = 1e-10
) -> tuple[float, float, float]:
    """Extract (alpha, beta, gamma) in deg from SO(3) R = Rz(a) Ry(b) Rz(g)."""
    r = np.asarray(rot, dtype=np.float64)
    cos_b = float(np.clip(r[2, 2], -1.0, 1.0))
    beta = math.acos(cos_b)
    sin_b = math.sin(beta)
    if sin_b > pole_tol:
        alpha = math.atan2(float(r[1, 2]), float(r[0, 2]))
        gamma = math.atan2(float(r[2, 1]), -float(r[2, 0]))
    elif cos_b > 0.0:
        # beta ~ 0: R = Rz(alpha + gamma); canonical split alpha = 0
        alpha = 0.0
        gamma = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # beta ~ pi: R = Rz(alpha) Ry(pi) Rz(gamma); canonical split alpha = 0
        alpha = 0.0
        gamma = math.atan2(float(r[1, 0]), -float(r[0, 0]))
    beta_deg = math.degrees(beta)
    if abs(beta_deg) < 1e-11:
        beta_deg = 0.0
    elif abs(beta_deg - 180.0) < 1e-11:
        beta_deg = 180.0
    return (
        _wrap_deg_360(math.degrees(alpha)),
        beta_deg,
        _wrap_deg_360(math.degrees(gamma)),
    )


def _compute_dihedral_deg(
    coords: np.ndarray, indices: tuple[int, int, int, int]
) -> float:
    i, j, k, m = indices
    b0 = coords[i] - coords[j]
    b1 = coords[k] - coords[j]
    b2 = coords[m] - coords[k]
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm < 1e-12:
        raise ValueError("Degenerate central bond axis for internal torsion.")
    b1_u = b1 / b1_norm
    v = b0 - float(np.dot(b0, b1_u)) * b1_u
    w = b2 - float(np.dot(b2, b1_u)) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return _wrap_deg_360(math.degrees(math.atan2(y, x)))


def _infer_moving_branch(
    coords: np.ndarray,
    j: int,
    k: int,
    m: int,
    bond_cutoff_angstrom: float = 1.95,
) -> tuple[int, ...]:
    n_atoms = coords.shape[0]
    adj: dict[int, set[int]] = {idx: set() for idx in range(n_atoms)}
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            if (a == j and b == k) or (a == k and b == j):
                continue
            if float(np.linalg.norm(coords[a] - coords[b])) <= bond_cutoff_angstrom:
                adj[a].add(b)
                adj[b].add(a)
    visited: set[int] = {k}
    stack = [k]
    while stack:
        cur = stack.pop()
        for nbr in adj[cur]:
            if nbr not in visited:
                visited.add(nbr)
                stack.append(nbr)
    if j in visited:
        return (m,)
    visited.add(m)
    visited.discard(j)
    visited.discard(k)
    return tuple(sorted(visited))


def _apply_internal_torsion(
    canon_coords: np.ndarray,
    masses: np.ndarray,
    spec: InternalTorsionSpec,
    target_tau_deg: float,
) -> np.ndarray:
    """Apply exact Rodrigues rotation around (j, k) bond and re-center COM at origin."""
    coords = np.array(canon_coords, dtype=np.float64, copy=True)
    i, j, k, m = spec.dihedral_indices
    cur_deg = _compute_dihedral_deg(coords, spec.dihedral_indices)
    delta_deg = ((float(target_tau_deg) - cur_deg + 180.0) % 360.0) - 180.0
    moving = (
        spec.moving_atom_indices
        if spec.moving_atom_indices is not None
        else _infer_moving_branch(coords, j, k, m)
    )
    if abs(delta_deg) > 1e-12:
        axis = coords[k] - coords[j]
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm < 1e-12:
            raise ValueError("Degenerate internal torsion bond vector.")
        u = axis / axis_norm
        origin = coords[k]

        def _rotate_with_angle(angle_deg: float) -> np.ndarray:
            rad = math.radians(angle_deg)
            c, s = math.cos(rad), math.sin(rad)
            out = coords.copy()
            for idx in moving:
                vec = coords[idx] - origin
                out[idx] = origin + (
                    vec * c
                    + np.cross(u, vec) * s
                    + u * float(np.dot(u, vec)) * (1.0 - c)
                )
            return np.asarray(out, dtype=np.float64)

        cand_pos = _rotate_with_angle(delta_deg)
        err_pos = abs(
            (
                (
                    _compute_dihedral_deg(cand_pos, spec.dihedral_indices)
                    - target_tau_deg
                    + 180.0
                )
                % 360.0
            )
            - 180.0
        )
        if err_pos > 1e-6:
            cand_neg = _rotate_with_angle(-delta_deg)
            err_neg = abs(
                (
                    (
                        _compute_dihedral_deg(cand_neg, spec.dihedral_indices)
                        - target_tau_deg
                        + 180.0
                    )
                    % 360.0
                )
                - 180.0
            )
            coords = cand_neg if err_neg < err_pos else cand_pos
        else:
            coords = cand_pos

    # Re-center COM at origin so intermolecular R_COM remains exact to < 1e-14 A.
    com = compute_com(coords, masses)
    return np.asarray(coords - com, dtype=np.float64)


# ---------------------------------------------------------------------------
# Monomer Canonicalization & Exact Point-Group Detection
# ---------------------------------------------------------------------------


def _normalize_symbol(sym: str) -> str:
    clean = sym.strip()
    if not clean:
        raise ValueError("Atomic symbol cannot be empty.")
    return clean[0].upper() + clean[1:].lower()


def _is_atom_symmetry(
    canon_coords: np.ndarray,
    symbols: tuple[str, ...],
    op: np.ndarray,
    tol: float = 1e-3,
) -> bool:
    """Return True iff orthogonal ``op`` maps every atom onto same element."""
    transformed = canon_coords @ op.T
    used: set[int] = set()
    for i, sym_i in enumerate(symbols):
        best_j = -1
        best_d = tol + 1.0
        for j, sym_j in enumerate(symbols):
            if j in used or sym_j != sym_i:
                continue
            d = float(np.linalg.norm(transformed[i] - canon_coords[j]))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j < 0 or best_d > tol:
            return False
        used.add(best_j)
    return True


def prepare_monomer_spec(
    name: str,
    symbols: Sequence[str],
    coords_angstrom: Sequence[Sequence[float]] | np.ndarray,
    *,
    charge: int = 0,
    multiplicity: int = 1,
    linear_tol: float = 1e-6,
    linear_perp_tol: float = 1e-12,
    sym_tol: float = 1e-3,
) -> MonomerSpec:
    """Build canonical local frame ``(u_x, u_y, u_z=e_a)`` and detect exact point group.

    All monomers are transformed by a pure proper rotation ``R in SO(3)`` without
    projecting away transverse coordinates so internal pairwise bond lengths
    remain rigidly invariant to ``< 1e-12 A`` for linear, near-linear, and
    nonlinear geometries alike. A monomer is classified as ``"linear"`` only
    when both its smallest inertia ratio ``I_a / max(I_c, 1) <= linear_tol``
    and its maximum perpendicular distance from ``e_a`` satisfies
    ``max_perp <= linear_perp_tol`` (default ``1e-12 A``).
    """
    norm_syms = tuple(_normalize_symbol(s) for s in symbols)
    coords = np.asarray(coords_angstrom, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] != len(norm_syms):
        raise ValueError(
            f"coords_angstrom must have shape ({len(norm_syms)}, 3), "
            f"got {coords.shape}."
        )
    if not np.all(np.isfinite(coords)):
        raise ValueError("coords_angstrom must contain finite coordinates.")

    masses = atomic_masses_from_symbols(norm_syms)
    com, _ = compute_inertia_tensor(coords, masses)
    rel = coords - com

    if len(norm_syms) == 1:
        ident = np.eye(3, dtype=np.float64)
        return MonomerSpec(
            name=name,
            symbols=norm_syms,
            coords_angstrom=coords.copy(),
            masses_amu=masses,
            charge=int(charge),
            multiplicity=int(multiplicity),
            rotor_class="atom",
            point_group="K_h",
            canon_coords_angstrom=np.zeros((1, 3), dtype=np.float64),
            canon_axes=ident,
            proper_symmetries=(ident,),
            improper_symmetry=-ident,
            moments_amu_a2=np.zeros(3, dtype=np.float64),
        )

    pframe = build_principal_frame(coords, masses=masses)
    moments = pframe.moments
    scale_i = max(float(moments[2]), 1.0)
    u_z = pframe.e_a / float(np.linalg.norm(pframe.e_a))
    perp_vecs = rel - np.outer(rel @ u_z, u_z)
    max_perp = float(np.max(np.linalg.norm(perp_vecs, axis=1)))

    if max_perp <= linear_perp_tol and float(moments[0]) <= linear_tol * scale_i:
        # Strictly collinear linear rotor: pure SO(3) rotation onto u_z = e_a
        # without projecting transverse coords (|x|, |y| <= linear_perp_tol).
        cardinals = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
        ref_vec = min(cardinals, key=lambda c: abs(float(np.dot(c, u_z))))
        u_x = ref_vec - float(np.dot(ref_vec, u_z)) * u_z
        u_x = u_x / float(np.linalg.norm(u_x))
        u_y = np.cross(u_z, u_x)
        u_y = u_y / float(np.linalg.norm(u_y))
        canon_axes = np.vstack([u_x, u_y, u_z])
        canon_coords = rel @ canon_axes.T

        ident = np.eye(3, dtype=np.float64)
        c2_x = np.diag([1.0, -1.0, -1.0])
        sigma_xz = np.diag([1.0, -1.0, 1.0])
        if _is_atom_symmetry(canon_coords, norm_syms, c2_x, tol=sym_tol):
            pg: PointGroupLabel = "D_inf_h"
            proper_ops: tuple[np.ndarray, ...] = (ident, c2_x)
        else:
            pg = "C_inf_v"
            proper_ops = (ident,)
        return MonomerSpec(
            name=name,
            symbols=norm_syms,
            coords_angstrom=coords.copy(),
            masses_amu=masses,
            charge=int(charge),
            multiplicity=int(multiplicity),
            rotor_class="linear",
            point_group=pg,
            canon_coords_angstrom=canon_coords,
            canon_axes=canon_axes,
            proper_symmetries=proper_ops,
            improper_symmetry=sigma_xz,
            moments_amu_a2=moments.copy(),
        )

    # Nonlinear rotor (including slightly bent near-linear with max_perp > tol):
    # cyclic (u_x, u_y, u_z) = (e_b, e_c, e_a) keeps det == +1 and rigid lengths.
    canon_axes = np.vstack([pframe.e_b, pframe.e_c, pframe.e_a])
    if float(np.linalg.det(canon_axes)) < 0.0:  # pragma: no cover - defensive
        canon_axes[1] *= -1.0
    canon_coords = rel @ canon_axes.T

    is_sym_top = (
        abs(float(moments[0] - moments[1])) <= 1e-5 * scale_i
        or abs(float(moments[1] - moments[2])) <= 1e-5 * scale_i
    )
    rotor_cls: RotorClass = "symmetric_top" if is_sym_top else "asymmetric_top"

    # Scale symmetry tolerance below the true transverse extent on slightly bent
    # near-linear molecules so bend-breaking reflections/C2 rotations are not
    # falsely accepted as exact symmetries.
    eff_sym_tol = min(sym_tol, 0.1 * max_perp) if max_perp > 0.0 else sym_tol

    ident = np.eye(3, dtype=np.float64)
    c2_candidates = (
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    )
    mirror_candidates = (
        np.diag(
            [1.0, -1.0, 1.0]
        ),  # sigma_xz (in-plane for planar molecules with u_y = e_c)
        np.diag([-1.0, 1.0, 1.0]),  # sigma_yz
        np.diag([1.0, 1.0, -1.0]),  # sigma_xy
    )
    c2_found = [
        op
        for op in c2_candidates
        if _is_atom_symmetry(canon_coords, norm_syms, op, tol=eff_sym_tol)
    ]
    mirrors_found = [
        op
        for op in mirror_candidates
        if _is_atom_symmetry(canon_coords, norm_syms, op, tol=eff_sym_tol)
    ]

    if len(c2_found) >= 1 and len(mirrors_found) >= 2:
        pg = "C2v"
    elif len(mirrors_found) >= 1:
        pg = "Cs"
    else:
        pg = "C1"

    proper_list = [ident, *c2_found]
    improper_op: np.ndarray | None = mirrors_found[0] if mirrors_found else None
    if improper_op is None and _is_atom_symmetry(
        canon_coords, norm_syms, -ident, tol=eff_sym_tol
    ):
        improper_op = -ident

    return MonomerSpec(
        name=name,
        symbols=norm_syms,
        coords_angstrom=coords.copy(),
        masses_amu=masses,
        charge=int(charge),
        multiplicity=int(multiplicity),
        rotor_class=rotor_cls,
        point_group=pg,
        canon_coords_angstrom=canon_coords,
        canon_axes=canon_axes,
        proper_symmetries=tuple(proper_list),
        improper_symmetry=improper_op,
        moments_amu_a2=moments.copy(),
    )


def detect_active_dofs(
    monomer_a: MonomerSpec,
    monomer_b: MonomerSpec,
    internal_torsion: InternalTorsionSpec | None = None,
) -> tuple[str, ...]:
    """Automatically determine active intermolecular (+ optional internal) DOFs.

    - ``atom x atom`` -> 1D ``("R",)``
    - ``atom x linear`` -> 2D ``("R", "theta2")``
    - ``atom x asym`` -> 3D ``("R", "theta2", "phi2")``
    - ``linear x linear`` (e.g. ``H2···OCS``) -> 4D ``("R", "theta1", "theta2", "chi")``
    - ``asym x linear`` (e.g. ``HCOOH···OCS``) -> 5D
      ``("R", "theta1", "phi1", "theta2", "chi")`` (or 6D with
      ``internal_torsion``: ``(..., "tau_int")``)
    - ``asym x asym`` (e.g. ``HCOOH···SO2``, ``HCOOH···H2S``) -> 6D
      ``("R", "theta1", "phi1", "theta2", "phi2", "chi")``
    """
    active: list[str] = ["R"]
    if not monomer_a.is_atom:
        active.append("theta1")
        if not monomer_a.is_linear:
            active.append("phi1")
    if not monomer_b.is_atom:
        active.append("theta2")
        if not monomer_b.is_linear:
            active.append("phi2")
    if not monomer_a.is_atom and not monomer_b.is_atom:
        active.append("chi")
    if internal_torsion is not None:
        active.append("tau_int")
    return tuple(active)


# ---------------------------------------------------------------------------
# Forward & Inverse 6D Jacobi Coordinate Transforms
# ---------------------------------------------------------------------------


def jacobi_6d_to_cartesian(
    q: Jacobi6DCoord,
    monomer_a: MonomerSpec,
    monomer_b: MonomerSpec,
    *,
    internal_torsion: InternalTorsionSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place monomers A and B in exact 6D Jacobi coordinates.

    Monomer A COM is fixed at ``(0, 0, 0)`` and monomer B COM at ``(0, 0, R)``.
    Linear-rotor roll angles (``phi1``/``phi2``) are automatically zeroed when
    the corresponding monomer is linear or monatomic.
    """
    if q.r_angstrom <= 0.0 or not math.isfinite(q.r_angstrom):
        raise ValueError(
            f"r_angstrom must be finite and positive, got {q.r_angstrom!r}."
        )

    local_a = monomer_a.canon_coords_angstrom
    local_b = monomer_b.canon_coords_angstrom
    if internal_torsion is not None and q.tau_int_deg is not None:
        if internal_torsion.monomer_index == 1:
            local_a = _apply_internal_torsion(
                local_a, monomer_a.masses_amu, internal_torsion, q.tau_int_deg
            )
        else:
            local_b = _apply_internal_torsion(
                local_b, monomer_b.masses_amu, internal_torsion, q.tau_int_deg
            )

    theta1 = 0.0 if monomer_a.is_atom else float(q.theta1_deg)
    phi1 = 0.0 if (monomer_a.is_atom or monomer_a.is_linear) else float(q.phi1_deg)
    theta2 = 0.0 if monomer_b.is_atom else float(q.theta2_deg)
    phi2 = 0.0 if (monomer_b.is_atom or monomer_b.is_linear) else float(q.phi2_deg)
    chi = 0.0 if (monomer_a.is_atom or monomer_b.is_atom) else float(q.chi_deg)

    rot1 = _zyz_matrix(0.0, theta1, phi1)
    rot2 = _zyz_matrix(chi, theta2, phi2)

    coords_a = local_a @ rot1.T
    coords_b = local_b @ rot2.T + np.array(
        [0.0, 0.0, float(q.r_angstrom)], dtype=np.float64
    )
    return coords_a, coords_b


def _recover_monomer_rotation(
    canon_coords: np.ndarray, rel_lab_coords: np.ndarray, monomer: MonomerSpec
) -> np.ndarray:
    """Recover exact SO(3) R such that ``canon_coords @ R.T == rel_lab_coords``."""
    if monomer.is_atom:
        return np.eye(3, dtype=np.float64)
    if monomer.is_linear:
        # Find atom with largest |z| in canonical frame to orient u_z unambiguously.
        idx = int(np.argmax(np.abs(canon_coords[:, 2])))
        z_sign = 1.0 if canon_coords[idx, 2] >= 0.0 else -1.0
        v = z_sign * rel_lab_coords[idx]
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-12:
            raise ValueError(f"Degenerate linear monomer {monomer.name!r} coordinates.")
        u_z = v / v_norm
        ref = min(
            (
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
            ),
            key=lambda c: abs(float(np.dot(c, u_z))),
        )
        u_x = ref - float(np.dot(ref, u_z)) * u_z
        u_x = u_x / float(np.linalg.norm(u_x))
        u_y = np.cross(u_z, u_x)
        return np.column_stack([u_x, u_y, u_z])

    # Exact Kabsch/Procrustes SO(3) alignment (planar and 3D nonlinear rotors).
    cov = rel_lab_coords.T @ canon_coords
    u_mat, s_vals, vt_mat = np.linalg.svd(cov)
    if s_vals[1] >= 1e-10:
        # If planar (s_vals[2] ~ 0), enforce det(R) == +1 by flipping last vector.
        d_sign = 1.0 if float(np.linalg.det(u_mat @ vt_mat)) >= 0.0 else -1.0
        return np.asarray(
            u_mat @ np.diag([1.0, 1.0, d_sign]) @ vt_mat,
            dtype=np.float64,
        )

    # Slightly bent near-linear monomer fallback: SVD directly on canon_coords
    # keeps singular values linear in transverse displacement (avoiding squaring
    # small transverse bends in rel_lab_coords.T @ canon_coords).
    u_c, s_c, vt_c = np.linalg.svd(canon_coords, full_matrices=False)
    if s_c.size < 2 or s_c[1] < 1e-13:
        raise ValueError(
            f"Rank-deficient coordinates for nonlinear monomer {monomer.name!r}."
        )
    v_c = vt_c.T.copy()
    if float(np.linalg.det(v_c)) < 0.0:
        v_c[:, 2] *= -1.0
        if u_c.shape[1] >= 3:
            u_c[:, 2] *= -1.0
    w0 = (rel_lab_coords.T @ u_c[:, 0]) / float(s_c[0])
    w0_norm = float(np.linalg.norm(w0))
    if w0_norm < 1e-12:
        raise ValueError(
            f"Degenerate primary axis for nonlinear monomer {monomer.name!r}."
        )
    w0 = w0 / w0_norm
    w1_raw = (rel_lab_coords.T @ u_c[:, 1]) / float(s_c[1])
    w1 = w1_raw - float(np.dot(w1_raw, w0)) * w0
    w1_norm = float(np.linalg.norm(w1))
    if w1_norm < 1e-12:
        raise ValueError(
            f"Degenerate secondary axis for nonlinear monomer {monomer.name!r}."
        )
    w1 = w1 / w1_norm
    w2 = np.cross(w0, w1)
    w2 = w2 / float(np.linalg.norm(w2))
    return np.asarray(np.column_stack([w0, w1, w2]) @ v_c.T, dtype=np.float64)


def cartesian_to_jacobi_6d(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    monomer_a: MonomerSpec,
    monomer_b: MonomerSpec,
    *,
    internal_torsion: InternalTorsionSpec | None = None,
) -> Jacobi6DCoord:
    """Recover exact 6D Jacobi coordinates from lab-frame dimer coordinates."""
    xa = np.asarray(coords_a, dtype=np.float64)
    xb = np.asarray(coords_b, dtype=np.float64)
    com_a = compute_com(xa, monomer_a.masses_amu)
    com_b = compute_com(xb, monomer_b.masses_amu)
    r_vec = com_b - com_a
    r_com = float(np.linalg.norm(r_vec))
    if r_com < 1e-12:
        raise ValueError("Monomer centers of mass coincide (R_COM == 0).")
    e_z = r_vec / r_com

    tau_val: float | None = None
    canon_a = monomer_a.canon_coords_angstrom
    canon_b = monomer_b.canon_coords_angstrom
    if internal_torsion is not None:
        if internal_torsion.monomer_index == 1:
            tau_val = _compute_dihedral_deg(xa, internal_torsion.dihedral_indices)
            canon_a = _apply_internal_torsion(
                canon_a, monomer_a.masses_amu, internal_torsion, tau_val
            )
        else:
            tau_val = _compute_dihedral_deg(xb, internal_torsion.dihedral_indices)
            canon_b = _apply_internal_torsion(
                canon_b, monomer_b.masses_amu, internal_torsion, tau_val
            )

    rot1_lab = _recover_monomer_rotation(canon_a, xa - com_a, monomer_a)
    rot2_lab = _recover_monomer_rotation(canon_b, xb - com_b, monomer_b)

    # Fix dimer body-frame x-axis in the (e_z, u1_z) plane (or u1_x if collinear).
    u1_z = rot1_lab[:, 2]
    proj = u1_z - float(np.dot(u1_z, e_z)) * e_z
    if float(np.linalg.norm(proj)) > 1e-10 and not monomer_a.is_atom:
        e_x = proj / float(np.linalg.norm(proj))
    else:
        cand = rot2_lab[:, 2] if monomer_a.is_atom else rot1_lab[:, 0]
        proj2 = cand - float(np.dot(cand, e_z)) * e_z
        if float(np.linalg.norm(proj2)) > 1e-10:
            e_x = proj2 / float(np.linalg.norm(proj2))
        else:
            ref = min(
                (
                    np.array([1.0, 0.0, 0.0], dtype=np.float64),
                    np.array([0.0, 1.0, 0.0], dtype=np.float64),
                    np.array([0.0, 0.0, 1.0], dtype=np.float64),
                ),
                key=lambda c: abs(float(np.dot(c, e_z))),
            )
            e_x = ref - float(np.dot(ref, e_z)) * e_z
            e_x = e_x / float(np.linalg.norm(e_x))
    e_y = np.cross(e_z, e_x)
    e_y = e_y / float(np.linalg.norm(e_y))

    dimer_axes = np.vstack([e_x, e_y, e_z])
    rot1_body = dimer_axes @ rot1_lab
    rot2_body = dimer_axes @ rot2_lab

    return _pair_rotations_to_jacobi(
        r_com,
        rot1_body,
        rot2_body,
        monomer_a,
        monomer_b,
        tau_int_deg=tau_val,
    )


def _pair_rotations_to_jacobi(
    r_angstrom: float,
    rot1: np.ndarray,
    rot2: np.ndarray,
    monomer_a: MonomerSpec,
    monomer_b: MonomerSpec,
    *,
    tau_int_deg: float | None = None,
) -> Jacobi6DCoord:
    """Normalize ``(rot1, rot2)`` to canonical ``alpha1 == 0`` Jacobi coords."""
    a1, th1, ph1 = _extract_zyz_deg(rot1)
    # Rotate entire dimer about z by -alpha1 so monomer 1 lies in the +x-z half-plane.
    if abs(a1) > 1e-11:
        r_shift = _rot_z(-a1)
        rot1 = r_shift @ rot1
        rot2 = r_shift @ rot2
        _, th1, ph1 = _extract_zyz_deg(rot1)

    if monomer_a.is_atom:
        th1 = 0.0
        ph1 = 0.0
    elif monomer_a.is_linear:
        ph1 = 0.0

    # If monomer 1 is collinear with z (theta1 == 0 or 180):
    if (th1 < 1e-9 or abs(th1 - 180.0) < 1e-9) and not monomer_a.is_atom:
        if monomer_a.is_linear:
            # Linear monomer on z is invariant under any global R_z -> zero chi.
            a2_raw, th2, ph2 = _extract_zyz_deg(rot2)
            if abs(a2_raw) > 1e-11:
                rot2 = _rot_z(-a2_raw) @ rot2
        else:
            # Asymmetric monomer on z: absorb roll ph1 into global R_z so ph1 -> 0.
            shift = -ph1 if th1 < 90.0 else ph1
            rot1 = _rot_z(shift) @ rot1
            rot2 = _rot_z(shift) @ rot2
            _, th1, ph1 = _extract_zyz_deg(rot1)

    a2, th2, ph2 = _extract_zyz_deg(rot2)
    if monomer_b.is_atom:
        th2 = 0.0
        ph2 = 0.0
        a2 = 0.0
    elif monomer_b.is_linear:
        ph2 = 0.0
        if th2 < 1e-9 or abs(th2 - 180.0) < 1e-9:
            a2 = 0.0
    if monomer_a.is_atom:
        a2 = 0.0

    return Jacobi6DCoord(
        r_angstrom=float(r_angstrom),
        theta1_deg=float(th1),
        phi1_deg=_wrap_deg_360(ph1),
        theta2_deg=float(th2),
        phi2_deg=_wrap_deg_360(ph2),
        chi_deg=_wrap_deg_360(a2),
        tau_int_deg=None if tau_int_deg is None else _wrap_deg_360(tau_int_deg),
    )


# ---------------------------------------------------------------------------
# Exact Point-Group Symmetry Reduction / Canonicalization
# ---------------------------------------------------------------------------


def _monomers_identical(
    monomer_a: MonomerSpec, monomer_b: MonomerSpec, tol: float = 1e-6
) -> bool:
    if monomer_a.symbols != monomer_b.symbols:
        return False
    if (
        monomer_a.charge != monomer_b.charge
        or monomer_a.multiplicity != monomer_b.multiplicity
    ):
        return False
    return bool(
        np.allclose(
            monomer_a.canon_coords_angstrom, monomer_b.canon_coords_angstrom, atol=tol
        )
    )


def canonicalize_jacobi_6d(
    q: Jacobi6DCoord,
    monomer_a: MonomerSpec,
    monomer_b: MonomerSpec,
    *,
    internal_torsion: InternalTorsionSpec | None = None,
    allow_monomer_exchange: bool = True,
) -> Jacobi6DCoord:
    """Map ``q`` to its unique deterministic symmetry-canonical representative.

    Applies all exact symmetry operations that leave the dimer's electronic
    energy invariant (identical interatomic distance spectrum to < 1e-12 A):
    1. Proper rotational symmetries ``S1 in G_proper(A)``, ``S2 in G_proper(B)``.
    2. Global parity reflection ``P = diag(1, -1, 1)`` paired with monomer
       improper operations ``(M1, M2)`` whenever both monomers are achiral
       (``K_h``, ``D_inf_h``, ``C_inf_v``, ``C2v``, ``Cs``).
    3. Homodimer monomer exchange ``A <-> B`` via ``diag(1, -1, -1)`` when
       ``monomer_a`` and ``monomer_b`` are identical species.
    """
    th1 = 0.0 if monomer_a.is_atom else float(q.theta1_deg)
    ph1 = 0.0 if (monomer_a.is_atom or monomer_a.is_linear) else float(q.phi1_deg)
    th2 = 0.0 if monomer_b.is_atom else float(q.theta2_deg)
    ph2 = 0.0 if (monomer_b.is_atom or monomer_b.is_linear) else float(q.phi2_deg)
    chi = 0.0 if (monomer_a.is_atom or monomer_b.is_atom) else float(q.chi_deg)

    rot1_0 = _zyz_matrix(0.0, th1, ph1)
    rot2_0 = _zyz_matrix(chi, th2, ph2)
    tau_0 = None if q.tau_int_deg is None else _wrap_deg_360(q.tau_int_deg)

    # If internal torsion breaks Cs symmetry, global mirror sends tau -> -tau.
    orbit: list[tuple[np.ndarray, np.ndarray, float | None]] = []

    # 1. Proper monomer symmetries
    for s1 in monomer_a.proper_symmetries:
        for s2 in monomer_b.proper_symmetries:
            orbit.append((rot1_0 @ s1, rot2_0 @ s2, tau_0))

    # 2. Global reflection P = diag(1, -1, 1) when both monomers are achiral
    if (
        monomer_a.improper_symmetry is not None
        and monomer_b.improper_symmetry is not None
    ):
        p_reflect = np.diag([1.0, -1.0, 1.0])
        m1 = monomer_a.improper_symmetry
        m2 = monomer_b.improper_symmetry
        tau_reflected = None if tau_0 is None else _wrap_deg_360(-tau_0)
        for s1 in monomer_a.proper_symmetries:
            for s2 in monomer_b.proper_symmetries:
                orbit.append(
                    (
                        p_reflect @ rot1_0 @ s1 @ m1,
                        p_reflect @ rot2_0 @ s2 @ m2,
                        tau_reflected,
                    )
                )

    # 3. Homodimer exchange A <-> B (flip z -> -z via C2_x = diag(1, -1, -1))
    if (
        allow_monomer_exchange
        and internal_torsion is None
        and _monomers_identical(monomer_a, monomer_b)
    ):
        c2_swap = np.diag([1.0, -1.0, -1.0])
        swapped = [(c2_swap @ r2, c2_swap @ r1, t) for (r1, r2, t) in orbit]
        orbit.extend(swapped)

    best_key: tuple[float, ...] | None = None
    best_coord: Jacobi6DCoord | None = None
    for r1, r2, tau_cand in orbit:
        cand = _pair_rotations_to_jacobi(
            q.r_angstrom,
            r1,
            r2,
            monomer_a,
            monomer_b,
            tau_int_deg=tau_cand,
        )
        key = (
            round(cand.theta1_deg, 8),
            round(cand.phi1_deg, 8),
            round(cand.theta2_deg, 8),
            round(cand.phi2_deg, 8),
            round(cand.chi_deg, 8),
            0.0 if cand.tau_int_deg is None else round(cand.tau_int_deg, 8),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_coord = cand

    assert best_coord is not None
    return best_coord


# ---------------------------------------------------------------------------
# Exact van der Waals Clash Mask
# ---------------------------------------------------------------------------


def vdw_radii_for_symbols(
    symbols: Sequence[str],
    custom_radii: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Resolve van der Waals radii (Angstroms) for atomic symbols."""
    table = dict(VDW_RADII_ANGSTROM)
    if custom_radii:
        for k, v in custom_radii.items():
            if v <= 0.0 or not math.isfinite(v):
                raise ValueError(f"Invalid vdW radius for {k!r}: {v!r}.")
            table[k.strip().upper()] = float(v)
    radii: list[float] = []
    for sym in symbols:
        key = sym.strip().upper()
        if key not in table:
            raise KeyError(f"Unknown van der Waals radius for atomic symbol {sym!r}.")
        radii.append(table[key])
    return np.asarray(radii, dtype=np.float64)


def evaluate_vdw_clash(
    coords_a: np.ndarray,
    symbols_a: Sequence[str],
    coords_b: np.ndarray,
    symbols_b: Sequence[str],
    *,
    vdw_scale: float = 0.65,
    custom_radii: Mapping[str, float] | None = None,
) -> VdwClashResult:
    """Evaluate clash condition ``d_ij >= vdw_scale * (r_vdw_i + r_vdw_j)``."""
    if vdw_scale <= 0.0 or not math.isfinite(vdw_scale):
        raise ValueError(f"vdw_scale must be finite and positive, got {vdw_scale!r}.")
    xa = np.asarray(coords_a, dtype=np.float64)
    xb = np.asarray(coords_b, dtype=np.float64)
    ra = vdw_radii_for_symbols(symbols_a, custom_radii=custom_radii)
    rb = vdw_radii_for_symbols(symbols_b, custom_radii=custom_radii)
    if xa.shape != (ra.size, 3) or xb.shape != (rb.size, 3):
        raise ValueError("Coordinate array shapes must match symbol counts.")

    diffs = xa[:, None, :] - xb[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    vdw_sums = ra[:, None] + rb[None, :]
    ratios = dists / vdw_sums
    cutoffs = vdw_scale * vdw_sums

    flat_ratio_idx = int(np.argmin(ratios))
    i_min, j_min = divmod(flat_ratio_idx, xb.shape[0])
    clash_free = bool(np.all(dists >= cutoffs))
    return VdwClashResult(
        clash_free=clash_free,
        min_distance_angstrom=float(np.min(dists)),
        min_vdw_ratio=float(ratios[i_min, j_min]),
        closest_pair=(int(i_min), int(j_min)),
        cutoff_at_closest_angstrom=float(cutoffs[i_min, j_min]),
        vdw_scale=float(vdw_scale),
    )


# ---------------------------------------------------------------------------
# Stratified Deterministic 6D Dimer Sampler & F3A/B/C Slice Exporter
# ---------------------------------------------------------------------------


def _draw_qmc_unit_cube(
    dim: int,
    n_samples: int,
    *,
    method: SamplerMethod,
    seed: int,
) -> np.ndarray:
    """Draw deterministic low-discrepancy / LHS samples in [0, 1)^dim."""
    if dim <= 0:
        return np.zeros((n_samples, 0), dtype=np.float64)
    if n_samples <= 0:
        return np.zeros((0, dim), dtype=np.float64)
    if method == "sobol":
        engine = qmc.Sobol(d=dim, scramble=True, seed=int(seed))
        m = max(1, int(math.ceil(math.log2(max(n_samples, 2)))))
        pts = engine.random_base2(m=m)[:n_samples]
        return np.asarray(pts, dtype=np.float64)
    if method == "halton":
        engine_h = qmc.Halton(d=dim, scramble=True, seed=int(seed))
        return np.asarray(engine_h.random(n=n_samples), dtype=np.float64)
    if method == "lhs":
        engine_l = qmc.LatinHypercube(d=dim, seed=int(seed))
        return np.asarray(engine_l.random(n=n_samples), dtype=np.float64)
    raise ValueError(
        f"Unsupported sampler method {method!r}; expected 'sobol', 'halton', or 'lhs'."
    )


def _default_f3_slice_axes(
    active_dofs: tuple[str, ...],
) -> dict[SliceId, tuple[str, str]]:
    """Select physically informative 2D slice coordinate pairs for F3A, F3B, F3C."""
    non_r = [d for d in active_dofs if d != "R"]
    if len(non_r) < 2:
        raise ValueError(
            "At least 2 angular DOFs are required for F3A/B/C 2D slices; "
            f"got {active_dofs}."
        )
    # F3A: radial-polar primary coupling (R, first angle)
    f3a = ("R", non_r[0])
    # F3B: angular-angular coupling (first two non-R angles)
    f3b = (non_r[0], non_r[1])
    # F3C: complementary radial or internal coupling
    third_dof = non_r[-1] if len(non_r) >= 3 else non_r[1]
    f3c = ("R", third_dof)
    return {"F3A": f3a, "F3B": f3b, "F3C": f3c}


class Rigid6DDimerSampler:
    """Deterministic stratified 4D/5D/6D dimer PES sampler & F3A/B/C exporter."""

    def __init__(
        self,
        monomer_a: MonomerSpec,
        monomer_b: MonomerSpec,
        *,
        target_id: str | None = None,
        internal_torsion: InternalTorsionSpec | None = None,
        vdw_scale: float = 0.65,
        allow_monomer_exchange: bool = True,
    ) -> None:
        self.monomer_a = monomer_a
        self.monomer_b = monomer_b
        self.target_id = target_id or f"{monomer_a.name}_{monomer_b.name}"
        self.internal_torsion = internal_torsion
        self.vdw_scale = float(vdw_scale)
        self.allow_monomer_exchange = bool(allow_monomer_exchange)
        self.active_dofs: tuple[str, ...] = detect_active_dofs(
            monomer_a, monomer_b, internal_torsion=internal_torsion
        )
        self.dimer_symbols: tuple[str, ...] = monomer_a.symbols + monomer_b.symbols

    @property
    def active_dim(self) -> int:
        return len(self.active_dofs)

    def _unit_to_coord(
        self,
        u_row: np.ndarray,
        r_lo: float,
        r_hi: float,
    ) -> Jacobi6DCoord:
        vals: dict[str, float] = {
            "R": r_lo,
            "theta1": 0.0,
            "phi1": 0.0,
            "theta2": 0.0,
            "phi2": 0.0,
            "chi": 0.0,
        }
        tau_val: float | None = None
        for dof, u in zip(self.active_dofs, u_row, strict=True):
            u_f = float(np.clip(u, 0.0, 1.0 - 1e-12))
            if dof == "R":
                vals["R"] = r_lo + (r_hi - r_lo) * u_f
            elif dof in ("theta1", "theta2"):
                # Exact SO(3) Haar measure: cos(theta) uniform in [-1, 1]
                cos_t = 1.0 - 2.0 * u_f
                vals[dof] = math.degrees(math.acos(float(np.clip(cos_t, -1.0, 1.0))))
            elif dof in ("phi1", "phi2", "chi"):
                vals[dof] = _wrap_deg_360(360.0 * u_f)
            elif dof == "tau_int":
                assert self.internal_torsion is not None
                lo_t, hi_t = self.internal_torsion.range_deg
                tau_val = _wrap_deg_360(lo_t + (hi_t - lo_t) * u_f)
        return Jacobi6DCoord(
            r_angstrom=vals["R"],
            theta1_deg=vals["theta1"],
            phi1_deg=vals["phi1"],
            theta2_deg=vals["theta2"],
            phi2_deg=vals["phi2"],
            chi_deg=vals["chi"],
            tau_int_deg=tau_val,
        )

    def _dedup_signature(
        self, q: Jacobi6DCoord, r_tol: float, angle_tol_deg: float
    ) -> tuple[int, ...]:
        sig: list[int] = [int(round(q.r_angstrom / max(r_tol, 1e-9)))]
        for dof in self.active_dofs:
            if dof == "R":
                continue
            sig.append(int(round(q.value_for(dof) / max(angle_tol_deg, 1e-9))))
        return tuple(sig)

    def sample_stratified(
        self,
        n_samples: int,
        *,
        r_bounds: tuple[float, float] = (2.6, 6.0),
        n_r_strata: int = 4,
        method: SamplerMethod = "sobol",
        seed: int = 20261221,
        oversample_factor: int = 4,
        dedup_r_tol: float = 1e-3,
        dedup_angle_tol_deg: float = 1e-2,
    ) -> tuple[list[SampledDimerPoint], dict[str, Any]]:
        """Draw radially stratified, symmetry-canonicalized, clash-free samples."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive.")
        r_min, r_max = float(r_bounds[0]), float(r_bounds[1])
        if r_min <= 0.0 or r_max <= r_min:
            raise ValueError(
                f"Invalid r_bounds={r_bounds!r}; require 0 < r_min < r_max."
            )
        if n_r_strata <= 0:
            raise ValueError("n_r_strata must be positive.")

        r_edges = np.linspace(r_min, r_max, n_r_strata + 1, dtype=np.float64)
        base_quota, remainder = divmod(n_samples, n_r_strata)
        quotas = [
            base_quota + (1 if idx < remainder else 0) for idx in range(n_r_strata)
        ]

        accepted: list[SampledDimerPoint] = []
        seen_sigs: set[tuple[int, ...]] = set()
        total_drawn = 0
        clash_rejected = 0
        duplicate_pruned = 0

        for s_idx in range(n_r_strata):
            quota = quotas[s_idx]
            if quota == 0:
                continue
            r_lo, r_hi = float(r_edges[s_idx]), float(r_edges[s_idx + 1])
            n_draw = max(quota * max(oversample_factor, 2), quota + 16)
            u_cube = _draw_qmc_unit_cube(
                self.active_dim,
                n_draw,
                method=method,
                seed=int(seed) + 1009 * s_idx,
            )
            stratum_count = 0
            for row in u_cube:
                if stratum_count >= quota:
                    break
                total_drawn += 1
                raw_q = self._unit_to_coord(row, r_lo, r_hi)
                canon_q = canonicalize_jacobi_6d(
                    raw_q,
                    self.monomer_a,
                    self.monomer_b,
                    internal_torsion=self.internal_torsion,
                    allow_monomer_exchange=self.allow_monomer_exchange,
                )
                sig = self._dedup_signature(canon_q, dedup_r_tol, dedup_angle_tol_deg)
                if sig in seen_sigs:
                    duplicate_pruned += 1
                    continue
                xa, xb = jacobi_6d_to_cartesian(
                    canon_q,
                    self.monomer_a,
                    self.monomer_b,
                    internal_torsion=self.internal_torsion,
                )
                vdw = evaluate_vdw_clash(
                    xa,
                    self.monomer_a.symbols,
                    xb,
                    self.monomer_b.symbols,
                    vdw_scale=self.vdw_scale,
                )
                if not vdw.clash_free:
                    clash_rejected += 1
                    continue
                seen_sigs.add(sig)
                pt_id = f"{self.target_id}_s{s_idx:02d}_{len(accepted):04d}"
                accepted.append(
                    SampledDimerPoint(
                        point_id=pt_id,
                        q=canon_q,
                        symbols=self.dimer_symbols,
                        coords_a_angstrom=xa,
                        coords_b_angstrom=xb,
                        vdw_check=vdw,
                        stratum_index=s_idx,
                    )
                )
                stratum_count += 1

        stats = {
            "schema": GRID_SCHEMA_ID,
            "matrix_version_id": MATRIX_VERSION_ID,
            "orca_version": ORCA_VERSION,
            "cochem_gcp_compute_frozen": COCHEM_GCP_COMPUTE_FROZEN,
            "target_id": self.target_id,
            "monomer_a": {
                "name": self.monomer_a.name,
                "symbols": list(self.monomer_a.symbols),
                "rotor_class": self.monomer_a.rotor_class,
                "point_group": self.monomer_a.point_group,
                "charge": self.monomer_a.charge,
                "multiplicity": self.monomer_a.multiplicity,
            },
            "monomer_b": {
                "name": self.monomer_b.name,
                "symbols": list(self.monomer_b.symbols),
                "rotor_class": self.monomer_b.rotor_class,
                "point_group": self.monomer_b.point_group,
                "charge": self.monomer_b.charge,
                "multiplicity": self.monomer_b.multiplicity,
            },
            "active_dofs": list(self.active_dofs),
            "active_dim": self.active_dim,
            "sampler": method,
            "seed": int(seed),
            "r_bounds_angstrom": [r_min, r_max],
            "n_r_strata": int(n_r_strata),
            "vdw_scale": self.vdw_scale,
            "requested_samples": int(n_samples),
            "accepted_samples": len(accepted),
            "total_candidates_evaluated": total_drawn,
            "clash_rejected": clash_rejected,
            "symmetry_duplicates_pruned": duplicate_pruned,
        }
        return accepted, stats

    def generate_f3_2d_slice(
        self,
        slice_id: SliceId,
        *,
        axis_x: str | None = None,
        axis_y: str | None = None,
        grid_x: Sequence[float] | None = None,
        grid_y: Sequence[float] | None = None,
        q_reference: Jacobi6DCoord | None = None,
        canonicalize: bool = True,
    ) -> tuple[list[SampledDimerPoint], dict[str, Any]]:
        """Generate a deterministic 2D active-learning slice (F3A, F3B, or F3C)."""
        if slice_id not in ("F3A", "F3B", "F3C"):
            raise ValueError(
                f"slice_id must be 'F3A', 'F3B', or 'F3C'; got {slice_id!r}."
            )
        default_axes = _default_f3_slice_axes(self.active_dofs)
        ax_x = axis_x or default_axes[slice_id][0]
        ax_y = axis_y or default_axes[slice_id][1]
        if ax_x not in self.active_dofs or ax_y not in self.active_dofs or ax_x == ax_y:
            raise ValueError(
                f"Slice axes ({ax_x!r}, {ax_y!r}) must be two distinct active DOFs "
                f"in {self.active_dofs}."
            )

        def _default_grid(dof: str) -> list[float]:
            if dof == "R":
                return [round(2.8 + 0.4 * i, 6) for i in range(7)]
            if dof in ("theta1", "theta2"):
                return [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
            return [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]

        gx = [float(v) for v in (grid_x if grid_x is not None else _default_grid(ax_x))]
        gy = [float(v) for v in (grid_y if grid_y is not None else _default_grid(ax_y))]

        ref = q_reference or Jacobi6DCoord(
            r_angstrom=3.8,
            theta1_deg=90.0,
            phi1_deg=0.0,
            theta2_deg=90.0,
            phi2_deg=0.0,
            chi_deg=0.0,
            tau_int_deg=180.0 if self.internal_torsion is not None else None,
        )

        points: list[SampledDimerPoint] = []
        clash_rejected = 0
        for ix, vx in enumerate(gx):
            for iy, vy in enumerate(gy):
                d = ref.as_dict()
                d[ax_x] = vx
                d[ax_y] = vy
                cand_q = Jacobi6DCoord(
                    r_angstrom=float(d["R"]),  # type: ignore[arg-type]
                    theta1_deg=float(d["theta1"]),  # type: ignore[arg-type]
                    phi1_deg=float(d["phi1"]),  # type: ignore[arg-type]
                    theta2_deg=float(d["theta2"]),  # type: ignore[arg-type]
                    phi2_deg=float(d["phi2"]),  # type: ignore[arg-type]
                    chi_deg=float(d["chi"]),  # type: ignore[arg-type]
                    tau_int_deg=d["tau_int"],
                )
                if canonicalize:
                    cand_q = canonicalize_jacobi_6d(
                        cand_q,
                        self.monomer_a,
                        self.monomer_b,
                        internal_torsion=self.internal_torsion,
                        allow_monomer_exchange=self.allow_monomer_exchange,
                    )
                xa, xb = jacobi_6d_to_cartesian(
                    cand_q,
                    self.monomer_a,
                    self.monomer_b,
                    internal_torsion=self.internal_torsion,
                )
                vdw = evaluate_vdw_clash(
                    xa,
                    self.monomer_a.symbols,
                    xb,
                    self.monomer_b.symbols,
                    vdw_scale=self.vdw_scale,
                )
                if not vdw.clash_free:
                    clash_rejected += 1
                    continue
                points.append(
                    SampledDimerPoint(
                        point_id=f"{self.target_id}_{slice_id}_{ix:02d}_{iy:02d}",
                        q=cand_q,
                        symbols=self.dimer_symbols,
                        coords_a_angstrom=xa,
                        coords_b_angstrom=xb,
                        vdw_check=vdw,
                        stratum_index=0,
                        slice_id=slice_id,
                    )
                )

        meta = {
            "slice_id": slice_id,
            "axis_x": ax_x,
            "axis_y": ax_y,
            "grid_x": gx,
            "grid_y": gy,
            "q_reference": ref.as_dict(),
            "total_grid_points": len(gx) * len(gy),
            "clash_free_points": len(points),
            "clash_rejected": clash_rejected,
        }
        return points, meta

    def export_f3_slices(
        self,
        output_dir: str | Path,
        *,
        slices: Sequence[SliceId] = ("F3A", "F3B", "F3C"),
        q_reference: Jacobi6DCoord | None = None,
        slice_axes: Mapping[SliceId, tuple[str, str]] | None = None,
        slice_grids: Mapping[SliceId, tuple[Sequence[float], Sequence[float]]]
        | None = None,
    ) -> dict[str, Any]:
        """Export F3A/F3B/F3C 2D slices as JSON + multi-frame `.xyz` (pure LF)."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        all_points: list[SampledDimerPoint] = []
        slice_records: dict[str, Any] = {}

        for sid in slices:
            ax_pair = (
                slice_axes[sid] if (slice_axes and sid in slice_axes) else (None, None)
            )
            gr_pair = (
                slice_grids[sid]
                if (slice_grids and sid in slice_grids)
                else (None, None)
            )
            pts, meta = self.generate_f3_2d_slice(
                sid,
                axis_x=ax_pair[0],
                axis_y=ax_pair[1],
                grid_x=gr_pair[0],
                grid_y=gr_pair[1],
                q_reference=q_reference,
            )
            slice_xyz = out_root / f"{self.target_id}_{sid}.xyz"
            write_multiframe_xyz(
                slice_xyz, pts, target_id=self.target_id, active_dofs=self.active_dofs
            )
            slice_json = out_root / f"{self.target_id}_{sid}.json"
            payload = build_grid_json_payload(
                self,
                pts,
                extra_metadata={"slice_metadata": meta},
            )
            slice_json.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            slice_records[sid] = {
                "json_path": str(slice_json),
                "xyz_path": str(slice_xyz),
                "json_sha256": hashlib.sha256(slice_json.read_bytes()).hexdigest(),
                "xyz_sha256": hashlib.sha256(slice_xyz.read_bytes()).hexdigest(),
                "metadata": meta,
            }
            all_points.extend(pts)

        combined_xyz = out_root / f"{self.target_id}_F3ABC_combined.xyz"
        combined_json = out_root / f"{self.target_id}_F3ABC_combined.json"
        write_multiframe_xyz(
            combined_xyz,
            all_points,
            target_id=self.target_id,
            active_dofs=self.active_dofs,
        )
        combined_payload = build_grid_json_payload(
            self,
            all_points,
            extra_metadata={
                "slices": {sid: rec["metadata"] for sid, rec in slice_records.items()},
            },
        )
        combined_json.write_text(
            json.dumps(combined_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return {
            "schema": GRID_SCHEMA_ID,
            "matrix_version_id": MATRIX_VERSION_ID,
            "orca_version": ORCA_VERSION,
            "target_id": self.target_id,
            "active_dofs": list(self.active_dofs),
            "total_exported_points": len(all_points),
            "slices": slice_records,
            "combined_json_path": str(combined_json),
            "combined_xyz_path": str(combined_xyz),
            "combined_json_sha256": hashlib.sha256(
                combined_json.read_bytes()
            ).hexdigest(),
            "combined_xyz_sha256": hashlib.sha256(
                combined_xyz.read_bytes()
            ).hexdigest(),
        }


# ---------------------------------------------------------------------------
# Serialization Helpers (JSON + Multi-Frame .xyz, Pure LF)
# ---------------------------------------------------------------------------


def build_grid_json_payload(
    sampler: Rigid6DDimerSampler,
    points: Sequence[SampledDimerPoint],
    *,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize sampled dimer points to canonical Pipeline 6.0.0 6D grid JSON."""
    payload: dict[str, Any] = {
        "schema": GRID_SCHEMA_ID,
        "matrix_version_id": MATRIX_VERSION_ID,
        "orca_version": ORCA_VERSION,
        "cochem_gcp_compute_frozen": COCHEM_GCP_COMPUTE_FROZEN,
        "target_id": sampler.target_id,
        "charge": sampler.monomer_a.charge + sampler.monomer_b.charge,
        "multiplicity": (
            (sampler.monomer_a.multiplicity - 1)
            + (sampler.monomer_b.multiplicity - 1)
            + 1
        ),
        "elements": list(sampler.dimer_symbols),
        "monomer_split": [sampler.monomer_a.n_atoms, sampler.monomer_b.n_atoms],
        "active_dofs": list(sampler.active_dofs),
        "grid_dim": sampler.active_dim,
        "point_groups": {
            "monomer_a": sampler.monomer_a.point_group,
            "monomer_b": sampler.monomer_b.point_group,
        },
        "rotor_classes": {
            "monomer_a": sampler.monomer_a.rotor_class,
            "monomer_b": sampler.monomer_b.rotor_class,
        },
        "vdw_scale": sampler.vdw_scale,
        "n_points": len(points),
        "points": [
            {
                "point_id": pt.point_id,
                "slice_id": pt.slice_id,
                "stratum_index": pt.stratum_index,
                "q": pt.q.as_dict(),
                "clash_free": pt.vdw_check.clash_free,
                "min_distance_angstrom": round(pt.vdw_check.min_distance_angstrom, 8),
                "min_vdw_ratio": round(pt.vdw_check.min_vdw_ratio, 8),
                "geometry_sha256": pt.geometry_sha256(),
                "coords_angstrom": [
                    [round(float(x), 10), round(float(y), 10), round(float(z), 10)]
                    for x, y, z in pt.dimer_coords_angstrom
                ],
            }
            for pt in points
        ],
    }
    if extra_metadata:
        payload.update(dict(extra_metadata))
    return payload


def write_multiframe_xyz(
    path: str | Path,
    points: Sequence[SampledDimerPoint],
    *,
    target_id: str,
    active_dofs: Sequence[str],
) -> Path:
    """Write a provenance-tagged multi-frame `.xyz` trajectory (strict pure LF)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    dofs_csv = ",".join(active_dofs)
    for pt in points:
        coords = pt.dimer_coords_angstrom
        lines.append(str(len(pt.symbols)))
        q_dict = pt.q.as_dict()
        q_tokens = " ".join(
            f"{dof}={q_dict[dof]:.6f}" for dof in active_dofs if q_dict[dof] is not None
        )
        slice_tok = f" slice={pt.slice_id}" if pt.slice_id else ""
        lines.append(
            f"point_id={pt.point_id} target={target_id}{slice_tok} {q_tokens} "
            f"min_vdw_ratio={pt.vdw_check.min_vdw_ratio:.4f} active_dofs={dofs_csv} "
            f"matrix={MATRIX_VERSION_ID} orca={ORCA_VERSION}"
        )
        for sym, (x, y, z) in zip(pt.symbols, coords, strict=True):
            lines.append(f"{sym:<2s} {x:15.10f} {y:15.10f} {z:15.10f}")
    out_path.write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n"
    )
    return out_path


# ---------------------------------------------------------------------------
# Canonical CHEM 490 / CoChem Target Monomer & Dimer Presets
# ---------------------------------------------------------------------------


def make_h2_monomer() -> MonomerSpec:
    """Equilibrium H2 (r_HH = 0.74144 A, D_inf_h linear rotor)."""
    return prepare_monomer_spec(
        "H2",
        ("H", "H"),
        np.array([[0.0, 0.0, -0.37072], [0.0, 0.0, 0.37072]], dtype=np.float64),
    )


def make_ocs_monomer() -> MonomerSpec:
    """Equilibrium linear OCS (r_OC = 1.1578 A, r_CS = 1.5601 A, C_inf_v)."""
    return prepare_monomer_spec(
        "OCS",
        ("O", "C", "S"),
        np.array(
            [[0.0, 0.0, -1.1578], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5601]], dtype=np.float64
        ),
    )


def make_trans_hcooh_monomer() -> MonomerSpec:
    """Equilibrium planar trans-HCOOH (Cs asymmetric top)."""
    return prepare_monomer_spec(
        "HCOOH",
        ("C", "O", "O", "H", "H"),
        np.array(
            [
                [0.000000, 0.405000, 0.000000],
                [1.118000, -0.047000, 0.000000],
                [-1.028000, -0.453000, 0.000000],
                [-0.223000, 1.480000, 0.000000],
                [-0.654000, -1.348000, 0.000000],
            ],
            dtype=np.float64,
        ),
    )


def make_so2_monomer() -> MonomerSpec:
    """Equilibrium SO2 (r_SO = 1.4308 A, angle O-S-O = 119.33 deg, C2v)."""
    half = math.radians(119.33 / 2.0)
    r_so = 1.4308
    return prepare_monomer_spec(
        "SO2",
        ("S", "O", "O"),
        np.array(
            [
                [0.0, 0.0, 0.0],
                [r_so * math.sin(half), r_so * math.cos(half), 0.0],
                [-r_so * math.sin(half), r_so * math.cos(half), 0.0],
            ],
            dtype=np.float64,
        ),
    )


def make_h2s_monomer() -> MonomerSpec:
    """Equilibrium H2S (r_SH = 1.336 A, angle H-S-H = 92.1 deg, C2v)."""
    half = math.radians(92.1 / 2.0)
    r_sh = 1.336
    return prepare_monomer_spec(
        "H2S",
        ("S", "H", "H"),
        np.array(
            [
                [0.0, 0.0, 0.0],
                [r_sh * math.sin(half), r_sh * math.cos(half), 0.0],
                [-r_sh * math.sin(half), r_sh * math.cos(half), 0.0],
            ],
            dtype=np.float64,
        ),
    )


def make_s01_h2_ocs_sampler(*, vdw_scale: float = 0.65) -> Rigid6DDimerSampler:
    """S01 H2···OCS dimer sampler (automatic 4D linear x linear reduction)."""
    return Rigid6DDimerSampler(
        make_h2_monomer(),
        make_ocs_monomer(),
        target_id="S01_H2_OCS",
        vdw_scale=vdw_scale,
    )


def make_s02_hcooh_ocs_sampler(
    *,
    include_oh_torsion: bool = False,
    vdw_scale: float = 0.65,
) -> Rigid6DDimerSampler:
    """S02 HCOOH···OCS dimer sampler (5D rigid or 6D with internal O-H torsion)."""
    torsion = (
        InternalTorsionSpec(
            monomer_index=1,
            dihedral_indices=(3, 0, 2, 4),  # H(C)-C-O(H)-H(O)
            moving_atom_indices=(4,),
            range_deg=(0.0, 360.0),
            label="tau_OH",
        )
        if include_oh_torsion
        else None
    )
    return Rigid6DDimerSampler(
        make_trans_hcooh_monomer(),
        make_ocs_monomer(),
        target_id="S02_HCOOH_OCS",
        internal_torsion=torsion,
        vdw_scale=vdw_scale,
    )


def make_hcooh_so2_sampler(*, vdw_scale: float = 0.65) -> Rigid6DDimerSampler:
    """HCOOH···SO2 dimer sampler (full 6D asym x asym)."""
    return Rigid6DDimerSampler(
        make_trans_hcooh_monomer(),
        make_so2_monomer(),
        target_id="HCOOH_SO2",
        vdw_scale=vdw_scale,
    )


def make_hcooh_h2s_sampler(*, vdw_scale: float = 0.65) -> Rigid6DDimerSampler:
    """HCOOH···H2S dimer sampler (full 6D asym x asym)."""
    return Rigid6DDimerSampler(
        make_trans_hcooh_monomer(),
        make_h2s_monomer(),
        target_id="HCOOH_H2S",
        vdw_scale=vdw_scale,
    )


__all__ = [
    "ATOMIC_MASSES_AMU",
    "COCHEM_GCP_COMPUTE_FROZEN",
    "GRID_SCHEMA_ID",
    "MATRIX_VERSION_ID",
    "ORCA_VERSION",
    "VDW_RADII_ANGSTROM",
    "InternalTorsionSpec",
    "Jacobi6DCoord",
    "MonomerSpec",
    "Rigid6DDimerSampler",
    "SampledDimerPoint",
    "VdwClashResult",
    "build_grid_json_payload",
    "canonicalize_jacobi_6d",
    "cartesian_to_jacobi_6d",
    "detect_active_dofs",
    "evaluate_vdw_clash",
    "jacobi_6d_to_cartesian",
    "make_h2_monomer",
    "make_h2s_monomer",
    "make_hcooh_h2s_sampler",
    "make_hcooh_so2_sampler",
    "make_ocs_monomer",
    "make_s01_h2_ocs_sampler",
    "make_s02_hcooh_ocs_sampler",
    "make_so2_monomer",
    "make_trans_hcooh_monomer",
    "prepare_monomer_spec",
    "vdw_radii_for_symbols",
    "write_multiframe_xyz",
]

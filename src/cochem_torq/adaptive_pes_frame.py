"""CoChem-TORQ 4-tier adaptive PES principal-axis frame and grid utilities.

Provides deterministic principal-axis (a, b, c) frame construction for a heavy
monomer, exact Cartesian <-> internal COM coordinate transformations
(R_COM, theta_COM, phi_COM), partner placement, interatomic clash filtering,
and canonical 1D/2D polar scan grid generators.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Standard IUPAC atomic weights (amu) for common elements in vdW/PES dimers.
ATOMIC_MASSES_AMU: dict[str, float] = {
    "H": 1.00794,
    "D": 2.014101778,
    "HE": 4.002602,
    "LI": 6.941,
    "BE": 9.012182,
    "B": 10.811,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "F": 18.9984032,
    "NE": 20.1797,
    "NA": 22.98976928,
    "MG": 24.3050,
    "AL": 26.9815386,
    "SI": 28.0855,
    "P": 30.973762,
    "S": 32.065,
    "CL": 35.453,
    "AR": 39.948,
    "K": 39.0983,
    "CA": 40.078,
    "BR": 79.904,
    "KR": 83.798,
    "I": 126.90447,
    "XE": 131.293,
}

ClashStatus = Literal["valid", "skipped_clash"]


@dataclass(frozen=True)
class PrincipalFrame:
    """Right-handed principal-axis (a, b, c) reference frame for monomer A.

    Attributes:
        com: Center of mass in lab coordinates, shape (3,), Angstroms.
        moments: Principal moments of inertia (I_a, I_b, I_c) in amu * A^2
            sorted in ascending order (I_a <= I_b <= I_c).
        axes: Orthonormal 3x3 rotation matrix whose rows are unit vectors
            [e_a, e_b, e_c] with det(axes) == +1.0.
        primary_atom_index: Atom index used to fix the +a sign convention.
        secondary_atom_index: Atom index used to fix the +b sign convention.
    """

    com: np.ndarray
    moments: np.ndarray
    axes: np.ndarray
    primary_atom_index: int | None = None
    secondary_atom_index: int | None = None

    @property
    def e_a(self) -> np.ndarray:
        return np.asarray(self.axes[0], dtype=np.float64)

    @property
    def e_b(self) -> np.ndarray:
        return np.asarray(self.axes[1], dtype=np.float64)

    @property
    def e_c(self) -> np.ndarray:
        return np.asarray(self.axes[2], dtype=np.float64)

    def lab_to_frame(self, coords: np.ndarray) -> np.ndarray:
        """Transform point(s) from lab Cartesian coordinates to the a-b-c frame."""
        arr = np.asarray(coords, dtype=np.float64)
        return np.asarray((arr - self.com) @ self.axes.T, dtype=np.float64)

    def frame_to_lab(self, coords_frame: np.ndarray) -> np.ndarray:
        """Transform point(s) from the a-b-c frame back to lab Cartesian coordinates."""
        arr = np.asarray(coords_frame, dtype=np.float64)
        return np.asarray(arr @ self.axes + self.com, dtype=np.float64)

    def vec_lab_to_frame(self, vec: np.ndarray) -> np.ndarray:
        """Rotate displacement vector(s) from lab coordinates to the a-b-c frame."""
        arr = np.asarray(vec, dtype=np.float64)
        return np.asarray(arr @ self.axes.T, dtype=np.float64)

    def vec_frame_to_lab(self, vec_frame: np.ndarray) -> np.ndarray:
        """Rotate displacement vector(s) from the a-b-c frame to lab coordinates."""
        arr = np.asarray(vec_frame, dtype=np.float64)
        return np.asarray(arr @ self.axes, dtype=np.float64)


@dataclass(frozen=True)
class InternalCOMCoords:
    """Internal center-of-mass coordinates of partner B in monomer A's frame.

    Attributes:
        r_com: COM-to-COM distance in Angstroms (>= 0).
        theta_com_deg: In-plane polar angle in [0, 360) deg, atan2(y_b, x_a) % 360.
        phi_com_deg: Out-of-plane elevation angle in [-90, 90] deg, arcsin(z_c / R_COM).
        partner_dihedral_deg: Optional partner-frame dihedral angle in [-180, 180) deg.
    """

    r_com: float
    theta_com_deg: float
    phi_com_deg: float
    partner_dihedral_deg: float | None = None


@dataclass(frozen=True)
class ClashCheckResult:
    """Outcome of an interatomic minimum-distance clash filter."""

    status: ClashStatus
    min_distance_angstrom: float
    cutoff_angstrom: float
    closest_pair: tuple[int, int]


@dataclass(frozen=True)
class PolarGrid2D:
    """2D relaxed polar scan grid over (R_COM, theta_COM) at fixed phi_COM."""

    theta_deg: np.ndarray
    r_com_angstrom: np.ndarray
    phi_com_deg: float
    theta_step_deg: float
    r_step_angstrom: float

    @property
    def n_theta(self) -> int:
        return int(self.theta_deg.size)

    @property
    def n_r(self) -> int:
        return int(self.r_com_angstrom.size)

    def __len__(self) -> int:
        return self.n_theta * self.n_r

    def points(self) -> list[tuple[float, float, float]]:
        """Return ordered (r_com, theta_com_deg, phi_com_deg) grid points."""
        return [
            (float(r), float(theta), float(self.phi_com_deg))
            for theta in self.theta_deg
            for r in self.r_com_angstrom
        ]


def atomic_masses_from_symbols(symbols: Sequence[str]) -> np.ndarray:
    """Resolve atomic symbols to standard atomic weights in amu."""
    if not symbols:
        raise ValueError("symbols must be a non-empty sequence")
    masses: list[float] = []
    for sym in symbols:
        key = sym.strip().upper()
        if key not in ATOMIC_MASSES_AMU:
            raise KeyError(f"Unknown atomic symbol: {sym!r}")
        masses.append(ATOMIC_MASSES_AMU[key])
    return np.asarray(masses, dtype=np.float64)


def _validate_coords_and_masses(
    coords: np.ndarray,
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    coords_arr = np.asarray(coords, dtype=np.float64)
    masses_arr = np.asarray(masses, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3 or coords_arr.shape[0] < 1:
        raise ValueError(
            f"coords must have shape (N, 3) with N >= 1, got {coords_arr.shape}"
        )
    if masses_arr.ndim != 1 or masses_arr.shape[0] != coords_arr.shape[0]:
        raise ValueError(
            f"masses must have shape ({coords_arr.shape[0]},), got {masses_arr.shape}"
        )
    if not np.all(np.isfinite(coords_arr)) or not np.all(np.isfinite(masses_arr)):
        raise ValueError("coords and masses must be finite")
    if np.any(masses_arr <= 0.0):
        raise ValueError("all atomic masses must be strictly positive")
    return coords_arr, masses_arr


def compute_com(coords: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Compute center of mass (shape (3,)) in Angstroms."""
    coords_arr, masses_arr = _validate_coords_and_masses(coords, masses)
    total_mass = float(np.sum(masses_arr))
    return np.asarray(
        (masses_arr[:, None] * coords_arr).sum(axis=0) / total_mass,
        dtype=np.float64,
    )


def compute_inertia_tensor(
    coords: np.ndarray,
    masses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute COM and 3x3 mass-weighted inertia tensor in amu * A^2."""
    coords_arr, masses_arr = _validate_coords_and_masses(coords, masses)
    com = compute_com(coords_arr, masses_arr)
    rel = coords_arr - com
    r_sq = np.sum(rel * rel, axis=1)
    inertia = np.sum(masses_arr * r_sq) * np.eye(3, dtype=np.float64) - np.einsum(
        "i,ia,ib->ab", masses_arr, rel, rel
    )
    inertia = 0.5 * (inertia + inertia.T)
    return com, inertia


def _rank_atoms_deterministically(
    rel_coords: np.ndarray, masses: np.ndarray
) -> list[int]:
    """Rank atoms by (-mass, -||r_i||, index), invariant under SE(3) transforms."""
    radii = np.linalg.norm(rel_coords, axis=1)
    order = sorted(
        range(masses.shape[0]),
        key=lambda idx: (
            -round(float(masses[idx]), 6),
            -round(float(radii[idx]), 8),
            idx,
        ),
    )
    return order


def build_principal_frame(
    coords: np.ndarray,
    masses: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    primary_atom_index: int | None = None,
    secondary_atom_index: int | None = None,
    axis_tol: float = 1e-8,
) -> PrincipalFrame:
    """Construct a deterministic right-handed principal-axis (a, b, c) frame.

    Diagonalizes the mass-weighted inertia tensor with eigenvalues ordered
    I_a <= I_b <= I_c. Sign ambiguity of eigenvectors is eliminated by:
      1. Orienting +a toward the designated primary atom (or highest-mass
         non-COM atom with non-zero projection onto e_a).
      2. Orienting +b toward the designated secondary atom (or highest-ranked
         remaining atom with non-zero projection onto e_b).
      3. Enforcing right-handedness via e_c = e_a x e_b (det(axes) == +1).
    """
    if masses is None:
        if symbols is None:
            raise ValueError("Provide either masses or symbols")
        masses_arr = atomic_masses_from_symbols(symbols)
    else:
        masses_arr = np.asarray(masses, dtype=np.float64)

    coords_arr, masses_arr = _validate_coords_and_masses(coords, masses_arr)
    com, inertia = compute_inertia_tensor(coords_arr, masses_arr)
    rel = coords_arr - com

    eigenvalues, eigenvectors = np.linalg.eigh(inertia)
    # eigh returns eigenvalues in ascending order: I_a <= I_b <= I_c.
    moments = np.maximum(eigenvalues, 0.0)
    e_a = eigenvectors[:, 0].copy()
    e_b = eigenvectors[:, 1].copy()

    ranked = _rank_atoms_deterministically(rel, masses_arr)

    # Fix +a sign deterministically.
    chosen_primary: int | None = None
    primary_candidates = (
        [primary_atom_index] + [i for i in ranked if i != primary_atom_index]
        if primary_atom_index is not None
        else ranked
    )
    for idx in primary_candidates:
        proj_a = float(np.dot(e_a, rel[idx]))
        if abs(proj_a) > axis_tol:
            if proj_a < 0.0:
                e_a = -e_a
            chosen_primary = idx
            break

    # Fix +b sign deterministically.
    chosen_secondary: int | None = None
    if secondary_atom_index is not None:
        secondary_candidates = [secondary_atom_index] + [
            i for i in ranked if i != secondary_atom_index
        ]
    else:
        secondary_candidates = [i for i in ranked if i != chosen_primary] + (
            [chosen_primary] if chosen_primary is not None else []
        )

    for idx in secondary_candidates:
        proj_b = float(np.dot(e_b, rel[idx]))
        if abs(proj_b) > axis_tol:
            if proj_b < 0.0:
                e_b = -e_b
            chosen_secondary = idx
            break

    # Re-orthogonalize e_b against e_a for machine-precision orthonormality.
    e_a = e_a / np.linalg.norm(e_a)
    e_b = e_b - np.dot(e_b, e_a) * e_a
    e_b = e_b / np.linalg.norm(e_b)
    e_c = np.cross(e_a, e_b)
    e_c = e_c / np.linalg.norm(e_c)

    axes = np.vstack([e_a, e_b, e_c])
    return PrincipalFrame(
        com=com,
        moments=moments,
        axes=axes,
        primary_atom_index=chosen_primary,
        secondary_atom_index=chosen_secondary,
    )


def _normalize_theta_deg(theta_deg: float) -> float:
    val = float(theta_deg % 360.0)
    if val >= 360.0 or abs(val) < 1e-15:
        val = 0.0
    return val


def compute_partner_frame_dihedral(
    frame_a: PrincipalFrame,
    monomer_b_coords: np.ndarray,
    monomer_b_masses: np.ndarray,
    partner_ref_atom_index: int = 0,
    collinear_tol: float = 1e-8,
) -> float:
    """Compute partner-frame dihedral angle in [-180, 180) deg.

    Defined as the proper dihedral for the 4-point sequence:
      P1 = COM_A + e_c  (falls back to COM_A + e_a if R_vec || e_c)
      P2 = COM_A
      P3 = COM_B
      P4 = monomer_b_coords[partner_ref_atom_index]
    """
    b_coords, b_masses = _validate_coords_and_masses(monomer_b_coords, monomer_b_masses)
    if not (0 <= partner_ref_atom_index < b_coords.shape[0]):
        raise IndexError(
            f"partner_ref_atom_index {partner_ref_atom_index} out of range"
        )

    com_b = compute_com(b_coords, b_masses)
    b2 = com_b - frame_a.com
    b2_norm = float(np.linalg.norm(b2))
    if b2_norm < collinear_tol:
        raise ValueError("Monomer A and B centers of mass coincide; dihedral undefined")
    b2_hat = b2 / b2_norm

    ref_axis = frame_a.e_c
    if float(np.linalg.norm(np.cross(ref_axis, b2_hat))) < collinear_tol:
        ref_axis = frame_a.e_a

    # Signed dihedral using b1 = P2 - P1 = -ref_axis, b2 = P3 - P2, b3 = P4 - P3.
    b1 = -ref_axis
    b3 = b_coords[partner_ref_atom_index] - com_b
    n1 = np.cross(b1, b2_hat)
    n2 = np.cross(b2_hat, b3)
    n1_norm = float(np.linalg.norm(n1))
    n2_norm = float(np.linalg.norm(n2))
    if n1_norm < collinear_tol or n2_norm < collinear_tol:
        return 0.0

    n1_hat = n1 / n1_norm
    n2_hat = n2 / n2_norm
    m1 = np.cross(n1_hat, b2_hat)
    x = float(np.dot(n1_hat, n2_hat))
    y = float(np.dot(m1, n2_hat))
    angle = float(np.degrees(np.arctan2(y, x)))
    if angle >= 180.0:
        angle -= 360.0
    if abs(angle) < 1e-15:
        angle = 0.0
    return angle


def cartesian_to_com_internal(
    monomer_a_coords: np.ndarray,
    monomer_a_masses: np.ndarray,
    monomer_b_coords: np.ndarray,
    monomer_b_masses: np.ndarray,
    frame_a: PrincipalFrame | None = None,
    partner_ref_atom_index: int | None = None,
) -> InternalCOMCoords:
    """Convert dimer Cartesian coordinates to (R_COM, theta_COM, phi_COM)."""
    if frame_a is None:
        frame_a = build_principal_frame(monomer_a_coords, masses=monomer_a_masses)
    b_coords, b_masses = _validate_coords_and_masses(monomer_b_coords, monomer_b_masses)
    com_b = compute_com(b_coords, b_masses)
    delta_frame = frame_a.lab_to_frame(com_b)
    x_a, y_b, z_c = float(delta_frame[0]), float(delta_frame[1]), float(delta_frame[2])
    r_com = float(np.linalg.norm(delta_frame))
    if r_com == 0.0:
        theta_deg = 0.0
        phi_deg = 0.0
    else:
        theta_deg = _normalize_theta_deg(float(np.degrees(np.arctan2(y_b, x_a))))
        sin_phi = float(np.clip(z_c / r_com, -1.0, 1.0))
        phi_deg = float(np.degrees(np.arcsin(sin_phi)))
        if abs(phi_deg) < 1e-15:
            phi_deg = 0.0

    dihedral: float | None = None
    if partner_ref_atom_index is not None:
        dihedral = compute_partner_frame_dihedral(
            frame_a=frame_a,
            monomer_b_coords=b_coords,
            monomer_b_masses=b_masses,
            partner_ref_atom_index=partner_ref_atom_index,
        )

    return InternalCOMCoords(
        r_com=r_com,
        theta_com_deg=theta_deg,
        phi_com_deg=phi_deg,
        partner_dihedral_deg=dihedral,
    )


def com_internal_to_cartesian_vector(
    r_com: float,
    theta_com_deg: float,
    phi_com_deg: float = 0.0,
    frame_a: PrincipalFrame | None = None,
) -> np.ndarray:
    """Convert (R_COM, theta_COM, phi_COM) to a 3D Cartesian vector.

    If frame_a is None, returns [x_a, y_b, z_c] in monomer A's principal frame.
    If frame_a is provided, returns the partner COM position in lab coordinates.
    """
    if r_com < 0.0:
        raise ValueError(f"r_com must be non-negative, got {r_com}")
    if not (-90.0 <= phi_com_deg <= 90.0):
        raise ValueError(f"phi_com_deg must be in [-90, 90], got {phi_com_deg}")

    theta = np.radians(theta_com_deg)
    phi = np.radians(phi_com_deg)
    cos_phi = float(np.cos(phi))
    vec_frame = np.array(
        [
            r_com * cos_phi * float(np.cos(theta)),
            r_com * cos_phi * float(np.sin(theta)),
            r_com * float(np.sin(phi)),
        ],
        dtype=np.float64,
    )
    if frame_a is None:
        return vec_frame
    return frame_a.frame_to_lab(vec_frame)


def place_partner_at_com_coords(
    frame_a: PrincipalFrame,
    partner_coords: np.ndarray,
    partner_masses: np.ndarray,
    r_com: float,
    theta_com_deg: float,
    phi_com_deg: float = 0.0,
    partner_rotation: np.ndarray | None = None,
    align_partner_to_frame_a: bool = False,
) -> np.ndarray:
    """Place partner monomer B so its COM lies at (R_COM, theta_COM, phi_COM).

    Args:
        frame_a: PrincipalFrame of heavy monomer A.
        partner_coords: Partner atomic coordinates, shape (M, 3), Angstroms.
        partner_masses: Partner atomic masses, shape (M,), amu.
        r_com: Target COM-to-COM distance in Angstroms.
        theta_com_deg: Target in-plane polar angle in degrees.
        phi_com_deg: Target out-of-plane elevation angle in [-90, 90] deg.
        partner_rotation: Optional 3x3 proper rotation matrix applied to partner
            coordinates about partner COM before placement.
        align_partner_to_frame_a: If True, interpret partner coordinates (after
            partner_rotation) in monomer A's principal frame and rotate into lab.

    Returns:
        Placed partner coordinates in lab frame, shape (M, 3), Angstroms.
    """
    b_coords, b_masses = _validate_coords_and_masses(partner_coords, partner_masses)
    com_b = compute_com(b_coords, b_masses)
    rel_b = b_coords - com_b

    if partner_rotation is not None:
        rot = np.asarray(partner_rotation, dtype=np.float64)
        if rot.shape != (3, 3):
            raise ValueError(
                f"partner_rotation must have shape (3, 3), got {rot.shape}"
            )
        rel_b = rel_b @ rot.T

    if align_partner_to_frame_a:
        rel_b = frame_a.vec_frame_to_lab(rel_b)

    target_com_lab = com_internal_to_cartesian_vector(
        r_com=r_com,
        theta_com_deg=theta_com_deg,
        phi_com_deg=phi_com_deg,
        frame_a=frame_a,
    )
    return np.asarray(rel_b + target_com_lab, dtype=np.float64)


def check_interatomic_clash(
    monomer_a_coords: np.ndarray,
    monomer_b_coords: np.ndarray,
    min_distance_cutoff: float = 1.6,
) -> ClashCheckResult:
    """Evaluate minimum interatomic distance between monomer A and partner B."""
    a_arr = np.asarray(monomer_a_coords, dtype=np.float64)
    b_arr = np.asarray(monomer_b_coords, dtype=np.float64)
    if a_arr.ndim != 2 or a_arr.shape[1] != 3 or a_arr.shape[0] < 1:
        raise ValueError(f"monomer_a_coords must have shape (N, 3), got {a_arr.shape}")
    if b_arr.ndim != 2 or b_arr.shape[1] != 3 or b_arr.shape[0] < 1:
        raise ValueError(f"monomer_b_coords must have shape (M, 3), got {b_arr.shape}")
    if min_distance_cutoff <= 0.0:
        raise ValueError("min_distance_cutoff must be strictly positive")

    diffs = a_arr[:, None, :] - b_arr[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    flat_idx = int(np.argmin(dists))
    idx_a, idx_b = divmod(flat_idx, b_arr.shape[0])
    min_dist = float(dists[idx_a, idx_b])
    status: ClashStatus = "skipped_clash" if min_dist < min_distance_cutoff else "valid"
    return ClashCheckResult(
        status=status,
        min_distance_angstrom=min_dist,
        cutoff_angstrom=float(min_distance_cutoff),
        closest_pair=(int(idx_a), int(idx_b)),
    )


def generate_polar_theta_grid(step_deg: float = 5.0) -> np.ndarray:
    """Generate uniform [0, 360) deg polar angle grid with exact bin count."""
    if step_deg <= 0.0 or step_deg > 360.0:
        raise ValueError(f"step_deg must be in (0, 360], got {step_deg}")
    n_exact = 360.0 / step_deg
    n_bins = int(round(n_exact))
    if abs(n_exact - n_bins) > 1e-9:
        raise ValueError(f"step_deg={step_deg} does not evenly divide 360 degrees")
    return np.round(np.arange(n_bins, dtype=np.float64) * step_deg, 10)


def generate_r_com_grid(
    r_min: float = 2.8,
    r_max: float = 5.2,
    r_step: float = 0.2,
) -> np.ndarray:
    """Generate inclusive radial COM grid in Angstroms."""
    if r_min <= 0.0 or r_max < r_min or r_step <= 0.0:
        raise ValueError(
            f"Invalid radial grid bounds: r_min={r_min}, r_max={r_max}, r_step={r_step}"
        )
    n_intervals_exact = (r_max - r_min) / r_step
    n_intervals = int(round(n_intervals_exact))
    if abs(n_intervals_exact - n_intervals) > 1e-9:
        raise ValueError(
            f"(r_max - r_min)={r_max - r_min} is not evenly divisible "
            f"by r_step={r_step}"
        )
    return np.round(r_min + np.arange(n_intervals + 1, dtype=np.float64) * r_step, 10)


def generate_2d_relaxed_polar_grid(
    theta_step_deg: float = 5.0,
    r_min: float = 2.8,
    r_max: float = 5.2,
    r_step: float = 0.2,
    phi_com_deg: float = 0.0,
) -> PolarGrid2D:
    """Generate a 2D relaxed polar grid over (R_COM, theta_COM) at fixed phi_COM."""
    if not (-90.0 <= phi_com_deg <= 90.0):
        raise ValueError(f"phi_com_deg must be in [-90, 90], got {phi_com_deg}")
    theta_grid = generate_polar_theta_grid(step_deg=theta_step_deg)
    r_grid = generate_r_com_grid(r_min=r_min, r_max=r_max, r_step=r_step)
    return PolarGrid2D(
        theta_deg=theta_grid,
        r_com_angstrom=r_grid,
        phi_com_deg=float(phi_com_deg),
        theta_step_deg=float(theta_step_deg),
        r_step_angstrom=float(r_step),
    )


def generate_legacy_15deg_polar_grid(
    r_min: float = 2.8,
    r_max: float = 5.2,
    r_step: float = 0.2,
    phi_com_deg: float = 0.0,
) -> PolarGrid2D:
    """Legacy 15-deg 2D polar reference grid (24 theta bins: 0, 15, ..., 345 deg)."""
    return generate_2d_relaxed_polar_grid(
        theta_step_deg=15.0,
        r_min=r_min,
        r_max=r_max,
        r_step=r_step,
        phi_com_deg=phi_com_deg,
    )


def generate_canonical_5deg_polar_grid(
    r_min: float = 2.8,
    r_max: float = 5.2,
    r_step: float = 0.2,
    phi_com_deg: float = 0.0,
) -> PolarGrid2D:
    """New canonical 5-deg 2D relaxed polar grid (72 theta bins: 0, 5, ..., 355 deg)."""
    return generate_2d_relaxed_polar_grid(
        theta_step_deg=5.0,
        r_min=r_min,
        r_max=r_max,
        r_step=r_step,
        phi_com_deg=phi_com_deg,
    )


def generate_tier1_mlff_valley_grid() -> np.ndarray:
    """Tier-1 MLFF 0.1-deg 1D valley scan grid (3,600 bins: 0.0 to 359.9 deg)."""
    return generate_polar_theta_grid(step_deg=0.1)


def generate_tier2_gpu4pyscf_valley_grid() -> np.ndarray:
    """Tier-2 GPU4PySCF 1.0-deg 1D valley scan grid (360 bins: 0.0 to 359.0 deg)."""
    return generate_polar_theta_grid(step_deg=1.0)

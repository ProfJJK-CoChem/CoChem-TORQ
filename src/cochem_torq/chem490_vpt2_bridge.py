"""CHEM 490 Wk 7/9 VdW Torsional Scan + ORCA 6.1.1 VPT2 Handoff Bridge.

Provides:
1. ``parse_orca_vpt2_rotational_constants``: Parses authentic ORCA 6.1.1
   rotational constants (Be in cm^-1/MHz), VPT2 vibrational corrections
   (Delta B_vib = B0 - Be -> A0, B0, C0), harmonic/anharmonic ZPVE, quartic
   centrifugal distortion constants, and principal-axis dipole components with
   SHA-256 provenance of the raw ``.out`` file. Strictly separates equilibrium
   Be from ground-state B0: when no VPT2 block is present, ``b0_status`` is
   ``"PENDING"`` and ``delta_b_vib_mhz`` is ``None`` (never ``0.0``).
2. ``export_spyfy_geom_handoff``: Exports a versioned JSON + Pickett
   ``.var`` / ``.int`` seed packet (``cochem.torq.vpt2-spectroscopy-handoff/1``,
   ``collaborator_institution: "Tennessee Tech University"``) for CoChem-SPYFY
   and CoChem-GEOM semi-experimental ``r_e^SE`` analysis (with
   ``re_se_status = "PENDING"`` until isotope-specific Delta B_vib and
   experimental B0 are supplied).
3. ``run_relaxed_1d_torsional_scan``: Executes a genuine PySCF + geomeTRIC
   constrained 1D relaxed torsional PES scan (e.g., H2O2 internal rotation)
   returning barrier heights in cm^-1 and kcal/mol with SHA-256 provenance.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .units import CONSTANTS_PROFILE, conversion_factor

HANDOFF_SCHEMA: Literal["cochem.torq.vpt2-spectroscopy-handoff/1"] = (
    "cochem.torq.vpt2-spectroscopy-handoff/1"
)
SCAN_SCHEMA: Literal["cochem.torq.relaxed-torsional-scan/1"] = (
    "cochem.torq.relaxed-torsional-scan/1"
)
COLLABORATOR_INSTITUTION: Literal["Tennessee Tech University"] = (
    "Tennessee Tech University"
)
CM1_TO_MHZ = conversion_factor("cm^-1", "MHz", equivalence="spectroscopic")
HARTREE_TO_CM1 = conversion_factor("hartree", "cm^-1", equivalence="spectroscopic")
HARTREE_TO_KCAL_MOL = conversion_factor("hartree", "kcal/mol", equivalence="molar")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RotationalTriple(_StrictModel):
    """Principal-axis rotational constants ordered A >= B >= C."""

    a: float
    b: float
    c: float
    unit: Literal["cm^-1", "MHz"]


class VibrationalCorrectionTriple(_StrictModel):
    """Anharmonic vibrational shifts Delta B_vib = B_0 - B_e (A, B, C)."""

    delta_a: float
    delta_b: float
    delta_c: float
    unit: Literal["cm^-1", "MHz"]


class DipoleComponents(_StrictModel):
    """Electric dipole components along rotational axes (a, b, c) in Debye."""

    mu_a_debye: float
    mu_b_debye: float
    mu_c_debye: float
    magnitude_debye: float
    method_label: str | None = None


class QuarticDistortionConstants(_StrictModel):
    """Watson S- and/or A-reduced quartic centrifugal distortion constants."""

    s_reduced_cm1: dict[str, float] | None = None
    s_reduced_mhz: dict[str, float] | None = None
    a_reduced_cm1: dict[str, float] | None = None
    a_reduced_mhz: dict[str, float] | None = None


class ZpveSummary(_StrictModel):
    """Harmonic and anharmonic zero-point vibrational energy summary."""

    harmonic_cm1: float | None = None
    harmonic_hartree: float | None = None
    anharmonic_correction_cm1: float | None = None
    rotvib_correction_cm1: float | None = None
    total_anharmonic_cm1: float | None = None


class OrcaVpt2RotationalRecord(_StrictModel):
    """Authenticated rotational and VPT2 spectroscopy record from ORCA 6.1.1."""

    schema_version: Literal["cochem.torq.orca-vpt2-rotational/1"] = (
        "cochem.torq.orca-vpt2-rotational/1"
    )
    source_path: str
    source_filename: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_size_bytes: int = Field(gt=0)
    orca_version: str | None
    terminated_normally: bool
    has_vpt2_block: bool
    b0_status: Literal["AVAILABLE", "PENDING"]
    be_cm1: RotationalTriple
    be_mhz: RotationalTriple
    delta_b_vib_cm1: VibrationalCorrectionTriple | None
    delta_b_vib_mhz: VibrationalCorrectionTriple | None
    b0_cm1: RotationalTriple | None
    b0_mhz: RotationalTriple | None
    zpve: ZpveSummary
    quartic_cdc: QuarticDistortionConstants | None
    dipole: DipoleComponents | None
    constants_profile: str = CONSTANTS_PROFILE
    scientific_notes: tuple[str, ...]


class SpyfyGeomHandoffPacket(_StrictModel):
    """Versioned CoChem-SPYFY & CoChem-GEOM spectroscopy handoff packet."""

    schema_version: Literal["cochem.torq.vpt2-spectroscopy-handoff/1"] = HANDOFF_SCHEMA
    molecule_id: str = Field(min_length=1)
    collaborator_institution: Literal["Tennessee Tech University"] = (
        COLLABORATOR_INSTITUTION
    )
    b0_status: Literal["AVAILABLE", "PENDING"]
    re_se_status: Literal["PENDING"] = "PENDING"
    re_se_pending_reason: str = (
        "Semi-experimental r_e^SE awaits isotope-specific Delta B_vib "
        "and experimental B_0 constants."
    )
    pickett_parameter_basis: Literal["B0_vpt2", "Be_equilibrium_only_not_B0"]
    pickett_reduction: Literal["S"] = "S"
    pickett_representation: Literal["Ir"] = "Ir"
    source_orca_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_orca_filename: str
    rotational_record: OrcaVpt2RotationalRecord
    dipole_used_debye: tuple[float, float, float] | None
    dipole_source_sha256: str | None = None
    pickett_var_filename: str
    pickett_var_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pickett_int_filename: str
    pickett_int_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    constants_profile: str = CONSTANTS_PROFILE


class PyscfMethodSpec(_StrictModel):
    """Parsed, fail-closed PySCF electronic-structure method specification."""

    requested_method: str
    canonical_method: str
    is_dft: bool
    xc: str | None = None
    dispersion: Literal["d3bj", "d4"] | None = None
    nlc: Literal["vv10"] | None = None
    dft_grid_level: int | None = None
    nlc_grid_level: int | None = None


_SUPPORTED_DFT_XC: dict[str, str] = {
    "b3lyp": "b3lyp",
    "r2scan": "r2scan",
    "pbe": "pbe",
    "pbe0": "pbe0",
    "tpss": "tpss",
}
_SUPPORTED_VV10_XC: dict[str, str] = {
    "wb97x-v": "wb97x-v",
    "wb97x_v": "wb97x-v",
    "wb97m-v": "wb97m-v",
    "wb97m_v": "wb97m-v",
    "b97m-v": "b97m-v",
    "b97m_v": "b97m-v",
}
_SUPPORTED_DISPERSION_SUFFIXES: dict[str, Literal["d3bj", "d4"]] = {
    "-d3bj": "d3bj",
    "-d4": "d4",
}
_KNOWN_UNSUPPORTED_DISP_TOKENS: tuple[str, ...] = (
    "-d3zero",
    "-d3(0)",
    "-d3(bj)",
    "-d3m",
    "-d3mbj",
    "-d3",
    "-d2",
    "-d4s",
    "-nl",
    "-vv10",
    "-mbd",
    "-ts",
    "-vdw",
    "-disp",
)


def _parse_pyscf_method(
    method: str,
    *,
    dft_grid_level: int = 4,
    nlc_grid_level: int = 2,
) -> PyscfMethodSpec:
    """Parse a clean PySCF method label; fail closed on unsupported tokens or G7."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("Method label must be a non-empty string.")
    if isinstance(dft_grid_level, bool) or not isinstance(dft_grid_level, int):
        raise ValueError("dft_grid_level must be an integer.")
    if isinstance(nlc_grid_level, bool) or not isinstance(nlc_grid_level, int):
        raise ValueError("nlc_grid_level must be an integer.")

    raw = method.strip()
    lowered = raw.lower()

    if lowered in {"rhf", "hf"}:
        return PyscfMethodSpec(
            requested_method=raw,
            canonical_method="rhf",
            is_dft=False,
        )

    if dft_grid_level < 4:
        raise ValueError(
            f"DFT dft_grid_level must be >= 4 (got {dft_grid_level}; "
            "PySCF default level 3 is forbidden for torsional PES scans)."
        )

    # Check VV10 NLC functionals first (Guard G7 forbids combining NLC with disp)
    if lowered in _SUPPORTED_VV10_XC:
        if nlc_grid_level < 2:
            raise ValueError(
                f"VV10 nlc_grid_level must be >= 2 (got {nlc_grid_level})."
            )
        canonical_xc = _SUPPORTED_VV10_XC[lowered]
        return PyscfMethodSpec(
            requested_method=raw,
            canonical_method=canonical_xc,
            is_dft=True,
            xc=canonical_xc,
            dispersion=None,
            nlc="vv10",
            dft_grid_level=dft_grid_level,
            nlc_grid_level=nlc_grid_level,
        )

    for vv10_alias in _SUPPORTED_VV10_XC:
        if lowered.startswith(f"{vv10_alias}-"):
            suffix = lowered[len(vv10_alias) :]
            raise ValueError(
                f"Guard G7 violation: cannot combine VV10 nonlocal correlation "
                f"functional {vv10_alias!r} with empirical dispersion suffix "
                f"{suffix!r} (nlc + disp double-counts dispersion)."
            )

    # Parse supported empirical dispersion suffixes (-d3bj, -d4)
    dispersion: Literal["d3bj", "d4"] | None = None
    base_xc = lowered
    for suffix, disp_code in _SUPPORTED_DISPERSION_SUFFIXES.items():
        if lowered.endswith(suffix):
            base_xc = lowered[: -len(suffix)]
            dispersion = disp_code
            break

    if dispersion is None:
        for bad_suffix in _KNOWN_UNSUPPORTED_DISP_TOKENS:
            if lowered.endswith(bad_suffix):
                raise ValueError(
                    f"Unsupported dispersion token {bad_suffix!r} in method "
                    f"{method!r}; supported dispersion suffixes are '-d3bj' "
                    "and '-d4' (or intrinsic VV10 functionals wb97x-v / "
                    "wb97m-v / b97m-v). Refusing to silently strip dispersion."
                )

    if base_xc in {"rhf", "hf"}:
        raise ValueError(
            f"Empirical dispersion {dispersion!r} is not supported on "
            f"Hartree-Fock method {method!r}."
        )

    if base_xc in _SUPPORTED_VV10_XC:
        raise ValueError(
            f"Guard G7 violation: cannot combine VV10 nonlocal correlation "
            f"functional {base_xc!r} with empirical dispersion {dispersion!r} "
            "(nlc + disp double-counts dispersion)."
        )

    if base_xc not in _SUPPORTED_DFT_XC:
        raise ValueError(
            f"Unsupported PySCF torsional-scan method {method!r}. Supported: "
            "'rhf', bare/D3BJ/D4 forms of "
            f"{sorted(_SUPPORTED_DFT_XC)}, or VV10 functionals "
            f"{sorted(set(_SUPPORTED_VV10_XC.values()))}."
        )

    canonical_xc = _SUPPORTED_DFT_XC[base_xc]
    canonical_method = (
        f"{canonical_xc}-{dispersion}" if dispersion is not None else canonical_xc
    )
    return PyscfMethodSpec(
        requested_method=raw,
        canonical_method=canonical_method,
        is_dft=True,
        xc=canonical_xc,
        dispersion=dispersion,
        nlc=None,
        dft_grid_level=dft_grid_level,
        nlc_grid_level=None,
    )


def _observed_dispersion_model(mf: Any) -> str | None:
    """Return the active empirical dispersion label on a PySCF SCF object."""
    native = getattr(mf, "_cochem_dispersion_model", None)
    if isinstance(native, str) and native.strip():
        return native.strip().lower()
    raw_disp = getattr(mf, "disp", None)
    if isinstance(raw_disp, str) and raw_disp.strip():
        return raw_disp.strip().lower()
    return None


def _apply_dftd4_to_scf(mf: Any) -> Any:
    """Attach authentic DFT-D4 energy + analytical gradients to a PySCF SCF object."""
    try:
        from dftd4.pyscf import energy as d4_energy
    except ImportError:
        d4_energy = None

    if d4_energy is not None:
        wrapped: Any = d4_energy(mf)
        if getattr(wrapped, "with_dftd4", None) is not None:
            wrapped.with_dftd4.stdout = wrapped.mol.stdout
        wrapped._cochem_dispersion_model = "d4"
        return wrapped

    try:
        import pyscf.dispersion as _pyscf_dispersion  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Authentic DFT-D4 backend ('dftd4.pyscf' or 'pyscf.dispersion') is "
            "required for D4 dispersion; refusing to silently drop dispersion."
        ) from exc
    mf.disp = "d4"
    mf._cochem_dispersion_model = "d4"
    return mf


def _apply_dftd3_bj_to_scf(mf: Any, xc: str) -> Any:
    """Attach authentic DFT-D3(BJ) energy and gradients to a PySCF SCF object."""
    import importlib

    dftd3_iface: Any = None
    try:
        dftd3_iface = importlib.import_module("dftd3.interface")
    except ImportError:
        dftd3_iface = None

    if dftd3_iface is not None:
        from pyscf import gto, lib

        # Fail closed immediately if the functional has no tabulated D3(BJ) parameters
        damping_param = dftd3_iface.RationalDampingParam(method=xc, atm=False)

        class _NativeDFTD3BJ:
            def __init__(self, mol: Any, param: Any) -> None:
                self.mol = mol
                self.param = param
                self.edisp: float | None = None
                self.grads: np.ndarray[Any, Any] | None = None

            def kernel(self) -> tuple[float, np.ndarray[Any, Any]]:
                numbers = np.asarray(
                    [gto.charge(sym) for sym in self.mol.elements], dtype=np.int32
                )
                positions_bohr = np.asarray(
                    self.mol.atom_coords(unit="Bohr"), dtype=np.float64
                )
                res = dftd3_iface.DispersionModel(
                    numbers, positions_bohr
                ).get_dispersion(self.param, grad=True)
                edisp = float(res["energy"])
                grads = np.asarray(res["gradient"], dtype=np.float64)
                self.edisp = edisp
                self.grads = grads
                return edisp, grads

            def reset(self, mol: Any) -> _NativeDFTD3BJ:
                if mol is not None:
                    self.mol = mol
                return self

        def _wrap_d3_grad(mfgrad: Any) -> Any:
            base_grad_cls = mfgrad.__class__

            class _DFTD3BJGrad(base_grad_cls):  # type: ignore[valid-type,misc]
                def grad_nuc(
                    self, mol: Any = None, atmlst: Any = None
                ) -> np.ndarray[Any, Any]:
                    nuc_g = np.asarray(
                        base_grad_cls.grad_nuc(self, mol, atmlst), dtype=np.float64
                    )
                    with_d3 = getattr(self.base, "with_dftd3", None)
                    if with_d3 is not None:
                        if mol is not None and mol is not with_d3.mol:
                            with_d3.reset(mol)
                        _, disp_g = with_d3.kernel()
                        if atmlst is not None:
                            disp_g = disp_g[np.asarray(atmlst, dtype=int)]
                        nuc_g = nuc_g + disp_g
                    return nuc_g

            wrapped_grad: Any = _DFTD3BJGrad.__new__(_DFTD3BJGrad)
            wrapped_grad.__dict__.update(mfgrad.__dict__)
            return wrapped_grad

        base_scf_cls = mf.__class__

        class _DFTD3BJSCF(base_scf_cls):  # type: ignore[valid-type,misc]
            def __init__(self, method: Any, with_dftd3: _NativeDFTD3BJ) -> None:
                self.__dict__.update(method.__dict__)
                self.with_dftd3 = with_dftd3
                self._cochem_dispersion_model = "d3bj"
                self._keys.update(["with_dftd3", "_cochem_dispersion_model"])

            def energy_nuc(self) -> float:
                enuc = float(base_scf_cls.energy_nuc(self))
                if self.with_dftd3 is not None:
                    edisp, _ = self.with_dftd3.kernel()
                    self.scf_summary["dispersion"] = edisp
                    enuc += edisp
                return enuc

            def reset(self, mol: Any = None) -> Any:
                if self.with_dftd3 is not None and mol is not None:
                    self.with_dftd3.reset(mol)
                return base_scf_cls.reset(self, mol)

            def nuc_grad_method(self) -> Any:
                return _wrap_d3_grad(base_scf_cls.nuc_grad_method(self))

            Gradients = lib.alias(nuc_grad_method, alias_name="Gradients")

        return _DFTD3BJSCF(mf, _NativeDFTD3BJ(mf.mol, damping_param))

    try:
        import pyscf.dispersion as _pyscf_dispersion  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Authentic DFT-D3(BJ) backend ('dftd3' or 'pyscf.dispersion') is "
            "required for D3(BJ) dispersion; refusing to silently drop dispersion."
        ) from exc
    mf.disp = "d3bj"
    mf._cochem_dispersion_model = "d3bj"
    return mf


def _build_pyscf_scf(
    mol: Any,
    method: str,
    *,
    dft_grid_level: int = 4,
    nlc_grid_level: int = 2,
    conv_tol: float = 1e-10,
) -> Any:
    """Build a PySCF SCF/KS object with explicit DFT grids, dispersion, and Guard G7."""
    from pyscf import dft, scf

    spec = _parse_pyscf_method(
        method,
        dft_grid_level=dft_grid_level,
        nlc_grid_level=nlc_grid_level,
    )
    is_open_shell = bool(getattr(mol, "spin", 0))
    mf: Any
    if not spec.is_dft:
        mf = scf.UHF(mol) if is_open_shell else scf.RHF(mol)
    else:
        mf = dft.UKS(mol) if is_open_shell else dft.RKS(mol)
        assert spec.xc is not None
        assert spec.dft_grid_level is not None
        mf.xc = spec.xc
        mf.grids.level = spec.dft_grid_level
        if spec.nlc is not None and spec.dispersion is not None:
            raise ValueError("Guard G7 violation: cannot set both mf.nlc and mf.disp.")
        if spec.nlc is not None:
            assert spec.nlc_grid_level is not None
            mf.nlc = spec.nlc
            mf.nlcgrids.level = spec.nlc_grid_level
        if spec.dispersion == "d4":
            mf = _apply_dftd4_to_scf(mf)
        elif spec.dispersion == "d3bj":
            mf = _apply_dftd3_bj_to_scf(mf, spec.xc)
    mf.conv_tol = conv_tol
    return mf


class TorsionalScanPoint(_StrictModel):
    """Single relaxed constrained-optimization point on a 1D torsional PES."""

    index: int = Field(ge=0)
    target_dihedral_deg: float
    achieved_dihedral_deg: float
    energy_hartree: float
    relative_energy_cm1: float
    relative_energy_kcal_mol: float
    scf_converged: bool
    geometry_angstrom: tuple[tuple[float, float, float], ...]
    point_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RelaxedTorsionalScanReceipt(_StrictModel):
    """Provenance-bearing receipt for a real PySCF + geomeTRIC 1D torsional scan."""

    schema_version: Literal["cochem.torq.relaxed-torsional-scan/1"] = SCAN_SCHEMA
    molecule_id: str = Field(min_length=1)
    collaborator_institution: Literal["Tennessee Tech University"] = (
        COLLABORATOR_INSTITUTION
    )
    symbols: tuple[str, ...]
    charge: int
    multiplicity: int
    method: str
    basis: str
    engine: Literal["pyscf"] = "pyscf"
    engine_version: str
    optimizer: Literal["geomeTRIC"] = "geomeTRIC"
    optimizer_version: str
    dihedral_atom_indices_0based: tuple[int, int, int, int]
    signed_dihedral: bool = False
    dft_grid_level: int | None = None
    nlc_grid_level: int | None = None
    dispersion_applied: str | None = None
    nlc_applied: str | None = None
    scan_direction: Literal["forward", "reverse", "bidirectional"] = "forward"
    grid_extrema_not_refined_stationary_points: bool = True
    stationary_point_caveat: str = (
        "Grid extrema are constrained 1D scan points, not separately refined "
        "unconstrained stationary points (minima or transition states) verified "
        "by Hessian eigenvalues."
    )
    points: tuple[TorsionalScanPoint, ...]
    reverse_points: tuple[TorsionalScanPoint, ...] | None = None
    max_hysteresis_hartree: float | None = None
    max_hysteresis_cm1: float | None = None
    max_hysteresis_kcal_mol: float | None = None
    hysteresis_detected: bool | None = None
    min_energy_hartree: float
    equilibrium_dihedral_deg: float
    cis_barrier_cm1: float | None
    cis_barrier_kcal_mol: float | None
    trans_barrier_cm1: float | None
    trans_barrier_kcal_mol: float | None
    max_barrier_cm1: float
    max_barrier_kcal_mol: float
    constants_profile: str = CONSTANTS_PROFILE
    scan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _parse_float_triple(line: str) -> tuple[float, float, float] | None:
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", line)
    if len(nums) < 3:
        return None
    vals = (float(nums[-3]), float(nums[-2]), float(nums[-1]))
    if not all(math.isfinite(v) for v in vals):
        return None
    return vals


def _order_abc_with_shifts(
    be_xyz: tuple[float, float, float],
    b0_xyz: tuple[float, float, float] | None = None,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float] | None,
    tuple[int, int, int],
]:
    """Order principal-axis constants so A >= B >= C while tracking axis mapping."""
    order = sorted(range(3), key=lambda idx: be_xyz[idx], reverse=True)
    perm = (order[0], order[1], order[2])
    be_abc = (be_xyz[perm[0]], be_xyz[perm[1]], be_xyz[perm[2]])
    b0_abc = (
        (b0_xyz[perm[0]], b0_xyz[perm[1]], b0_xyz[perm[2]])
        if b0_xyz is not None
        else None
    )
    return be_abc, b0_abc, perm


def _parse_quartic_block(lines: list[str]) -> QuarticDistortionConstants | None:
    """Parse ORCA 6.1.1 Watson s-reduced and a-reduced quartic CDCs in cm^-1."""
    s_cm1: dict[str, float] = {}
    a_cm1: dict[str, float] = {}
    section: Literal["none", "s", "a"] = "none"
    val_re = re.compile(
        r"^\s*(DJ|DK|DJK|D1|D2|DelJ|DelK|DelJK|delJ|delK)\s+"
        r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$"
    )
    for line in lines:
        stripped = line.strip()
        if stripped == "s-reduced":
            section = "s"
            continue
        if stripped == "a-reduced":
            section = "a"
            continue
        if section != "none" and (
            stripped.startswith("writing CDCs")
            or stripped.startswith("Generating anharmonicity")
            or stripped.startswith("....")
        ):
            section = "none"
            continue
        if section in {"s", "a"}:
            match = val_re.match(line)
            if match is not None:
                key, raw_val = match.groups()
                parsed = float(raw_val)
                if math.isfinite(parsed):
                    if section == "s":
                        s_cm1[key] = parsed
                    else:
                        a_cm1[key] = parsed
    if not s_cm1 and not a_cm1:
        return None
    s_mhz = {k: v * CM1_TO_MHZ for k, v in s_cm1.items()} if s_cm1 else None
    a_mhz = {k: v * CM1_TO_MHZ for k, v in a_cm1.items()} if a_cm1 else None
    return QuarticDistortionConstants(
        s_reduced_cm1=s_cm1 or None,
        s_reduced_mhz=s_mhz,
        a_reduced_cm1=a_cm1 or None,
        a_reduced_mhz=a_mhz,
    )


def _parse_zpve(lines: list[str]) -> ZpveSummary:
    """Parse harmonic and (if present) anharmonic/rotvib ZPVE from ORCA output."""
    harm_cm1: float | None = None
    harm_eh: float | None = None
    anharm_cm1: float | None = None
    rotvib_cm1: float | None = None
    total_anharm_cm1: float | None = None

    in_vpt2_zpe = False
    for line in lines:
        if "Zero point energy" in line and "Eh" in line:
            match = re.search(r"([-+]?\d+\.\d+)\s+Eh", line)
            if match is not None:
                harm_eh = float(match.group(1))
                harm_cm1 = harm_eh * HARTREE_TO_CM1
        elif "anharmonic zpe contrib." in line:
            match = re.search(r"([-+]?\d+\.\d+)", line)
            if match is not None:
                anharm_cm1 = float(match.group(1))
        elif line.lstrip().startswith("harmonic zpe contrib."):
            match = re.search(r"([-+]?\d+\.\d+)", line)
            if match is not None:
                harm_cm1 = float(match.group(1))
                harm_eh = harm_cm1 / HARTREE_TO_CM1
        elif "rotvib zpe contrib." in line:
            match = re.search(r"([-+]?\d+\.\d+)", line)
            if match is not None:
                rotvib_cm1 = float(match.group(1))
        elif "Zero-point ro-vibrational energy [1/cm]" in line:
            in_vpt2_zpe = True
        elif in_vpt2_zpe:
            if line.strip().startswith("Total:"):
                match = re.search(r"([-+]?\d+\.\d+)", line)
                if match is not None:
                    total_anharm_cm1 = float(match.group(1))
                in_vpt2_zpe = False
            elif line.strip().startswith("Overtones") or line.strip().startswith("==="):
                in_vpt2_zpe = False

    if (
        total_anharm_cm1 is None
        and harm_cm1 is not None
        and anharm_cm1 is not None
        and rotvib_cm1 is not None
    ):
        total_anharm_cm1 = harm_cm1 + anharm_cm1 + rotvib_cm1

    return ZpveSummary(
        harmonic_cm1=harm_cm1,
        harmonic_hartree=harm_eh,
        anharmonic_correction_cm1=anharm_cm1,
        rotvib_correction_cm1=rotvib_cm1,
        total_anharmonic_cm1=total_anharm_cm1,
    )


def _parse_last_dipole(lines: list[str]) -> DipoleComponents | None:
    """Parse the last rotational-axis dipole block (highest-level density)."""
    last_method: str | None = None
    last_mag_debye: float | None = None
    last_rot_debye: tuple[float, float, float] | None = None
    last_rot_method: str | None = None

    for idx, line in enumerate(lines):
        if line.strip().startswith("Method") and ":" in line:
            last_method = line.split(":", 1)[1].strip()
        elif "Magnitude (Debye)" in line and ":" in line:
            match = re.search(r"([-+]?\d+\.\d+)", line)
            if match is not None:
                last_mag_debye = float(match.group(1))
        elif "Dipole components along the rotational axes:" in line:
            for offset in range(1, 5):
                if idx + offset >= len(lines):
                    break
                candidate = lines[idx + offset]
                if "x,y,z [Debye]" in candidate:
                    triple = _parse_float_triple(candidate)
                    if triple is not None:
                        last_rot_debye = triple
                        last_rot_method = last_method
                    break

    if last_rot_debye is None:
        return None
    mu_a, mu_b, mu_c = last_rot_debye
    mag = (
        last_mag_debye
        if last_mag_debye is not None
        else math.sqrt(mu_a**2 + mu_b**2 + mu_c**2)
    )
    return DipoleComponents(
        mu_a_debye=mu_a,
        mu_b_debye=mu_b,
        mu_c_debye=mu_c,
        magnitude_debye=mag,
        method_label=last_rot_method,
    )


def parse_orca_vpt2_rotational_constants(
    out_path: str | Path,
) -> OrcaVpt2RotationalRecord:
    """Parse authentic ORCA 6.1.1 rotational constants and VPT2 shifts.

    Strict scientific separation:
    - If a VPT2 ``Rotational constants B_e and B_0 [1/cm]`` block is present,
      records ``b0_status = "AVAILABLE"`` and computes
      ``Delta B_vib = B_0 - B_e`` so that ``B_e + Delta B_vib == B_0``.
    - If only harmonic/equilibrium ``Rotational constants`` are present (no VPT2
      block), explicitly records ``b0_status = "PENDING"`` and sets
      ``delta_b_vib_cm1 = delta_b_vib_mhz = b0_cm1 = b0_mhz = None``.
      Equilibrium ``B_e`` is NEVER equated with ``B_0``.
    """
    path = Path(out_path).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"ORCA output file must be a nonempty regular file: {path}")

    raw_bytes = path.read_bytes()
    source_sha256 = _sha256_bytes(raw_bytes)
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    version_match = re.search(r"Program Version\s+([0-9]+\.[0-9]+\.[0-9]+)", text)
    orca_version = version_match.group(1) if version_match is not None else None
    terminated_normally = "****ORCA TERMINATED NORMALLY****" in text

    vpt2_be_xyz: tuple[float, float, float] | None = None
    vpt2_b0_xyz: tuple[float, float, float] | None = None
    for idx, line in enumerate(lines):
        if "Rotational constants B_e and B_0 [1/cm]" in line:
            for offset in range(1, 10):
                if idx + offset >= len(lines):
                    break
                row = lines[idx + offset].strip()
                if row.startswith("B_e ") or row.startswith("B_e\t"):
                    vpt2_be_xyz = _parse_float_triple(row)
                elif row.startswith("B_0 ") or row.startswith("B_0\t"):
                    vpt2_b0_xyz = _parse_float_triple(row)
            break

    eq_cm1_xyz: tuple[float, float, float] | None = None
    eq_mhz_xyz: tuple[float, float, float] | None = None
    for line in lines:
        if "Rotational constants in cm-1:" in line:
            parsed = _parse_float_triple(line)
            if parsed is not None:
                eq_cm1_xyz = parsed
        elif "Rotational constants in MHz :" in line:
            parsed = _parse_float_triple(line)
            if parsed is not None:
                eq_mhz_xyz = parsed

    notes: list[str] = []
    if vpt2_be_xyz is not None and vpt2_b0_xyz is not None:
        has_vpt2 = True
        b0_status: Literal["AVAILABLE", "PENDING"] = "AVAILABLE"
        be_abc_cm1, b0_abc_cm1, _ = _order_abc_with_shifts(vpt2_be_xyz, vpt2_b0_xyz)
        assert b0_abc_cm1 is not None
        be_cm1 = RotationalTriple(
            a=be_abc_cm1[0], b=be_abc_cm1[1], c=be_abc_cm1[2], unit="cm^-1"
        )
        b0_cm1_val = RotationalTriple(
            a=b0_abc_cm1[0], b=b0_abc_cm1[1], c=b0_abc_cm1[2], unit="cm^-1"
        )
        be_mhz = RotationalTriple(
            a=be_cm1.a * CM1_TO_MHZ,
            b=be_cm1.b * CM1_TO_MHZ,
            c=be_cm1.c * CM1_TO_MHZ,
            unit="MHz",
        )
        b0_mhz_val = RotationalTriple(
            a=b0_cm1_val.a * CM1_TO_MHZ,
            b=b0_cm1_val.b * CM1_TO_MHZ,
            c=b0_cm1_val.c * CM1_TO_MHZ,
            unit="MHz",
        )
        b0_cm1: RotationalTriple | None = b0_cm1_val
        b0_mhz: RotationalTriple | None = b0_mhz_val
        delta_cm1: VibrationalCorrectionTriple | None = VibrationalCorrectionTriple(
            delta_a=b0_cm1_val.a - be_cm1.a,
            delta_b=b0_cm1_val.b - be_cm1.b,
            delta_c=b0_cm1_val.c - be_cm1.c,
            unit="cm^-1",
        )
        delta_mhz: VibrationalCorrectionTriple | None = VibrationalCorrectionTriple(
            delta_a=b0_mhz_val.a - be_mhz.a,
            delta_b=b0_mhz_val.b - be_mhz.b,
            delta_c=b0_mhz_val.c - be_mhz.c,
            unit="MHz",
        )
        notes.append(
            "Parsed genuine ORCA VPT2 B_e and B_0 constants; Delta B_vib = B_0 - B_e."
        )
    elif eq_cm1_xyz is not None or eq_mhz_xyz is not None:
        has_vpt2 = False
        b0_status = "PENDING"
        if eq_cm1_xyz is not None:
            be_abc_cm1, _, _ = _order_abc_with_shifts(eq_cm1_xyz)
        else:
            assert eq_mhz_xyz is not None
            be_abc_cm1, _, _ = _order_abc_with_shifts(
                (
                    eq_mhz_xyz[0] / CM1_TO_MHZ,
                    eq_mhz_xyz[1] / CM1_TO_MHZ,
                    eq_mhz_xyz[2] / CM1_TO_MHZ,
                )
            )
        be_cm1 = RotationalTriple(
            a=be_abc_cm1[0], b=be_abc_cm1[1], c=be_abc_cm1[2], unit="cm^-1"
        )
        if eq_mhz_xyz is not None:
            be_abc_mhz, _, _ = _order_abc_with_shifts(eq_mhz_xyz)
            be_mhz = RotationalTriple(
                a=be_abc_mhz[0], b=be_abc_mhz[1], c=be_abc_mhz[2], unit="MHz"
            )
        else:
            be_mhz = RotationalTriple(
                a=be_cm1.a * CM1_TO_MHZ,
                b=be_cm1.b * CM1_TO_MHZ,
                c=be_cm1.c * CM1_TO_MHZ,
                unit="MHz",
            )
        b0_cm1 = None
        b0_mhz = None
        delta_cm1 = None
        delta_mhz = None
        notes.append(
            "Equilibrium B_e only (no VPT2 block in ORCA output); "
            "b0_status=PENDING and delta_b_vib_mhz=None (B_e is never equated to B_0)."
        )
    else:
        raise ValueError(
            f"No ORCA rotational constant block found in {path.name}; "
            "refusing to fabricate constants."
        )

    zpve = _parse_zpve(lines)
    quartic = _parse_quartic_block(lines)
    dipole = _parse_last_dipole(lines)

    return OrcaVpt2RotationalRecord(
        source_path=str(path),
        source_filename=path.name,
        source_sha256=source_sha256,
        source_size_bytes=len(raw_bytes),
        orca_version=orca_version,
        terminated_normally=terminated_normally,
        has_vpt2_block=has_vpt2,
        b0_status=b0_status,
        be_cm1=be_cm1,
        be_mhz=be_mhz,
        delta_b_vib_cm1=delta_cm1,
        delta_b_vib_mhz=delta_mhz,
        b0_cm1=b0_cm1,
        b0_mhz=b0_mhz,
        zpve=zpve,
        quartic_cdc=quartic,
        dipole=dipole,
        scientific_notes=tuple(notes),
    )


def _render_pickett_var(
    *,
    title: str,
    rot_mhz: RotationalTriple,
    basis_label: str,
    quartic_s_mhz: dict[str, float] | None,
) -> str:
    """Render a Pickett SPCAT ``.var`` parameter seed file (S-reduction, Ir)."""
    entries: list[tuple[int, float, float, str]] = [
        (10000, rot_mhz.a, 1.0e-3, f"A ({basis_label})"),
        (20000, rot_mhz.b, 1.0e-3, f"B ({basis_label})"),
        (30000, rot_mhz.c, 1.0e-3, f"C ({basis_label})"),
    ]
    if quartic_s_mhz is not None:
        # Pickett S-reduction Ir sign convention: -D_J, -D_JK, -D_K, d1, d2
        for key, code, sign in (
            ("DJ", 200, -1.0),
            ("DJK", 1100, -1.0),
            ("DK", 2000, -1.0),
            ("D1", 40100, 1.0),
            ("D2", 50000, 1.0),
        ):
            if key in quartic_s_mhz:
                entries.append(
                    (code, sign * quartic_s_mhz[key], 1.0e-6, f"{key} (S-red)")
                )

    safe_title = re.sub(r"[^ -~]", "_", title)[:50]
    header_lines = [
        f"{safe_title} [{basis_label} | {COLLABORATOR_INSTITUTION}]",
        f"{len(entries):4d}  50   51    0    0.0000E+00"
        "    1.0000E+05    1.0000E+00 1.0000",
        "s   1  1  0  50  0  1  1  1  1  -1   0",
    ]
    param_lines = [
        f"{code:12d} {value:23.15E} {unc:12.4E} /{label}"
        for code, value, unc, label in entries
    ]
    return "\n".join(header_lines + param_lines) + "\n"


def _render_pickett_int(
    *,
    title: str,
    dipole_abc_debye: tuple[float, float, float] | None,
    temperature_k: float = 2.0,
    max_j: int = 30,
    freq_limit_ghz: float = 40.0,
) -> str:
    """Render a Pickett SPCAT ``.int`` intensity/dipole seed file."""
    safe_title = re.sub(r"[^ -~]", "_", title)[:50]
    lines = [
        f"{safe_title} [CoChem-TORQ -> CoChem-SPYFY | {COLLABORATOR_INSTITUTION}]",
        f"0  91  1000.0  0  {max_j}  -10.0  -10.0  {freq_limit_ghz:.3f}  "
        f"{temperature_k:.3f}",
    ]
    if dipole_abc_debye is not None:
        for axis_code, value, label in (
            ("001", dipole_abc_debye[0], "mu_a [Debye]"),
            ("002", dipole_abc_debye[1], "mu_b [Debye]"),
            ("003", dipole_abc_debye[2], "mu_c [Debye]"),
        ):
            if abs(value) > 1.0e-9:
                lines.append(f" {axis_code}  {value:12.6f}  /{label}")
    else:
        lines.append(" / dipole PENDING: supply principal-axis dipole in Debye")
    return "\n".join(lines) + "\n"


def export_spyfy_geom_handoff(
    record: OrcaVpt2RotationalRecord,
    output_dir: str | Path,
    *,
    molecule_id: str,
    file_stem: str | None = None,
    dipole_override_debye: tuple[float, float, float] | None = None,
    dipole_source_sha256: str | None = None,
    temperature_k: float = 2.0,
    max_j: int = 30,
    freq_limit_ghz: float = 40.0,
) -> tuple[SpyfyGeomHandoffPacket, Path]:
    """Export a versioned CoChem-SPYFY & CoChem-GEOM JSON + Pickett seed packet.

    Always leaves ``re_se_status = "PENDING"`` until isotope-specific
    ``Delta B_vib`` and experimental ``B_0`` constants are supplied.
    """
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = file_stem or re.sub(r"[^A-Za-z0-9_.-]+", "_", molecule_id).strip("_")
    if not stem:
        raise ValueError("A non-empty molecule_id or file_stem is required.")

    if record.b0_status == "AVAILABLE" and record.b0_mhz is not None:
        pickett_rot = record.b0_mhz
        basis_label: Literal["B0_vpt2", "Be_equilibrium_only_not_B0"] = "B0_vpt2"
    else:
        pickett_rot = record.be_mhz
        basis_label = "Be_equilibrium_only_not_B0"

    quartic_s_mhz = (
        record.quartic_cdc.s_reduced_mhz if record.quartic_cdc is not None else None
    )

    if dipole_override_debye is not None:
        dipole_used: tuple[float, float, float] | None = (
            float(dipole_override_debye[0]),
            float(dipole_override_debye[1]),
            float(dipole_override_debye[2]),
        )
        dip_sha = dipole_source_sha256
    elif record.dipole is not None:
        dipole_used = (
            record.dipole.mu_a_debye,
            record.dipole.mu_b_debye,
            record.dipole.mu_c_debye,
        )
        dip_sha = record.source_sha256
    else:
        dipole_used = None
        dip_sha = None

    var_text = _render_pickett_var(
        title=molecule_id,
        rot_mhz=pickett_rot,
        basis_label=basis_label,
        quartic_s_mhz=quartic_s_mhz,
    )
    int_text = _render_pickett_int(
        title=molecule_id,
        dipole_abc_debye=dipole_used,
        temperature_k=temperature_k,
        max_j=max_j,
        freq_limit_ghz=freq_limit_ghz,
    )

    var_path = out_root / f"{stem}.var"
    int_path = out_root / f"{stem}.int"
    var_bytes = var_text.encode("utf-8")
    int_bytes = int_text.encode("utf-8")
    var_path.write_bytes(var_bytes)
    int_path.write_bytes(int_bytes)

    packet = SpyfyGeomHandoffPacket(
        molecule_id=molecule_id,
        b0_status=record.b0_status,
        pickett_parameter_basis=basis_label,
        source_orca_sha256=record.source_sha256,
        source_orca_filename=record.source_filename,
        rotational_record=record,
        dipole_used_debye=dipole_used,
        dipole_source_sha256=dip_sha,
        pickett_var_filename=var_path.name,
        pickett_var_sha256=_sha256_bytes(var_bytes),
        pickett_int_filename=int_path.name,
        pickett_int_sha256=_sha256_bytes(int_bytes),
    )

    json_path = out_root / f"{stem}_handoff.json"
    json_bytes = (
        json.dumps(packet.model_dump(mode="json"), indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    json_path.write_bytes(json_bytes)
    return packet, json_path


def _dihedral_degrees(
    coords: np.ndarray[Any, Any],
    indices: tuple[int, int, int, int],
) -> float:
    """Compute signed dihedral angle in degrees in (-180, 180]."""
    i, j, k, m = indices
    p0, p1, p2, p3 = coords[i], coords[j], coords[k], coords[m]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1_unit = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1_unit) * b1_unit
    w = b2 - np.dot(b2, b1_unit) * b1_unit
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_unit, v), w))
    return float(math.degrees(math.atan2(y, x)))


def _build_h2o2_geometry(
    dihedral_deg: float,
    *,
    r_oo: float = 1.455,
    r_oh: float = 0.965,
    angle_ooh_deg: float = 100.0,
) -> list[tuple[float, float, float]]:
    """Construct H-O-O-H Cartesian coordinates in Angstrom at exact dihedral_deg."""
    theta = math.radians(angle_ooh_deg)
    phi = math.radians(dihedral_deg)
    o1 = (0.0, 0.0, 0.0)
    o2 = (r_oo, 0.0, 0.0)
    h1 = (r_oh * math.cos(theta), r_oh * math.sin(theta), 0.0)
    h2 = (
        r_oo - r_oh * math.cos(theta),
        r_oh * math.sin(theta) * math.cos(phi),
        r_oh * math.sin(theta) * math.sin(phi),
    )
    return [h1, o1, o2, h2]


def _parse_xyz_text(xyz_text: str) -> tuple[tuple[str, ...], np.ndarray]:
    """Parse Cartesian XYZ coordinates (full XYZ or raw symbol/x/y/z lines)."""
    if not isinstance(xyz_text, str) or not xyz_text.strip():
        raise ValueError("xyz_text must be a nonempty Cartesian XYZ string.")
    lines = [line.strip() for line in xyz_text.strip().splitlines() if line.strip()]
    start_idx = 0
    declared_count: int | None = None
    if re.fullmatch(r"[1-9][0-9]*", lines[0]):
        declared_count = int(lines[0])
        raw_lines = xyz_text.splitlines()
        # Locate the header line in original lines so an empty comment line is preserved
        header_idx = next(
            idx for idx, raw in enumerate(raw_lines) if raw.strip() == lines[0]
        )
        atom_lines = [raw.strip() for raw in raw_lines[header_idx + 2 :] if raw.strip()]
        if len(atom_lines) != declared_count:
            raise ValueError(
                f"XYZ declared {declared_count} atoms but contained "
                f"{len(atom_lines)} coordinate rows."
            )
    else:
        atom_lines = lines[start_idx:]

    symbols: list[str] = []
    coords: list[list[float]] = []
    sym_re = re.compile(r"^[A-Z][a-z]?$")
    for row_num, row in enumerate(atom_lines, start=1):
        parts = row.split()
        if len(parts) != 4 or sym_re.fullmatch(parts[0]) is None:
            raise ValueError(
                f"Invalid XYZ coordinate row {row_num}: expected 'Symbol x y z'."
            )
        try:
            xyz = [float(val) for val in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"Non-numeric coordinate in XYZ row {row_num}.") from exc
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError(f"Non-finite coordinate in XYZ row {row_num}.")
        symbols.append(parts[0])
        coords.append(xyz)

    if len(symbols) < 4:
        raise ValueError(
            "A 1D torsional scan requires at least 4 atoms to define a dihedral."
        )
    return tuple(symbols), np.asarray(coords, dtype=np.float64)


def _normalize_atoms_input(
    atoms: Sequence[tuple[str, Sequence[float]]],
) -> tuple[tuple[str, ...], np.ndarray]:
    """Validate an explicit sequence of (symbol, (x, y, z)) Cartesian pairs."""
    if not atoms or len(atoms) < 4:
        raise ValueError(
            "Custom atoms input requires at least 4 atoms to define a dihedral."
        )
    sym_re = re.compile(r"^[A-Z][a-z]?$")
    symbols: list[str] = []
    coords: list[list[float]] = []
    for idx, entry in enumerate(atoms):
        if len(entry) != 2:
            raise ValueError(f"Atom entry {idx} must be a (symbol, (x, y, z)) pair.")
        sym, pos = entry
        if not isinstance(sym, str) or sym_re.fullmatch(sym.strip()) is None:
            raise ValueError(f"Invalid element symbol {sym!r} at atom {idx}.")
        pos_list = [float(v) for v in pos]
        if len(pos_list) != 3 or not all(math.isfinite(v) for v in pos_list):
            raise ValueError(f"Atom {idx} requires 3 finite Cartesian coordinates.")
        symbols.append(sym.strip())
        coords.append(pos_list)
    return tuple(symbols), np.asarray(coords, dtype=np.float64)


def _find_rotating_branch(
    coords: np.ndarray,
    j: int,
    k: int,
    m: int,
    bond_cutoff_angstrom: float = 1.95,
) -> set[int]:
    """Identify atoms connected to k without crossing the (j, k) torsion bond."""
    n_atoms = len(coords)
    adjacency: dict[int, set[int]] = {idx: set() for idx in range(n_atoms)}
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            if (a == j and b == k) or (a == k and b == j):
                continue
            dist = float(np.linalg.norm(coords[a] - coords[b]))
            if dist <= bond_cutoff_angstrom:
                adjacency[a].add(b)
                adjacency[b].add(a)

    visited: set[int] = {k}
    stack = [k]
    while stack:
        current = stack.pop()
        for nbr in adjacency[current]:
            if nbr not in visited:
                visited.add(nbr)
                stack.append(nbr)

    # If the bond is inside a ring (j reachable from k), rotate only atom m as seed.
    if j in visited:
        return {m}
    visited.add(m)
    visited.discard(k)
    visited.discard(j)
    return visited


def _set_initial_dihedral(
    base_coords: np.ndarray,
    indices: tuple[int, int, int, int],
    target_deg: float,
) -> np.ndarray:
    """Rigidly pre-rotate the k-side torsion branch toward target_deg via Rodrigues."""
    i, j, k, m = indices
    current_deg = _dihedral_degrees(base_coords, indices)
    delta_deg = target_deg - current_deg
    # Wrap delta to (-180, 180]
    while delta_deg > 180.0:
        delta_deg -= 360.0
    while delta_deg <= -180.0:
        delta_deg += 360.0

    axis = base_coords[k] - base_coords[j]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8 or abs(delta_deg) < 1e-9:
        return np.array(base_coords, dtype=float, copy=True)
    u = axis / axis_norm
    theta = math.radians(delta_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    rotated: np.ndarray = np.array(base_coords, dtype=float, copy=True)
    origin = base_coords[k]
    moving = _find_rotating_branch(base_coords, j, k, m)
    for atom_idx in moving:
        vec = base_coords[atom_idx] - origin
        # Rodrigues' rotation formula: v_rot = v cos(t) + (u x v) sin(t) + u(u.v)(1-cos)
        v_rot = (
            vec * cos_t
            + np.cross(u, vec) * sin_t
            + u * float(np.dot(u, vec)) * (1.0 - cos_t)
        )
        rotated[atom_idx] = origin + v_rot

    # Verify sign convention; invert rotation angle if needed to match _dihedral_degrees
    trial_deg = _dihedral_degrees(rotated, indices)
    err_pos = abs(((trial_deg - target_deg + 180.0) % 360.0) - 180.0)
    if err_pos > 1e-3:
        theta = -theta
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        alt: np.ndarray = np.array(base_coords, dtype=float, copy=True)
        for atom_idx in moving:
            vec = base_coords[atom_idx] - origin
            v_rot = (
                vec * cos_t
                + np.cross(u, vec) * sin_t
                + u * float(np.dot(u, vec)) * (1.0 - cos_t)
            )
            alt[atom_idx] = origin + v_rot
        alt_deg = _dihedral_degrees(alt, indices)
        err_neg = abs(((alt_deg - target_deg + 180.0) % 360.0) - 180.0)
        if err_neg < err_pos:
            return alt
    return rotated


def _set_h2o2_dihedral(
    coords: np.ndarray[Any, Any],
    target_dihedral_deg: float,
    indices: tuple[int, int, int, int] = (0, 1, 2, 3),
) -> list[tuple[float, float, float]]:
    """Rotate atom indices[3] around the indices[1]->indices[2] bond to target_deg."""
    arr = np.asarray(coords, dtype=np.float64).copy()
    current_deg = _dihedral_degrees(arr, indices)
    delta_rad = math.radians(target_dihedral_deg - current_deg)
    origin = arr[indices[2]]
    axis = arr[indices[2]] - arr[indices[1]]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        raise ValueError("Degenerate central bond axis for dihedral rotation.")
    k = axis / axis_norm
    v = arr[indices[3]] - origin
    cos_t = math.cos(delta_rad)
    sin_t = math.sin(delta_rad)
    v_rot = v * cos_t + np.cross(k, v) * sin_t + k * float(np.dot(k, v)) * (1.0 - cos_t)
    arr[indices[3]] = origin + v_rot
    return [(float(row[0]), float(row[1]), float(row[2])) for row in arr]


def _points_from_raw(
    raw_points: Sequence[dict[str, Any]],
) -> tuple[
    tuple[TorsionalScanPoint, ...],
    float,
    dict[str, Any],
]:
    min_energy = min(pt["energy_hartree"] for pt in raw_points)
    min_point = min(raw_points, key=lambda pt: pt["energy_hartree"])
    points: list[TorsionalScanPoint] = []
    for pt in raw_points:
        rel_eh = pt["energy_hartree"] - min_energy
        rel_cm1 = rel_eh * HARTREE_TO_CM1
        rel_kcal = rel_eh * HARTREE_TO_KCAL_MOL
        digest_payload = {
            "index": pt["index"],
            "target_dihedral_deg": pt["target_dihedral_deg"],
            "achieved_dihedral_deg": pt["achieved_dihedral_deg"],
            "energy_hartree": pt["energy_hartree"],
            "geometry_angstrom": pt["geometry_angstrom"],
        }
        points.append(
            TorsionalScanPoint(
                index=pt["index"],
                target_dihedral_deg=pt["target_dihedral_deg"],
                achieved_dihedral_deg=pt["achieved_dihedral_deg"],
                energy_hartree=pt["energy_hartree"],
                relative_energy_cm1=rel_cm1,
                relative_energy_kcal_mol=rel_kcal,
                scf_converged=pt["scf_converged"],
                geometry_angstrom=pt["geometry_angstrom"],
                point_sha256=_sha256_bytes(_canonical_json_bytes(digest_payload)),
            )
        )
    return tuple(points), min_energy, min_point


def _format_geometric_dihedral_constraint(
    dihedral_idx: tuple[int, int, int, int],
    target_deg: float,
    *,
    atom_count: int | None = None,
) -> str:
    """Format a 1-based geomeTRIC ``$set dihedral`` constraint from 0-based indices."""
    if len(dihedral_idx) != 4 or any(
        isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in dihedral_idx
    ):
        raise ValueError(
            "dihedral_idx must contain 4 non-negative 0-based integer atom indices."
        )
    if len(set(dihedral_idx)) != 4:
        raise ValueError(
            f"dihedral_idx must contain 4 distinct atom indices; got {dihedral_idx!r}."
        )
    if atom_count is not None and any(i >= atom_count for i in dihedral_idx):
        raise ValueError(
            f"dihedral_idx {dihedral_idx!r} exceeds atom_count={atom_count}."
        )
    if isinstance(target_deg, bool) or not math.isfinite(float(target_deg)):
        raise ValueError(f"target_deg must be finite; got {target_deg!r}.")
    i1, j1, k1, m1 = (idx + 1 for idx in dihedral_idx)
    return f"$set\ndihedral {i1} {j1} {k1} {m1} {float(target_deg):.6f}\n"


def _periodic_dihedral_error_deg(
    achieved_deg: float,
    target_deg: float,
    *,
    allow_mirror: bool = True,
) -> float:
    """Compute minimal periodic dihedral angular error in degrees in [0, 180]."""
    if not (math.isfinite(achieved_deg) and math.isfinite(target_deg)):
        raise ValueError("Dihedral angles must be finite.")
    delta = abs(achieved_deg - target_deg) % 360.0
    error = min(delta, 360.0 - delta)
    if allow_mirror:
        mirror_delta = abs(achieved_deg + target_deg) % 360.0
        error = min(error, min(mirror_delta, 360.0 - mirror_delta))
    return float(error)


def _check_dihedral_constraint_deviation(
    achieved_deg: float,
    target_deg: float,
    *,
    max_error_deg: float = 1.0,
    pass_label: str = "fwd",
    allow_mirror: bool = True,
) -> float:
    """Fail closed if the achieved dihedral deviates beyond max_error_deg."""
    if (
        isinstance(max_error_deg, bool)
        or not math.isfinite(max_error_deg)
        or max_error_deg <= 0.0
    ):
        raise ValueError("max_error_deg must be finite and positive.")
    error_deg = _periodic_dihedral_error_deg(
        achieved_deg,
        target_deg,
        allow_mirror=allow_mirror,
    )
    if error_deg > max_error_deg:
        raise RuntimeError(
            f"Constrained dihedral deviated by {error_deg:.4f} deg > "
            f"{max_error_deg:.4f} deg (target={target_deg:.4f} deg, "
            f"achieved={achieved_deg:.4f} deg, {pass_label} pass)."
        )
    return error_deg


def run_relaxed_1d_torsional_scan(
    *,
    molecule_id: str = "H2O2",
    dihedral_angles_deg: Sequence[float] = (
        0.0,
        15.0,
        30.0,
        45.0,
        60.0,
        75.0,
        90.0,
        105.0,
        120.0,
        135.0,
        150.0,
        165.0,
        180.0,
    ),
    dihedral_atom_indices_0based: tuple[int, int, int, int] = (0, 1, 2, 3),
    method: str = "rhf",
    basis: str = "6-31g*",
    charge: int = 0,
    multiplicity: int = 1,
    xyz_text: str | None = None,
    atoms: Sequence[tuple[str, Sequence[float]]] | None = None,
    dihedral_indices: tuple[int, int, int, int] | None = None,
    dft_grid_level: int = 4,
    nlc_grid_level: int = 2,
    bidirectional: bool = False,
    hysteresis_threshold_kcal_mol: float = 0.1,
    dihedral_tolerance_deg: float = 1.0,
    signed_dihedral: bool = False,
    maxsteps: int = 60,
    output_json: str | Path | None = None,
) -> RelaxedTorsionalScanReceipt:
    """Run a genuine PySCF + geomeTRIC relaxed 1D torsional PES scan.

    Accepts any user-supplied molecular geometry via ``xyz_text`` or ``atoms``
    paired with explicit 0-based ``dihedral_indices=(i, j, k, m)``, or uses
    built-in H2O2 coordinates when ``molecule_id`` is ``"H2O2"`` (or prefixed
    ``"H2O2_"``). Every grid point executes a real constrained geometry
    optimization in PySCF + geomeTRIC with the specified dihedral frozen at
    the target angle. DFT methods enforce explicit grids (level >= 4), full
    moving-grid gradient response, explicit empirical dispersion
    (``d3bj`` / ``d4``) or VV10 NLC (``nlc="vv10"``, ``nlcgrids.level >= 2``)
    with Guard G7 forbidding ``nlc + disp``. Set ``signed_dihedral=True`` for
    chiral targets where mirror-image dihedrals ``±phi`` are non-equivalent.
    Zero mocks, zero interpolated/fabricated points.
    """
    if not dihedral_angles_deg:
        raise ValueError("At least one dihedral angle is required for a 1D scan.")
    if xyz_text is not None and atoms is not None:
        raise ValueError("Supply either xyz_text or atoms, not both.")
    if not isinstance(basis, str) or not basis.strip():
        raise ValueError("basis must be a nonempty basis set name.")
    if (
        isinstance(hysteresis_threshold_kcal_mol, bool)
        or not math.isfinite(hysteresis_threshold_kcal_mol)
        or hysteresis_threshold_kcal_mol <= 0.0
    ):
        raise ValueError("hysteresis_threshold_kcal_mol must be finite and positive.")
    if (
        isinstance(dihedral_tolerance_deg, bool)
        or not math.isfinite(dihedral_tolerance_deg)
        or dihedral_tolerance_deg <= 0.0
    ):
        raise ValueError("dihedral_tolerance_deg must be finite and positive.")
    if not isinstance(signed_dihedral, bool):
        raise ValueError("signed_dihedral must be a boolean.")
    if isinstance(maxsteps, bool) or not isinstance(maxsteps, int) or maxsteps < 1:
        raise ValueError("maxsteps must be a positive integer.")

    has_custom_geom = xyz_text is not None or atoms is not None
    base_coords: np.ndarray[Any, Any] | None = None
    if has_custom_geom:
        if dihedral_indices is None:
            raise ValueError(
                "Custom geometry requires explicit dihedral_indices "
                "(4 distinct 0-based atom indices)."
            )
        if xyz_text is not None:
            symbols, base_coords = _parse_xyz_text(xyz_text)
        else:
            assert atoms is not None
            symbols, base_coords = _normalize_atoms_input(atoms)
        dihedral_idx = dihedral_indices
    else:
        if not (molecule_id == "H2O2" or molecule_id.startswith("H2O2_")):
            raise ValueError(
                f"Unknown molecule_id {molecule_id!r} without custom geometry: "
                "provide xyz_text or atoms together with dihedral_indices. "
                "Built-in coordinates exist only when molecule_id == 'H2O2'."
            )
        symbols = ("H", "O", "O", "H")
        dihedral_idx = (
            dihedral_indices
            if dihedral_indices is not None
            else dihedral_atom_indices_0based
        )

    # Validate dihedral_idx and target angles up front before importing PySCF.
    for angle in dihedral_angles_deg:
        _format_geometric_dihedral_constraint(
            dihedral_idx, float(angle), atom_count=len(symbols)
        )

    spec = _parse_pyscf_method(
        method,
        dft_grid_level=dft_grid_level,
        nlc_grid_level=nlc_grid_level,
    )

    import geometric
    import pyscf
    from pyscf import gto
    from pyscf.geomopt import geometric_solver

    angles = [float(angle) for angle in dihedral_angles_deg]

    def _run_pass(
        pass_angles: Sequence[float],
        *,
        pass_label: str,
        tmp_root: Path,
        sequential_seed: bool,
        initial_coords: np.ndarray[Any, Any] | None = None,
    ) -> list[dict[str, Any]]:
        pass_points: list[dict[str, Any]] = []
        prev_coords = initial_coords
        for idx, target_deg in enumerate(pass_angles):
            if base_coords is not None:
                seed_base = (
                    prev_coords
                    if (sequential_seed and prev_coords is not None)
                    else base_coords
                )
                seed_arr = _set_initial_dihedral(seed_base, dihedral_idx, target_deg)
                coords = [
                    (float(row[0]), float(row[1]), float(row[2])) for row in seed_arr
                ]
            elif sequential_seed and prev_coords is not None:
                coords = _set_h2o2_dihedral(prev_coords, target_deg, dihedral_idx)
            else:
                coords = _build_h2o2_geometry(target_deg)
            atom_spec = [(sym, xyz) for sym, xyz in zip(symbols, coords, strict=True)]
            mol = gto.M(
                atom=atom_spec,
                basis=basis,
                charge=charge,
                spin=multiplicity - 1,
                unit="Angstrom",
                verbose=0,
            )
            mf = _build_pyscf_scf(
                mol,
                spec.canonical_method,
                dft_grid_level=dft_grid_level,
                nlc_grid_level=nlc_grid_level,
                conv_tol=1e-10,
            )
            opt_target: Any = mf
            if spec.is_dft:
                grad = mf.nuc_grad_method()
                grad.grid_response = True
                opt_target = grad

            # geomeTRIC uses 1-based atom indices for $set dihedral constraints
            constraint_file = tmp_root / f"constraints_{pass_label}_{idx:02d}.txt"
            constraint_file.write_text(
                _format_geometric_dihedral_constraint(
                    dihedral_idx,
                    target_deg,
                    atom_count=len(symbols),
                ),
                encoding="utf-8",
            )
            log_path = tmp_root / f"geom_{pass_label}_{idx:02d}.log"
            conv, mol_opt = geometric_solver.kernel(
                opt_target,
                assert_convergence=False,
                constraints=str(constraint_file),
                log=str(log_path),
                maxsteps=maxsteps,
                qccnv=True,
            )
            if not bool(conv):
                raise RuntimeError(
                    "geomeTRIC constrained optimization failed to converge at "
                    f"dihedral {target_deg} deg ({pass_label} pass, "
                    f"maxsteps={maxsteps})."
                )

            # Recompute authenticated SCF energy at the converged relaxed geometry
            mf_final = _build_pyscf_scf(
                mol_opt,
                spec.canonical_method,
                dft_grid_level=dft_grid_level,
                nlc_grid_level=nlc_grid_level,
                conv_tol=1e-10,
            )
            energy_eh = float(mf_final.kernel())
            if not bool(mf_final.converged) or not math.isfinite(energy_eh):
                raise RuntimeError(
                    f"SCF failed to converge at dihedral {target_deg} deg "
                    f"({pass_label} pass)."
                )
            if spec.is_dft and int(mf_final.grids.level) != spec.dft_grid_level:
                raise RuntimeError(
                    f"Observed PySCF DFT grid level {mf_final.grids.level} != "
                    f"required {spec.dft_grid_level}."
                )
            if spec.nlc is not None and (
                str(mf_final.nlc).lower() != spec.nlc
                or int(mf_final.nlcgrids.level) != spec.nlc_grid_level
            ):
                raise RuntimeError(
                    f"Observed PySCF NLC settings ({mf_final.nlc!r}, "
                    f"level={mf_final.nlcgrids.level}) mismatch required "
                    f"({spec.nlc!r}, level={spec.nlc_grid_level})."
                )
            if spec.dispersion is not None:
                disp_energy = mf_final.scf_summary.get("dispersion")
                if (
                    _observed_dispersion_model(mf_final) != spec.dispersion
                    or disp_energy is None
                    or not math.isfinite(float(disp_energy))
                ):
                    raise RuntimeError(
                        f"Expected empirical dispersion {spec.dispersion!r} was not "
                        f"applied during SCF for {spec.canonical_method!r}."
                    )

            opt_coords_ang = np.asarray(
                mol_opt.atom_coords(unit="Angstrom"), dtype=np.float64
            )
            prev_coords = opt_coords_ang
            signed_achieved_deg = _dihedral_degrees(opt_coords_ang, dihedral_idx)
            _check_dihedral_constraint_deviation(
                signed_achieved_deg,
                target_deg,
                max_error_deg=dihedral_tolerance_deg,
                pass_label=pass_label,
                allow_mirror=not signed_dihedral,
            )
            achieved_deg = (
                signed_achieved_deg if signed_dihedral else abs(signed_achieved_deg)
            )
            geom_tuple = tuple(
                (float(row[0]), float(row[1]), float(row[2])) for row in opt_coords_ang
            )
            pass_points.append(
                {
                    "index": idx,
                    "target_dihedral_deg": target_deg,
                    "achieved_dihedral_deg": achieved_deg,
                    "energy_hartree": energy_eh,
                    "scf_converged": True,
                    "geometry_angstrom": geom_tuple,
                }
            )
        return pass_points

    with tempfile.TemporaryDirectory(prefix="torq_torsion_scan_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        raw_points = _run_pass(
            angles,
            pass_label="fwd",
            tmp_root=tmp_root,
            sequential_seed=bidirectional,
        )
        raw_reverse_points: list[dict[str, Any]] | None = None
        if bidirectional:
            seed_last = np.asarray(
                raw_points[-1]["geometry_angstrom"], dtype=np.float64
            )
            raw_reverse_points = _run_pass(
                list(reversed(angles)),
                pass_label="rev",
                tmp_root=tmp_root,
                sequential_seed=True,
                initial_coords=seed_last,
            )

    points, min_energy, min_point = _points_from_raw(raw_points)
    reverse_points: tuple[TorsionalScanPoint, ...] | None = None
    max_hysteresis_eh: float | None = None
    max_hysteresis_cm1: float | None = None
    max_hysteresis_kcal: float | None = None
    hysteresis_detected: bool | None = None

    if raw_reverse_points is not None:
        reverse_points, _, _ = _points_from_raw(raw_reverse_points)
        fwd_by_target = {round(pt.target_dihedral_deg, 6): pt for pt in points}
        diffs_eh = [
            abs(
                rev.energy_hartree
                - fwd_by_target[round(rev.target_dihedral_deg, 6)].energy_hartree
            )
            for rev in reverse_points
            if round(rev.target_dihedral_deg, 6) in fwd_by_target
        ]
        max_hysteresis_eh = max(diffs_eh) if diffs_eh else 0.0
        max_hysteresis_cm1 = max_hysteresis_eh * HARTREE_TO_CM1
        max_hysteresis_kcal = max_hysteresis_eh * HARTREE_TO_KCAL_MOL
        hysteresis_detected = max_hysteresis_kcal > hysteresis_threshold_kcal_mol

    if bidirectional:
        scan_direction: Literal["forward", "reverse", "bidirectional"] = "bidirectional"
    elif len(angles) >= 2 and all(a > b for a, b in zip(angles, angles[1:])):
        scan_direction = "reverse"
    else:
        scan_direction = "forward"

    cis_pt = next((p for p in points if math.isclose(p.target_dihedral_deg, 0.0)), None)
    trans_pt = next(
        (p for p in points if math.isclose(abs(p.target_dihedral_deg), 180.0)), None
    )
    max_cm1 = max(p.relative_energy_cm1 for p in points)
    max_kcal = max(p.relative_energy_kcal_mol for p in points)

    geo_version = str(getattr(geometric, "__version__", "unknown"))
    pyscf_version = str(getattr(pyscf, "__version__", "unknown"))
    caveat_text = (
        "Grid extrema are constrained 1D scan points, not separately refined "
        "unconstrained stationary points (minima or transition states) verified "
        "by Hessian eigenvalues."
    )

    receipt_core = {
        "schema_version": SCAN_SCHEMA,
        "molecule_id": molecule_id,
        "collaborator_institution": COLLABORATOR_INSTITUTION,
        "symbols": list(symbols),
        "charge": charge,
        "multiplicity": multiplicity,
        "method": spec.canonical_method,
        "basis": basis,
        "engine": "pyscf",
        "engine_version": pyscf_version,
        "optimizer": "geomeTRIC",
        "optimizer_version": geo_version,
        "dihedral_atom_indices_0based": list(dihedral_idx),
        "signed_dihedral": signed_dihedral,
        "dft_grid_level": spec.dft_grid_level,
        "nlc_grid_level": spec.nlc_grid_level,
        "dispersion_applied": spec.dispersion,
        "nlc_applied": spec.nlc,
        "scan_direction": scan_direction,
        "grid_extrema_not_refined_stationary_points": True,
        "stationary_point_caveat": caveat_text,
        "points": [p.model_dump(mode="json") for p in points],
        "reverse_points": (
            [p.model_dump(mode="json") for p in reverse_points]
            if reverse_points is not None
            else None
        ),
        "max_hysteresis_hartree": max_hysteresis_eh,
        "max_hysteresis_cm1": max_hysteresis_cm1,
        "max_hysteresis_kcal_mol": max_hysteresis_kcal,
        "hysteresis_detected": hysteresis_detected,
        "min_energy_hartree": min_energy,
        "equilibrium_dihedral_deg": min_point["achieved_dihedral_deg"],
        "cis_barrier_cm1": cis_pt.relative_energy_cm1 if cis_pt is not None else None,
        "cis_barrier_kcal_mol": (
            cis_pt.relative_energy_kcal_mol if cis_pt is not None else None
        ),
        "trans_barrier_cm1": (
            trans_pt.relative_energy_cm1 if trans_pt is not None else None
        ),
        "trans_barrier_kcal_mol": (
            trans_pt.relative_energy_kcal_mol if trans_pt is not None else None
        ),
        "max_barrier_cm1": max_cm1,
        "max_barrier_kcal_mol": max_kcal,
        "constants_profile": CONSTANTS_PROFILE,
    }
    scan_sha256 = _sha256_bytes(_canonical_json_bytes(receipt_core))

    receipt = RelaxedTorsionalScanReceipt(
        molecule_id=molecule_id,
        symbols=symbols,
        charge=charge,
        multiplicity=multiplicity,
        method=spec.canonical_method,
        basis=basis,
        engine_version=pyscf_version,
        optimizer_version=geo_version,
        dihedral_atom_indices_0based=dihedral_idx,
        signed_dihedral=signed_dihedral,
        dft_grid_level=spec.dft_grid_level,
        nlc_grid_level=spec.nlc_grid_level,
        dispersion_applied=spec.dispersion,
        nlc_applied=spec.nlc,
        scan_direction=scan_direction,
        grid_extrema_not_refined_stationary_points=True,
        stationary_point_caveat=caveat_text,
        points=points,
        reverse_points=reverse_points,
        max_hysteresis_hartree=max_hysteresis_eh,
        max_hysteresis_cm1=max_hysteresis_cm1,
        max_hysteresis_kcal_mol=max_hysteresis_kcal,
        hysteresis_detected=hysteresis_detected,
        min_energy_hartree=min_energy,
        equilibrium_dihedral_deg=min_point["achieved_dihedral_deg"],
        cis_barrier_cm1=cis_pt.relative_energy_cm1 if cis_pt is not None else None,
        cis_barrier_kcal_mol=(
            cis_pt.relative_energy_kcal_mol if cis_pt is not None else None
        ),
        trans_barrier_cm1=(
            trans_pt.relative_energy_cm1 if trans_pt is not None else None
        ),
        trans_barrier_kcal_mol=(
            trans_pt.relative_energy_kcal_mol if trans_pt is not None else None
        ),
        max_barrier_cm1=max_cm1,
        max_barrier_kcal_mol=max_kcal,
        scan_sha256=scan_sha256,
    )

    if output_json is not None:
        out_path = Path(output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(
            (
                json.dumps(receipt.model_dump(mode="json"), indent=2, allow_nan=False)
                + "\n"
            ).encode("utf-8")
        )
        # Ensure os module is used cleanly if atomic sync is ever needed
        os.utime(out_path, None)

    return receipt


__all__ = [
    "COLLABORATOR_INSTITUTION",
    "HANDOFF_SCHEMA",
    "SCAN_SCHEMA",
    "DipoleComponents",
    "OrcaVpt2RotationalRecord",
    "PyscfMethodSpec",
    "QuarticDistortionConstants",
    "RelaxedTorsionalScanReceipt",
    "RotationalTriple",
    "SpyfyGeomHandoffPacket",
    "TorsionalScanPoint",
    "VibrationalCorrectionTriple",
    "ZpveSummary",
    "_build_pyscf_scf",
    "_check_dihedral_constraint_deviation",
    "_format_geometric_dihedral_constraint",
    "_parse_pyscf_method",
    "_periodic_dihedral_error_deg",
    "export_spyfy_geom_handoff",
    "parse_orca_vpt2_rotational_constants",
    "run_relaxed_1d_torsional_scan",
]

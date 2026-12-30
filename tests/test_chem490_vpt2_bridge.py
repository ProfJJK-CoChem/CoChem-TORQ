"""Zero-mock tests for CHEM 490 Wk 7/9 VdW torsional scan + ORCA 6.1.1 VPT2 bridge."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from cochem_torq import module_provider, registry
from cochem_torq.chem490_vpt2_bridge import (
    COLLABORATOR_INSTITUTION,
    HANDOFF_SCHEMA,
    SCAN_SCHEMA,
    OrcaVpt2RotationalRecord,
    RelaxedTorsionalScanReceipt,
    SpyfyGeomHandoffPacket,
    _build_h2o2_geometry,
    _build_pyscf_scf,
    _check_dihedral_constraint_deviation,
    _dihedral_degrees,
    _format_geometric_dihedral_constraint,
    _observed_dispersion_model,
    _parse_pyscf_method,
    _periodic_dihedral_error_deg,
    _set_h2o2_dihedral,
    export_spyfy_geom_handoff,
    parse_orca_vpt2_rotational_constants,
    run_relaxed_1d_torsional_scan,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "chem490_vdw_torsion_vpt2"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "chem490_vpt2"


def _resolve_fixture(filename: str) -> Path:
    candidate = FIXTURES_DIR / filename
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Authentic ORCA fixture missing at {candidate}")


def test_module_provider_reexports_bridge_without_breaking_operations() -> None:
    assert (
        module_provider.parse_orca_vpt2_rotational_constants
        is parse_orca_vpt2_rotational_constants
    )
    assert module_provider.export_spyfy_geom_handoff is export_spyfy_geom_handoff
    assert (
        module_provider.run_relaxed_1d_torsional_scan is run_relaxed_1d_torsional_scan
    )


def test_parse_orca_equilibrium_only_never_equates_be_with_b0(
    tmp_path: Path,
) -> None:
    orca_out = _resolve_fixture("h2o_ccsd_pvtz.out")
    record = parse_orca_vpt2_rotational_constants(orca_out)

    assert record.orca_version == "6.1.1"
    assert record.terminated_normally is True
    assert record.has_vpt2_block is False
    assert record.b0_status == "PENDING"
    assert record.b0_cm1 is None
    assert record.b0_mhz is None
    assert record.delta_b_vib_cm1 is None
    assert record.delta_b_vib_mhz is None
    assert record.source_sha256 == hashlib.sha256(orca_out.read_bytes()).hexdigest()

    # Exact H2O CCSD/cc-pVTZ equilibrium rotational constants in MHz
    assert math.isclose(record.be_mhz.a, 810993.954021, rel_tol=1e-9)
    assert math.isclose(record.be_mhz.b, 441326.841003, rel_tol=1e-9)
    assert math.isclose(record.be_mhz.c, 285800.093093, rel_tol=1e-9)
    assert record.be_mhz.a >= record.be_mhz.b >= record.be_mhz.c > 0.0

    # Last dipole block must be correlated MDCI(SD), not HF reference
    assert record.dipole is not None
    assert record.dipole.method_label == "MDCI(SD)"
    assert math.isclose(record.dipole.mu_b_debye, -1.908676, abs_tol=1e-6)
    assert record.zpve.harmonic_hartree is not None
    assert math.isclose(record.zpve.harmonic_hartree, 0.02171666, abs_tol=1e-8)

    # Export CoChem-SPYFY/GEOM handoff packet and verify strict status locks
    packet, json_path = export_spyfy_geom_handoff(
        record, tmp_path, molecule_id="H2O_CCSD_cc-pVTZ"
    )
    assert json_path.is_file()
    assert packet.schema_version == HANDOFF_SCHEMA
    assert packet.collaborator_institution == COLLABORATOR_INSTITUTION
    assert packet.b0_status == "PENDING"
    assert packet.re_se_status == "PENDING"
    assert packet.pickett_parameter_basis == "Be_equilibrium_only_not_B0"
    var_path = tmp_path / packet.pickett_var_filename
    int_path = tmp_path / packet.pickett_int_filename
    assert hashlib.sha256(var_path.read_bytes()).hexdigest() == (
        packet.pickett_var_sha256
    )
    assert hashlib.sha256(int_path.read_bytes()).hexdigest() == (
        packet.pickett_int_sha256
    )
    assert "002     -1.908676" in int_path.read_text(encoding="utf-8")


def test_parse_orca_vpt2_ar_so2_and_export_handoff(tmp_path: Path) -> None:
    vpt2_out = _resolve_fixture("S3b_b3lyp_vpt2.out")
    record = parse_orca_vpt2_rotational_constants(vpt2_out)

    assert record.orca_version == "6.1.1"
    assert record.terminated_normally is True
    assert record.has_vpt2_block is True
    assert record.b0_status == "AVAILABLE"
    assert record.b0_cm1 is not None
    assert record.b0_mhz is not None
    assert record.delta_b_vib_cm1 is not None
    assert record.delta_b_vib_mhz is not None

    # Exact identity: B_e + Delta B_vib == B_0 in both cm^-1 and MHz
    assert math.isclose(
        record.be_cm1.a + record.delta_b_vib_cm1.delta_a, record.b0_cm1.a, abs_tol=1e-12
    )
    assert math.isclose(
        record.be_cm1.b + record.delta_b_vib_cm1.delta_b, record.b0_cm1.b, abs_tol=1e-12
    )
    assert math.isclose(
        record.be_cm1.c + record.delta_b_vib_cm1.delta_c, record.b0_cm1.c, abs_tol=1e-12
    )
    assert math.isclose(
        record.be_mhz.a + record.delta_b_vib_mhz.delta_a, record.b0_mhz.a, abs_tol=1e-9
    )

    # Quartic CDCs & anharmonic ZPVE must be populated from real ORCA VPT2 output
    assert record.quartic_cdc is not None
    assert record.quartic_cdc.s_reduced_cm1 is not None
    assert set(record.quartic_cdc.s_reduced_cm1) == {"DJ", "DK", "DJK", "D1", "D2"}
    assert record.quartic_cdc.a_reduced_cm1 is not None
    assert {"DelJ", "DelK", "DelJK", "delJ", "delK"} <= set(
        record.quartic_cdc.a_reduced_cm1
    )
    assert record.zpve.harmonic_cm1 is not None
    assert record.zpve.anharmonic_correction_cm1 is not None
    assert record.zpve.total_anharmonic_cm1 is not None

    packet, _ = export_spyfy_geom_handoff(record, tmp_path, molecule_id="Ar-SO2_VPT2")
    assert packet.b0_status == "AVAILABLE"
    assert packet.re_se_status == "PENDING"
    assert packet.pickett_parameter_basis == "B0_vpt2"
    var_text = (tmp_path / packet.pickett_var_filename).read_text(encoding="utf-8")
    for code in ("10000", "20000", "30000", "200", "1100", "2000", "40100", "50000"):
        assert code in var_text


def test_parse_orca_vpt2_water_exact_values() -> None:
    water_vpt2 = _resolve_fixture("vpt2_water_b3lyp.out")
    record = parse_orca_vpt2_rotational_constants(water_vpt2)

    assert record.has_vpt2_block is True
    assert record.b0_status == "AVAILABLE"
    assert record.b0_cm1 is not None
    assert record.delta_b_vib_cm1 is not None
    assert math.isclose(record.be_cm1.a, 27.45356, abs_tol=1e-5)
    assert math.isclose(record.b0_cm1.a, 27.89286, abs_tol=1e-5)
    assert math.isclose(record.delta_b_vib_cm1.delta_a, 0.43930, abs_tol=1e-5)
    assert math.isclose(record.zpve.harmonic_cm1 or 0.0, 4673.190153, abs_tol=1e-4)
    assert math.isclose(record.zpve.total_anharmonic_cm1 or 0.0, 4602.410, abs_tol=1e-2)


def test_rejects_empty_or_non_rotational_orca_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.out"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="nonempty"):
        parse_orca_vpt2_rotational_constants(empty_file)

    no_rot = tmp_path / "no_rot.out"
    no_rot.write_text("Program Version 6.1.1\nNo rotational data\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No ORCA rotational constant block"):
        parse_orca_vpt2_rotational_constants(no_rot)


@pytest.mark.real_engine
def test_real_pyscf_relaxed_1d_torsional_scan_h2o2(tmp_path: Path) -> None:
    out_json = tmp_path / "h2o2_3pt_scan.json"
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2O2",
        dihedral_angles_deg=(0.0, 115.0, 180.0),
        method="rhf",
        basis="6-31g*",
        output_json=out_json,
    )

    assert receipt.schema_version == SCAN_SCHEMA
    assert receipt.collaborator_institution == COLLABORATOR_INSTITUTION
    assert receipt.dft_grid_level is None
    assert receipt.nlc_grid_level is None
    assert receipt.dispersion_applied is None
    assert receipt.nlc_applied is None
    assert receipt.scan_direction == "forward"
    assert receipt.grid_extrema_not_refined_stationary_points is True
    assert receipt.reverse_points is None
    assert len(receipt.points) == 3
    assert all(pt.scf_converged for pt in receipt.points)
    # Physical H2O2 internal rotation ordering: E(cis=0) > E(trans=180) > E(skew=115)
    assert receipt.cis_barrier_cm1 is not None and receipt.cis_barrier_cm1 > 2000.0
    assert receipt.trans_barrier_cm1 is not None and receipt.trans_barrier_cm1 > 100.0
    assert receipt.cis_barrier_cm1 > receipt.trans_barrier_cm1
    assert receipt.cis_barrier_kcal_mol is not None
    assert receipt.cis_barrier_kcal_mol > 5.0
    assert out_json.is_file()
    reloaded = RelaxedTorsionalScanReceipt.model_validate(
        json.loads(out_json.read_text(encoding="utf-8"))
    )
    assert reloaded.scan_sha256 == receipt.scan_sha256


def test_torsional_scan_rejects_unknown_molecule_id_without_geometry() -> None:
    with pytest.raises(ValueError, match="custom geometry"):
        run_relaxed_1d_torsional_scan(
            molecule_id="C2H6",
            dihedral_angles_deg=(0.0, 60.0),
            method="rhf",
            basis="sto-3g",
        )
    with pytest.raises(ValueError, match="dihedral_indices"):
        run_relaxed_1d_torsional_scan(
            molecule_id="H2S2",
            dihedral_angles_deg=(0.0, 90.0),
            xyz_text=(
                "4\nH2S2\n"
                "H  0.000  1.340  0.000\n"
                "S  0.000  0.000  0.000\n"
                "S  2.060  0.000  0.000\n"
                "H  2.060  0.000  1.340\n"
            ),
            method="rhf",
            basis="sto-3g",
        )


@pytest.mark.real_engine
def test_real_pyscf_relaxed_1d_torsional_scan_custom_geometry_h2s2(
    tmp_path: Path,
) -> None:
    h2s2_xyz = (
        "4\nHydrogen disulfide custom geometry\n"
        "H  0.000000  1.340000  0.000000\n"
        "S  0.000000  0.000000  0.000000\n"
        "S  2.060000  0.000000  0.000000\n"
        "H  2.060000  0.000000  1.340000\n"
    )
    out_json = tmp_path / "h2s2_custom_scan.json"
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2S2",
        xyz_text=h2s2_xyz,
        dihedral_indices=(0, 1, 2, 3),
        dihedral_angles_deg=(0.0, 90.0, 180.0),
        method="rhf",
        basis="sto-3g",
        output_json=out_json,
    )
    assert receipt.molecule_id == "H2S2"
    assert receipt.symbols == ("H", "S", "S", "H")
    assert receipt.dihedral_atom_indices_0based == (0, 1, 2, 3)
    assert len(receipt.points) == 3
    assert all(pt.scf_converged for pt in receipt.points)
    for pt in receipt.points:
        assert abs(pt.achieved_dihedral_deg - pt.target_dihedral_deg) < 0.5
    # Authentic H2S2 physics: skew (~90 deg) minimum is lower than planar cis/trans
    assert receipt.points[1].energy_hartree < receipt.points[0].energy_hartree
    assert receipt.points[1].energy_hartree < receipt.points[2].energy_hartree
    assert receipt.cis_barrier_cm1 is not None and receipt.cis_barrier_cm1 > 500.0
    assert out_json.is_file()


def test_parse_pyscf_method_accepts_dft_dispersion_and_vv10_with_explicit_grids() -> (
    None
):
    rhf = _parse_pyscf_method("rhf")
    assert rhf.is_dft is False
    assert rhf.dft_grid_level is None
    assert rhf.dispersion is None
    assert rhf.nlc is None

    for label, xc, disp in (
        ("r2scan-d4", "r2scan", "d4"),
        ("r2SCAN-D4", "r2scan", "d4"),
        ("b3lyp-d3bj", "b3lyp", "d3bj"),
        ("b3lyp-d4", "b3lyp", "d4"),
        ("pbe-d4", "pbe", "d4"),
        ("pbe0-d3bj", "pbe0", "d3bj"),
    ):
        spec = _parse_pyscf_method(label)
        assert spec.is_dft is True
        assert spec.xc == xc
        assert spec.dispersion == disp
        assert spec.nlc is None
        assert spec.dft_grid_level == 4
        assert spec.nlc_grid_level is None

    for label, xc in (("wb97x-v", "wb97x-v"), ("wb97m-v", "wb97m-v")):
        spec = _parse_pyscf_method(label)
        assert spec.is_dft is True
        assert spec.xc == xc
        assert spec.dispersion is None
        assert spec.nlc == "vv10"
        assert spec.dft_grid_level == 4
        assert spec.nlc_grid_level == 2


@pytest.mark.parametrize(
    "bad_method",
    [
        "wb97x-v-d4",
        "wb97x-v-d3bj",
        "wb97m-v-d4",
        "wb97m-v-d3bj",
        "b97m-v-d4",
    ],
)
def test_parse_pyscf_method_guard_g7_forbids_nlc_plus_disp(bad_method: str) -> None:
    with pytest.raises(ValueError, match="Guard G7"):
        _parse_pyscf_method(bad_method)
    with pytest.raises(ValueError, match="Guard G7"):
        run_relaxed_1d_torsional_scan(
            dihedral_angles_deg=(0.0,),
            method=bad_method,
            basis="def2-svp",
        )


@pytest.mark.parametrize(
    "bad_method",
    [
        "",
        "b3lyp-d3",
        "b3lyp-d2",
        "r2scan-d3zero",
        "pbe-d3(bj)",
        "b3lyp-vdw",
        "rhf-d4",
        "hf-d3bj",
        "revdsd-pbep86-d4",
        "unknown-d4",
    ],
)
def test_parse_pyscf_method_fails_closed_on_unsupported_tokens(bad_method: str) -> None:
    with pytest.raises(ValueError):
        _parse_pyscf_method(bad_method)


def test_parse_pyscf_method_rejects_pyscf_default_grid_level_3() -> None:
    with pytest.raises(ValueError, match=">= 4"):
        _parse_pyscf_method("r2scan-d4", dft_grid_level=3)
    with pytest.raises(ValueError, match=">= 2"):
        _parse_pyscf_method("wb97x-v", nlc_grid_level=1)


def test_set_h2o2_dihedral_preserves_bond_lengths_and_hits_target_angle() -> None:
    import numpy as np

    start = np.asarray(_build_h2o2_geometry(115.0), dtype=np.float64)
    rotated = np.asarray(_set_h2o2_dihedral(start, 45.0), dtype=np.float64)
    assert math.isclose(_dihedral_degrees(rotated, (0, 1, 2, 3)), 45.0, abs_tol=1e-9)
    assert math.isclose(
        float(np.linalg.norm(rotated[1] - rotated[2])),
        float(np.linalg.norm(start[1] - start[2])),
        abs_tol=1e-12,
    )
    assert math.isclose(
        float(np.linalg.norm(rotated[3] - rotated[2])),
        float(np.linalg.norm(start[3] - start[2])),
        abs_tol=1e-12,
    )


def test_c19_registry_and_module_provider_provenance_metadata() -> None:
    def _load_profile(profile_id: str) -> dict[str, object]:
        try:
            return registry.get_profile(profile_id)
        except ModuleNotFoundError:
            # Minimal host venv without rfc8785 still verifies raw profile dict.
            return registry._PROFILES[profile_id]

    revdsd = _load_profile("revdsd-pbep86-d4-experimental")
    assert revdsd["method_family"] == "F05"
    assert revdsd["runnable"] is False
    assert revdsd["availability"] == "documented"
    assert revdsd["dispersion"] == "d4"
    revdsd_num = revdsd["numerical"]
    revdsd_deriv = revdsd["derivatives"]
    assert isinstance(revdsd_num, dict) and revdsd_num["dft_grid_level"] == 5
    assert isinstance(revdsd_deriv, dict)
    assert revdsd_deriv["gradient"] == "unavailable_for_gks_double_hybrid"
    assert revdsd_deriv["hessian"] == "unavailable"
    assert "GKS/double-hybrid" in str(revdsd_deriv["analytic_coverage"])

    for dft_id in ("pbe-d4-def2-svp-validation", "b3lyp-d4-def2-svp-validation"):
        prof = _load_profile(dft_id)
        num = prof["numerical"]
        deriv = prof["derivatives"]
        assert isinstance(num, dict) and isinstance(deriv, dict)
        assert num["dft_grid_level"] == 4
        assert num["hessian_step_bohr"] == 0.002
        assert deriv["gradient"] == "analytic"
        assert deriv["gradient_grid_response"] is True
        assert deriv["hessian"] == "centered_difference_of_analytic_gradient"
        assert deriv["hessian_two_step_bohr"] == [0.002, 0.001]

    mp2_prof = _load_profile("mp2-cc-pvdz-validation")
    mp2_num = mp2_prof["numerical"]
    mp2_deriv = mp2_prof["derivatives"]
    assert isinstance(mp2_num, dict) and isinstance(mp2_deriv, dict)
    assert "dft_grid_level" not in mp2_num
    assert mp2_num["hessian_step_bohr"] == 0.005
    assert mp2_deriv["hessian_two_step_bohr"] == [0.005, 0.0025]

    apis = module_provider.scientific_metadata()["scientific_apis"]
    assert (
        apis["research_scan"]["scan_relaxation_mode"]
        == "rigid_fragment_com_not_relaxed_barrier"
    )
    assert (
        apis["wiberg_lowdin"]["population_convention"]
        == "lowdin_orthogonalized_ao_not_nao_not_nbo"
    )
    assert (
        apis["wiberg_nao"]["population_convention"]
        == "pyscf_natural_ao_wiberg_pair_descriptors_not_lowdin_not_npa_not_nbo"
    )


@pytest.mark.real_engine
def test_real_pyscf_build_scf_grids_dispersion_and_vv10() -> None:
    import importlib.util

    from pyscf import gto

    mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="def2-svp", verbose=0)
    mf_r2 = _build_pyscf_scf(mol, "r2scan-d4")
    assert mf_r2.grids.level == 4
    assert _observed_dispersion_model(mf_r2) == "d4"
    e_r2 = float(mf_r2.kernel())
    assert mf_r2.converged and math.isfinite(e_r2)
    e_disp_r2 = mf_r2.scf_summary.get("dispersion")
    assert e_disp_r2 is not None and float(e_disp_r2) < 0.0

    if importlib.util.find_spec("dftd3") is not None or (
        importlib.util.find_spec("pyscf.dispersion") is not None
    ):
        mf_b3_d3 = _build_pyscf_scf(mol, "b3lyp-d3bj")
        assert mf_b3_d3.grids.level == 4
        assert _observed_dispersion_model(mf_b3_d3) == "d3bj"
        e_b3 = float(mf_b3_d3.kernel())
        assert mf_b3_d3.converged and math.isfinite(e_b3)
        e_disp_b3 = mf_b3_d3.scf_summary.get("dispersion")
        assert e_disp_b3 is not None and float(e_disp_b3) < 0.0

    mf_wb = _build_pyscf_scf(mol, "wb97x-v")
    assert mf_wb.grids.level == 4
    assert mf_wb.nlc == "vv10"
    assert mf_wb.nlcgrids.level == 2
    assert _observed_dispersion_model(mf_wb) is None

    with pytest.raises(ValueError, match="Guard G7"):
        _build_pyscf_scf(mol, "wb97m-v-d4")


@pytest.mark.real_engine
def test_real_pyscf_r2scan_d4_relaxed_1d_torsional_scan_h2o2(tmp_path: Path) -> None:
    out_json = tmp_path / "h2o2_r2scan_d4_3pt_scan.json"
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2O2",
        dihedral_angles_deg=(0.0, 115.0, 180.0),
        method="r2scan-d4",
        basis="def2-svp",
        output_json=out_json,
    )

    assert receipt.method == "r2scan-d4"
    assert receipt.basis == "def2-svp"
    assert receipt.dft_grid_level == 4
    assert receipt.nlc_grid_level is None
    assert receipt.dispersion_applied == "d4"
    assert receipt.nlc_applied is None
    assert receipt.scan_direction == "forward"
    assert receipt.grid_extrema_not_refined_stationary_points is True
    assert len(receipt.points) == 3
    assert all(pt.scf_converged for pt in receipt.points)
    assert receipt.cis_barrier_cm1 is not None and receipt.cis_barrier_cm1 > 1500.0
    assert receipt.trans_barrier_cm1 is not None and receipt.trans_barrier_cm1 > 100.0
    assert receipt.cis_barrier_cm1 > receipt.trans_barrier_cm1
    reloaded = RelaxedTorsionalScanReceipt.model_validate(
        json.loads(out_json.read_text(encoding="utf-8"))
    )
    assert reloaded.scan_sha256 == receipt.scan_sha256


def test_format_geometric_dihedral_constraint_uses_custom_indices() -> None:
    assert (
        _format_geometric_dihedral_constraint((2, 4, 5, 7), 60.0)
        == "$set\ndihedral 3 5 6 8 60.000000\n"
    )
    assert (
        _format_geometric_dihedral_constraint((3, 2, 1, 0), 115.0, atom_count=4)
        == "$set\ndihedral 4 3 2 1 115.000000\n"
    )
    with pytest.raises(ValueError, match="distinct"):
        _format_geometric_dihedral_constraint((0, 1, 1, 3), 90.0)
    with pytest.raises(ValueError, match="exceeds atom_count"):
        _format_geometric_dihedral_constraint((0, 1, 2, 4), 90.0, atom_count=4)
    with pytest.raises(ValueError, match="exceeds atom_count"):
        run_relaxed_1d_torsional_scan(
            dihedral_angles_deg=(0.0,),
            dihedral_atom_indices_0based=(0, 1, 2, 4),
        )
    with pytest.raises(ValueError, match="maxsteps"):
        run_relaxed_1d_torsional_scan(dihedral_angles_deg=(0.0,), maxsteps=0)
    with pytest.raises(ValueError, match="dihedral_tolerance_deg"):
        run_relaxed_1d_torsional_scan(
            dihedral_angles_deg=(0.0,), dihedral_tolerance_deg=0.0
        )
    with pytest.raises(ValueError, match="signed_dihedral"):
        run_relaxed_1d_torsional_scan(
            dihedral_angles_deg=(0.0,),
            signed_dihedral="yes",  # type: ignore[arg-type]
        )


def test_periodic_dihedral_error_and_deviation_guard() -> None:
    assert math.isclose(_periodic_dihedral_error_deg(179.9, -180.0), 0.1, abs_tol=1e-9)
    assert math.isclose(_periodic_dihedral_error_deg(-179.8, 180.0), 0.2, abs_tol=1e-9)
    assert math.isclose(_periodic_dihedral_error_deg(-0.05, 0.0), 0.05, abs_tol=1e-9)
    assert math.isclose(_periodic_dihedral_error_deg(359.7, 0.0), 0.3, abs_tol=1e-9)
    assert math.isclose(
        _periodic_dihedral_error_deg(-115.0, 115.0, allow_mirror=True),
        0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(
        _periodic_dihedral_error_deg(-115.0, 115.0, allow_mirror=False),
        130.0,
        abs_tol=1e-9,
    )
    assert _check_dihedral_constraint_deviation(115.4, 115.0, max_error_deg=1.0) <= 1.0
    with pytest.raises(RuntimeError, match="Constrained dihedral deviated"):
        _check_dihedral_constraint_deviation(
            116.5, 115.0, max_error_deg=1.0, pass_label="fwd"
        )
    with pytest.raises(RuntimeError, match="rev pass"):
        _check_dihedral_constraint_deviation(
            178.5, 180.0, max_error_deg=1.0, pass_label="rev"
        )
    with pytest.raises(RuntimeError, match="Constrained dihedral deviated"):
        _check_dihedral_constraint_deviation(
            -115.0, 115.0, max_error_deg=1.0, allow_mirror=False
        )


@pytest.mark.real_engine
def test_real_pyscf_signed_dihedral_preserves_enantiomeric_sign() -> None:
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2O2_signed",
        dihedral_angles_deg=(-115.0, 115.0),
        method="rhf",
        basis="6-31g*",
        signed_dihedral=True,
    )
    assert receipt.signed_dihedral is True
    assert len(receipt.points) == 2
    assert receipt.points[0].achieved_dihedral_deg < -114.0
    assert receipt.points[1].achieved_dihedral_deg > 114.0
    for pt in receipt.points:
        assert (
            _periodic_dihedral_error_deg(
                pt.achieved_dihedral_deg,
                pt.target_dihedral_deg,
                allow_mirror=False,
            )
            <= 1.0
        )


@pytest.mark.real_engine
def test_real_pyscf_bidirectional_hysteresis_scan_h2o2() -> None:
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2O2",
        dihedral_angles_deg=(0.0, 115.0, 180.0),
        method="rhf",
        basis="6-31g*",
        bidirectional=True,
    )
    assert receipt.scan_direction == "bidirectional"
    assert receipt.grid_extrema_not_refined_stationary_points is True
    assert receipt.reverse_points is not None
    assert len(receipt.reverse_points) == 3
    assert receipt.max_hysteresis_hartree is not None
    assert receipt.max_hysteresis_kcal_mol is not None
    assert receipt.max_hysteresis_kcal_mol < 0.1
    assert receipt.hysteresis_detected is False


@pytest.mark.real_engine
def test_real_pyscf_custom_dihedral_indices_and_nonconvergence_guard() -> None:
    receipt = run_relaxed_1d_torsional_scan(
        molecule_id="H2O2",
        dihedral_angles_deg=(0.0, 115.0, 180.0),
        dihedral_atom_indices_0based=(3, 2, 1, 0),
        method="rhf",
        basis="6-31g*",
        bidirectional=True,
    )
    assert receipt.dihedral_atom_indices_0based == (3, 2, 1, 0)
    assert receipt.reverse_points is not None
    assert len(receipt.points) == len(receipt.reverse_points) == 3
    assert receipt.hysteresis_detected is False
    for pt in (*receipt.points, *receipt.reverse_points):
        assert (
            _periodic_dihedral_error_deg(
                pt.achieved_dihedral_deg, pt.target_dihedral_deg
            )
            <= 1.0
        )

    with pytest.raises(RuntimeError, match="failed to converge"):
        run_relaxed_1d_torsional_scan(
            molecule_id="H2O2",
            dihedral_angles_deg=(60.0,),
            method="rhf",
            basis="6-31g*",
            maxsteps=1,
        )


def test_committed_benchmark_receipts_are_valid_and_provenance_checked() -> None:
    scan_path = BENCH_DIR / "h2o2_rhf_631gs_relaxed_torsion_scan.json"
    scan_receipt = RelaxedTorsionalScanReceipt.model_validate(
        json.loads(scan_path.read_text(encoding="utf-8"))
    )
    assert len(scan_receipt.points) == 13
    assert scan_receipt.collaborator_institution == COLLABORATOR_INSTITUTION
    assert scan_receipt.cis_barrier_cm1 is not None
    assert scan_receipt.trans_barrier_cm1 is not None
    assert scan_receipt.cis_barrier_cm1 > scan_receipt.trans_barrier_cm1 > 0.0

    for name, expected_b0_status in (
        ("h2o_ccsd_pvtz_handoff.json", "PENDING"),
        ("ar_so2_b3lyp_vpt2_handoff.json", "AVAILABLE"),
        ("h2o_b3lyp_vpt2_handoff.json", "AVAILABLE"),
    ):
        pkt_path = BENCH_DIR / name
        packet = SpyfyGeomHandoffPacket.model_validate(
            json.loads(pkt_path.read_text(encoding="utf-8"))
        )
        assert packet.collaborator_institution == COLLABORATOR_INSTITUTION
        assert packet.b0_status == expected_b0_status
        assert packet.re_se_status == "PENDING"
        OrcaVpt2RotationalRecord.model_validate(
            packet.rotational_record.model_dump(mode="json")
        )
        var_path = BENCH_DIR / packet.pickett_var_filename
        int_path = BENCH_DIR / packet.pickett_int_filename
        assert hashlib.sha256(var_path.read_bytes()).hexdigest() == (
            packet.pickett_var_sha256
        )
        assert hashlib.sha256(int_path.read_bytes()).hexdigest() == (
            packet.pickett_int_sha256
        )

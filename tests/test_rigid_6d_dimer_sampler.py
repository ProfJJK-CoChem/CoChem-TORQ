"""Zero-mock physics & geometry pytest suite for rigid_6d_dimer_sampler.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cochem_torq.adaptive_pes_frame import compute_com
from cochem_torq.rigid_6d_dimer_sampler import (
    COCHEM_GCP_COMPUTE_FROZEN,
    GRID_SCHEMA_ID,
    MATRIX_VERSION_ID,
    ORCA_VERSION,
    InternalTorsionSpec,
    Jacobi6DCoord,
    Rigid6DDimerSampler,
    canonicalize_jacobi_6d,
    cartesian_to_jacobi_6d,
    evaluate_vdw_clash,
    jacobi_6d_to_cartesian,
    make_h2_monomer,
    make_hcooh_h2s_sampler,
    make_hcooh_so2_sampler,
    make_ocs_monomer,
    make_s01_h2_ocs_sampler,
    make_s02_hcooh_ocs_sampler,
    make_so2_monomer,
    make_trans_hcooh_monomer,
    prepare_monomer_spec,
)


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    diffs = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(diffs, axis=-1)


def _sorted_distance_spectrum(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
    dimer = np.vstack([coords_a, coords_b])
    dmat = _pairwise_distances(dimer)
    iu = np.triu_indices(dimer.shape[0], k=1)
    return np.sort(dmat[iu])


def _chiral_chbrclf_monomer():
    """Exact non-planar C1 chiral tetrahedral CHBrClF test geometry."""
    coords = np.array(
        [
            [0.0000, 0.0000, 0.0000],  # C
            [0.0000, 0.0000, 1.0900],  # H
            [1.2700, 0.0000, -0.4500],  # F
            [-0.8300, 1.4400, -0.5900],  # Cl
            [-0.9100, -1.5800, -0.6400],  # Br
        ],
        dtype=np.float64,
    )
    return prepare_monomer_spec("CHBrClF", ("C", "H", "F", "Cl", "Br"), coords)


def test_active_dof_detection_for_4d_5d_and_6d_targets() -> None:
    # S01 H2...OCS: linear x linear -> 4D
    s01 = make_s01_h2_ocs_sampler()
    assert s01.monomer_a.rotor_class == "linear"
    assert s01.monomer_a.point_group == "D_inf_h"
    assert s01.monomer_b.rotor_class == "linear"
    assert s01.monomer_b.point_group == "C_inf_v"
    assert s01.active_dofs == ("R", "theta1", "theta2", "chi")
    assert s01.active_dim == 4

    # S02 HCOOH...OCS: asym x linear -> 5D rigid
    s02_rigid = make_s02_hcooh_ocs_sampler(include_oh_torsion=False)
    assert s02_rigid.monomer_a.rotor_class == "asymmetric_top"
    assert s02_rigid.monomer_a.point_group == "Cs"
    assert s02_rigid.monomer_b.rotor_class == "linear"
    assert s02_rigid.monomer_b.point_group == "C_inf_v"
    assert s02_rigid.active_dofs == ("R", "theta1", "phi1", "theta2", "chi")
    assert s02_rigid.active_dim == 5

    # S02 HCOOH...OCS with internal O-H torsion -> 6D semi-rigid
    s02_flex = make_s02_hcooh_ocs_sampler(include_oh_torsion=True)
    assert s02_flex.active_dofs == ("R", "theta1", "phi1", "theta2", "chi", "tau_int")
    assert s02_flex.active_dim == 6

    # HCOOH...SO2 and HCOOH...H2S: asym x asym -> full 6D
    so2_sampler = make_hcooh_so2_sampler()
    assert so2_sampler.monomer_b.point_group == "C2v"
    assert so2_sampler.active_dofs == ("R", "theta1", "phi1", "theta2", "phi2", "chi")
    assert so2_sampler.active_dim == 6

    h2s_sampler = make_hcooh_h2s_sampler()
    assert h2s_sampler.monomer_b.point_group == "C2v"
    assert h2s_sampler.active_dofs == ("R", "theta1", "phi1", "theta2", "phi2", "chi")
    assert h2s_sampler.active_dim == 6

    # Chiral C1 monomer
    chiral = _chiral_chbrclf_monomer()
    assert chiral.point_group == "C1"
    assert chiral.is_achiral is False


@pytest.mark.parametrize(
    ("sampler_factory", "q_test"),
    [
        (
            make_s01_h2_ocs_sampler,
            Jacobi6DCoord(r_angstrom=3.75, theta1_deg=41.5, phi1_deg=123.0, theta2_deg=118.2, phi2_deg=244.0, chi_deg=67.3),
        ),
        (
            lambda: make_s02_hcooh_ocs_sampler(include_oh_torsion=False),
            Jacobi6DCoord(r_angstrom=4.15, theta1_deg=62.5, phi1_deg=141.0, theta2_deg=105.0, phi2_deg=99.0, chi_deg=212.4),
        ),
        (
            lambda: make_s02_hcooh_ocs_sampler(include_oh_torsion=True),
            Jacobi6DCoord(
                r_angstrom=4.35,
                theta1_deg=54.0,
                phi1_deg=203.5,
                theta2_deg=127.0,
                phi2_deg=0.0,
                chi_deg=88.5,
                tau_int_deg=65.0,
            ),
        ),
        (
            make_hcooh_so2_sampler,
            Jacobi6DCoord(r_angstrom=3.95, theta1_deg=73.2, phi1_deg=25.4, theta2_deg=134.8, phi2_deg=291.7, chi_deg=151.9),
        ),
        (
            make_hcooh_h2s_sampler,
            Jacobi6DCoord(r_angstrom=4.05, theta1_deg=112.0, phi1_deg=312.5, theta2_deg=48.3, phi2_deg=177.2, chi_deg=44.6),
        ),
    ],
)
def test_exact_monomer_bond_length_invariance_and_com_r_recovery(
    sampler_factory,
    q_test: Jacobi6DCoord,
) -> None:
    sampler = sampler_factory()
    xa, xb = jacobi_6d_to_cartesian(
        q_test,
        sampler.monomer_a,
        sampler.monomer_b,
        internal_torsion=sampler.internal_torsion,
    )

    # 1. Exact COM distance R recovery (< 1e-12 A)
    com_a = compute_com(xa, sampler.monomer_a.masses_amu)
    com_b = compute_com(xb, sampler.monomer_b.masses_amu)
    r_actual = float(np.linalg.norm(com_b - com_a))
    assert abs(r_actual - q_test.r_angstrom) < 1e-12

    # 2. Exact internal monomer bond-length invariance (< 1e-12 A)
    if sampler.internal_torsion is None:
        ref_da = _pairwise_distances(sampler.monomer_a.coords_angstrom)
        act_da = _pairwise_distances(xa)
        assert float(np.max(np.abs(act_da - ref_da))) < 1e-12
    else:
        # For internal O-H torsion on HCOOH, all covalent bonds remain exact (< 1e-12 A)
        ref_a = sampler.monomer_a.coords_angstrom
        for i, j in ((0, 1), (0, 2), (0, 3), (2, 4)):
            d_ref = float(np.linalg.norm(ref_a[i] - ref_a[j]))
            d_act = float(np.linalg.norm(xa[i] - xa[j]))
            assert abs(d_act - d_ref) < 1e-12

    ref_db = _pairwise_distances(sampler.monomer_b.coords_angstrom)
    act_db = _pairwise_distances(xb)
    assert float(np.max(np.abs(act_db - ref_db))) < 1e-12

    # 3. Round-trip inverse transform recovers R (< 1e-12 A) and active angles (< 1e-9 deg)
    # Apply an arbitrary rigid SE(3) rotation + translation to the whole dimer first.
    rot_lab = np.array(
        [
            [0.36, -0.48, 0.80],
            [0.80, 0.60, 0.00],
            [-0.48, 0.64, 0.60],
        ],
        dtype=np.float64,
    )
    shift = np.array([2.75, -5.12, 8.40], dtype=np.float64)
    recovered = cartesian_to_jacobi_6d(
        xa @ rot_lab.T + shift,
        xb @ rot_lab.T + shift,
        sampler.monomer_a,
        sampler.monomer_b,
        internal_torsion=sampler.internal_torsion,
    )
    assert abs(recovered.r_angstrom - q_test.r_angstrom) < 1e-12
    assert abs(recovered.theta1_deg - q_test.theta1_deg) < 1e-9
    assert abs(recovered.theta2_deg - q_test.theta2_deg) < 1e-9
    assert abs(recovered.chi_deg - q_test.chi_deg) < 1e-9
    if not sampler.monomer_a.is_linear:
        assert abs(recovered.phi1_deg - q_test.phi1_deg) < 1e-9
    else:
        assert recovered.phi1_deg == 0.0
    if not sampler.monomer_b.is_linear:
        assert abs(recovered.phi2_deg - q_test.phi2_deg) < 1e-9
    else:
        assert recovered.phi2_deg == 0.0


def test_linear_roll_degeneracy_has_zero_physical_effect() -> None:
    s01 = make_s01_h2_ocs_sampler()
    q_zero = Jacobi6DCoord(r_angstrom=4.0, theta1_deg=55.0, phi1_deg=0.0, theta2_deg=110.0, phi2_deg=0.0, chi_deg=75.0)
    q_rolled = Jacobi6DCoord(r_angstrom=4.0, theta1_deg=55.0, phi1_deg=137.0, theta2_deg=110.0, phi2_deg=289.0, chi_deg=75.0)
    xa0, xb0 = jacobi_6d_to_cartesian(q_zero, s01.monomer_a, s01.monomer_b)
    xa1, xb1 = jacobi_6d_to_cartesian(q_rolled, s01.monomer_a, s01.monomer_b)
    np.testing.assert_allclose(xa0, xa1, atol=1e-14)
    np.testing.assert_allclose(xb0, xb1, atol=1e-14)


def test_point_group_symmetry_canonicalization_preserves_distances_and_prunes_mirrors() -> None:
    # 1. H2...OCS (D_inf_h x C_inf_v): theta1 folds into [0, 90], chi folds into [0, 180]
    h2 = make_h2_monomer()
    ocs = make_ocs_monomer()
    q1 = Jacobi6DCoord(r_angstrom=3.9, theta1_deg=140.0, theta2_deg=65.0, chi_deg=250.0)
    q1_mirror = Jacobi6DCoord(r_angstrom=3.9, theta1_deg=140.0, theta2_deg=65.0, chi_deg=110.0)
    q1_h2flip = Jacobi6DCoord(r_angstrom=3.9, theta1_deg=40.0, theta2_deg=65.0, chi_deg=70.0)

    c1 = canonicalize_jacobi_6d(q1, h2, ocs)
    c1_m = canonicalize_jacobi_6d(q1_mirror, h2, ocs)
    c1_f = canonicalize_jacobi_6d(q1_h2flip, h2, ocs)
    assert c1.theta1_deg <= 90.0 + 1e-9
    assert c1.chi_deg <= 180.0 + 1e-9
    assert math.isclose(c1.theta1_deg, c1_m.theta1_deg, abs_tol=1e-8)
    assert math.isclose(c1.chi_deg, c1_m.chi_deg, abs_tol=1e-8)
    assert math.isclose(c1.theta1_deg, c1_f.theta1_deg, abs_tol=1e-8)
    assert math.isclose(c1.chi_deg, c1_f.chi_deg, abs_tol=1e-8)

    spec_orig = _sorted_distance_spectrum(*jacobi_6d_to_cartesian(q1, h2, ocs))
    spec_canon = _sorted_distance_spectrum(*jacobi_6d_to_cartesian(c1, h2, ocs))
    np.testing.assert_allclose(spec_orig, spec_canon, atol=1e-12)

    # 2. HCOOH...SO2 (Cs x C2v): canonicalization preserves exact interatomic distance spectrum
    hcooh = make_trans_hcooh_monomer()
    so2 = make_so2_monomer()
    q2 = Jacobi6DCoord(r_angstrom=4.2, theta1_deg=72.0, phi1_deg=235.0, theta2_deg=128.0, phi2_deg=311.0, chi_deg=284.0)
    c2 = canonicalize_jacobi_6d(q2, hcooh, so2)
    c2_again = canonicalize_jacobi_6d(c2, hcooh, so2)
    assert c2 == c2_again
    np.testing.assert_allclose(
        _sorted_distance_spectrum(*jacobi_6d_to_cartesian(q2, hcooh, so2)),
        _sorted_distance_spectrum(*jacobi_6d_to_cartesian(c2, hcooh, so2)),
        atol=1e-12,
    )

    # 3. Homodimer exchange (SO2...SO2): swapping monomers collapses to identical canonical coord
    q_hom = Jacobi6DCoord(r_angstrom=4.3, theta1_deg=135.0, phi1_deg=45.0, theta2_deg=40.0, phi2_deg=190.0, chi_deg=110.0)
    c_hom = canonicalize_jacobi_6d(q_hom, so2, so2, allow_monomer_exchange=True)
    np.testing.assert_allclose(
        _sorted_distance_spectrum(*jacobi_6d_to_cartesian(q_hom, so2, so2)),
        _sorted_distance_spectrum(*jacobi_6d_to_cartesian(c_hom, so2, so2)),
        atol=1e-12,
    )
    assert c_hom.theta1_deg <= 90.0 + 1e-8

    # 4. Chiral C1 x C1: improper mirror reflection must NOT be applied
    chiral = _chiral_chbrclf_monomer()
    q_ch = Jacobi6DCoord(r_angstrom=5.0, theta1_deg=60.0, phi1_deg=40.0, theta2_deg=120.0, phi2_deg=80.0, chi_deg=250.0)
    c_ch = canonicalize_jacobi_6d(q_ch, chiral, chiral, allow_monomer_exchange=False)
    assert math.isclose(c_ch.chi_deg, 250.0, abs_tol=1e-8)


def test_vdw_clash_rejection_and_acceptance() -> None:
    s02 = make_s02_hcooh_ocs_sampler()

    q_clash = Jacobi6DCoord(r_angstrom=1.4, theta1_deg=90.0, phi1_deg=0.0, theta2_deg=0.0, chi_deg=0.0)
    xa_c, xb_c = jacobi_6d_to_cartesian(q_clash, s02.monomer_a, s02.monomer_b)
    res_clash = evaluate_vdw_clash(xa_c, s02.monomer_a.symbols, xb_c, s02.monomer_b.symbols, vdw_scale=0.65)
    assert res_clash.clash_free is False
    assert res_clash.min_vdw_ratio < 0.65

    q_ok = Jacobi6DCoord(r_angstrom=4.8, theta1_deg=90.0, phi1_deg=90.0, theta2_deg=90.0, chi_deg=90.0)
    xa_ok, xb_ok = jacobi_6d_to_cartesian(q_ok, s02.monomer_a, s02.monomer_b)
    res_ok = evaluate_vdw_clash(xa_ok, s02.monomer_a.symbols, xb_ok, s02.monomer_b.symbols, vdw_scale=0.65)
    assert res_ok.clash_free is True
    assert res_ok.min_vdw_ratio >= 0.65


@pytest.mark.parametrize("method", ["sobol", "halton", "lhs"])
def test_stratified_deterministic_reproducibility_and_clash_filtering(method: str) -> None:
    sampler = make_s01_h2_ocs_sampler(vdw_scale=0.65)
    pts1, stats1 = sampler.sample_stratified(
        n_samples=20,
        r_bounds=(2.4, 5.6),
        n_r_strata=4,
        method=method,  # type: ignore[arg-type]
        seed=4902027,
    )
    pts2, stats2 = sampler.sample_stratified(
        n_samples=20,
        r_bounds=(2.4, 5.6),
        n_r_strata=4,
        method=method,  # type: ignore[arg-type]
        seed=4902027,
    )
    assert len(pts1) == 20
    assert stats1 == stats2
    assert [p.geometry_sha256() for p in pts1] == [p.geometry_sha256() for p in pts2]
    assert all(p.vdw_check.clash_free for p in pts1)
    assert all(p.q.theta1_deg <= 90.0 + 1e-8 for p in pts1)
    assert all(p.q.chi_deg <= 180.0 + 1e-8 for p in pts1)
    assert stats1["matrix_version_id"] == MATRIX_VERSION_ID
    assert stats1["orca_version"] == ORCA_VERSION
    assert stats1["cochem_gcp_compute_frozen"] == COCHEM_GCP_COMPUTE_FROZEN
    assert len({p.stratum_index for p in pts1}) == 4


def test_f3_abc_2d_slice_export_json_and_multiframe_xyz(tmp_path: Path) -> None:
    sampler = make_s02_hcooh_ocs_sampler(include_oh_torsion=False, vdw_scale=0.65)
    export_receipt = sampler.export_f3_slices(
        tmp_path / "f3_slices",
        slice_grids={
            "F3A": ([3.8, 4.4, 5.0], [30.0, 90.0, 150.0]),
            "F3B": ([45.0, 90.0, 135.0], [0.0, 90.0, 180.0]),
            "F3C": ([4.0, 4.8], [0.0, 90.0, 180.0]),
        },
        q_reference=Jacobi6DCoord(r_angstrom=4.5, theta1_deg=90.0, phi1_deg=90.0, theta2_deg=90.0, chi_deg=90.0),
    )

    assert export_receipt["schema"] == GRID_SCHEMA_ID
    assert export_receipt["matrix_version_id"] == MATRIX_VERSION_ID
    assert export_receipt["orca_version"] == ORCA_VERSION
    assert set(export_receipt["slices"].keys()) == {"F3A", "F3B", "F3C"}
    assert export_receipt["total_exported_points"] > 0

    for sid in ("F3A", "F3B", "F3C"):
        rec = export_receipt["slices"][sid]
        jpath = Path(rec["json_path"])
        xpath = Path(rec["xyz_path"])
        assert jpath.is_file() and xpath.is_file()
        assert b"\r" not in jpath.read_bytes()
        assert b"\r" not in xpath.read_bytes()

        doc = json.loads(jpath.read_text(encoding="utf-8"))
        assert doc["schema"] == GRID_SCHEMA_ID
        assert doc["active_dofs"] == ["R", "theta1", "phi1", "theta2", "chi"]
        assert doc["n_points"] == len(doc["points"])
        assert doc["n_points"] > 0

        # Parse multi-frame XYZ and verify exact atom count & provenance metadata per frame
        xyz_lines = xpath.read_text(encoding="utf-8").splitlines()
        n_atoms = 8  # HCOOH (5) + OCS (3)
        assert len(xyz_lines) == doc["n_points"] * (n_atoms + 2)
        for frame_idx in range(doc["n_points"]):
            offset = frame_idx * (n_atoms + 2)
            assert int(xyz_lines[offset]) == n_atoms
            comment = xyz_lines[offset + 1]
            assert f"slice={sid}" in comment
            assert f"matrix={MATRIX_VERSION_ID}" in comment
            assert f"orca={ORCA_VERSION}" in comment
            assert "target=S02_HCOOH_OCS" in comment


@pytest.mark.parametrize(
    ("label", "ocs_coords", "expect_low_inertia_ratio"),
    [
        (
            "ocs_transverse_1e-3",
            np.array([[0.0, 0.0, -1.1578], [1.0e-3, 0.0, 0.0], [0.0, 0.0, 1.5601]], dtype=np.float64),
            True,
        ),
        (
            "ocs_transverse_1e-4",
            np.array([[0.0, 0.0, -1.1578], [1.0e-4, 0.0, 0.0], [0.0, 0.0, 1.5601]], dtype=np.float64),
            True,
        ),
        (
            "ocs_transverse_1e-5",
            np.array([[0.0, 0.0, -1.1578], [1.0e-5, 0.0, 0.0], [0.0, 0.0, 1.5601]], dtype=np.float64),
            True,
        ),
        (
            "ocs_bent_0.1deg",
            np.array(
                [
                    [0.0, 0.0, -1.1578],
                    [0.0, 0.0, 0.0],
                    [1.5601 * math.sin(math.radians(0.1)), 0.0, 1.5601 * math.cos(math.radians(0.1))],
                ],
                dtype=np.float64,
            ),
            True,
        ),
        (
            "ocs_bent_0.5deg",
            np.array(
                [
                    [0.0, 0.0, -1.1578],
                    [0.0, 0.0, 0.0],
                    [1.5601 * math.sin(math.radians(0.5)), 0.0, 1.5601 * math.cos(math.radians(0.5))],
                ],
                dtype=np.float64,
            ),
            False,
        ),
    ],
)
def test_near_linear_bent_triatomic_preserves_rigid_bond_lengths_without_projection(
    label: str,
    ocs_coords: np.ndarray,
    expect_low_inertia_ratio: bool,
) -> None:
    """Slightly bent OCS (including I_a/I_c < 1e-6) must NEVER project onto z or distort bonds."""
    bent_ocs = prepare_monomer_spec(label, ("O", "C", "S"), ocs_coords)
    inertia_ratio = float(bent_ocs.moments_amu_a2[0]) / max(float(bent_ocs.moments_amu_a2[2]), 1.0)
    if expect_low_inertia_ratio:
        assert inertia_ratio < 1e-6

    # Must stay nonlinear Cs (not projected to linear C_inf_v or falsely promoted to C2v)
    assert bent_ocs.is_linear is False
    assert bent_ocs.point_group == "Cs"

    # Canonical local coordinates must preserve exact pairwise distances (< 1e-12 A)
    ref_d = _pairwise_distances(ocs_coords)
    canon_d = _pairwise_distances(bent_ocs.canon_coords_angstrom)
    assert float(np.max(np.abs(canon_d - ref_d))) < 1e-12

    # Stratified dimer sampling must preserve exact internal bond lengths across every pose
    h2 = make_h2_monomer()
    sampler = Rigid6DDimerSampler(h2, bent_ocs, target_id=f"H2_{label}", vdw_scale=0.65)
    assert sampler.active_dofs == ("R", "theta1", "theta2", "phi2", "chi")
    pts, _ = sampler.sample_stratified(
        n_samples=16,
        r_bounds=(3.2, 5.4),
        n_r_strata=4,
        method="sobol",
        seed=20270490,
    )
    assert len(pts) == 16
    for pt in pts:
        pose_d = _pairwise_distances(pt.coords_b_angstrom)
        assert float(np.max(np.abs(pose_d - ref_d))) < 1e-12

    # Symmetry canonicalization and inverse transform must preserve exact geometry
    q_test = Jacobi6DCoord(
        r_angstrom=4.15,
        theta1_deg=58.0,
        theta2_deg=114.0,
        phi2_deg=237.5,
        chi_deg=291.0,
    )
    xa, xb = jacobi_6d_to_cartesian(q_test, h2, bent_ocs)
    assert float(np.max(np.abs(_pairwise_distances(xb) - ref_d))) < 1e-12

    q_canon = canonicalize_jacobi_6d(q_test, h2, bent_ocs)
    np.testing.assert_allclose(
        _sorted_distance_spectrum(xa, xb),
        _sorted_distance_spectrum(*jacobi_6d_to_cartesian(q_canon, h2, bent_ocs)),
        atol=1e-12,
    )

    q_rec = cartesian_to_jacobi_6d(xa, xb, h2, bent_ocs)
    assert abs(q_rec.r_angstrom - q_test.r_angstrom) < 1e-12
    assert abs(q_rec.theta1_deg - q_test.theta1_deg) < 1e-8
    assert abs(q_rec.theta2_deg - q_test.theta2_deg) < 1e-8
    assert abs(q_rec.phi2_deg - q_test.phi2_deg) < 1e-7
    assert abs(q_rec.chi_deg - q_test.chi_deg) < 1e-8


def test_strictly_collinear_rotated_ocs_remains_linear_with_zero_projection_drift() -> None:
    """Arbitrarily 3D-rotated exact linear OCS stays linear with |x|,|y| <= 1e-12 and < 1e-12 drift."""
    rot_3d = np.array(
        [
            [0.36, -0.48, 0.80],
            [0.80, 0.60, 0.00],
            [-0.48, 0.64, 0.60],
        ],
        dtype=np.float64,
    )
    raw = np.array([[0.0, 0.0, -1.1578], [0.0, 0.0, 0.0], [0.0, 0.0, 1.5601]], dtype=np.float64) @ rot_3d.T
    ocs = prepare_monomer_spec("OCS_rot", ("O", "C", "S"), raw)
    assert ocs.is_linear is True
    assert ocs.rotor_class == "linear"
    assert ocs.point_group == "C_inf_v"
    assert float(np.max(np.abs(ocs.canon_coords_angstrom[:, :2]))) <= 1e-12
    assert float(np.max(np.abs(_pairwise_distances(ocs.canon_coords_angstrom) - _pairwise_distances(raw)))) < 1e-12

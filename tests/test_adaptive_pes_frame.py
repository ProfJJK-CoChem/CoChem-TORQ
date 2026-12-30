"""Strict zero-mock pytest suite for adaptive_pes_frame.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cochem_torq.adaptive_pes_frame import (
    atomic_masses_from_symbols,
    build_principal_frame,
    cartesian_to_com_internal,
    check_interatomic_clash,
    com_internal_to_cartesian_vector,
    compute_com,
    compute_inertia_tensor,
    compute_partner_frame_dihedral,
    generate_canonical_5deg_polar_grid,
    generate_legacy_15deg_polar_grid,
    generate_r_com_grid,
    generate_tier1_mlff_valley_grid,
    generate_tier2_gpu4pyscf_valley_grid,
    place_partner_at_com_coords,
)


def _rotation_matrix_zyx(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Construct an exact SO(3) rotation matrix from Z-Y-X Euler angles."""
    a = math.radians(yaw_deg)
    b = math.radians(pitch_deg)
    c = math.radians(roll_deg)
    rz = np.array(
        [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    ry = np.array(
        [[math.cos(b), 0.0, math.sin(b)], [0.0, 1.0, 0.0], [-math.sin(b), 0.0, math.cos(b)]],
        dtype=np.float64,
    )
    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(c), -math.sin(c)], [0.0, math.sin(c), math.cos(c)]],
        dtype=np.float64,
    )
    return rz @ ry @ rx


# Equilibrium experimental/ab initio planar geometries in Angstroms.
# trans-HCOOH: C, O(carbonyl), O(hydroxyl), H(C-H), H(O-H)
TRANS_HCOOH_SYMBOLS = ["C", "O", "O", "H", "H"]
TRANS_HCOOH_COORDS = np.array(
    [
        [0.000000, 0.405000, 0.000000],   # C
        [1.118000, -0.047000, 0.000000],  # O (=O)
        [-1.028000, -0.453000, 0.000000], # O (-OH)
        [-0.223000, 1.480000, 0.000000],  # H (C-H)
        [-0.654000, -1.348000, 0.000000], # H (O-H, trans to C-H)
    ],
    dtype=np.float64,
)

# cis-HCOOH: O-H rotated to cis relative to C-H
CIS_HCOOH_SYMBOLS = ["C", "O", "O", "H", "H"]
CIS_HCOOH_COORDS = np.array(
    [
        [0.000000, 0.405000, 0.000000],   # C
        [1.118000, -0.047000, 0.000000],  # O (=O)
        [-1.028000, -0.453000, 0.000000], # O (-OH)
        [-0.223000, 1.480000, 0.000000],  # H (C-H)
        [-1.882000, -0.005000, 0.000000], # H (O-H, cis to C-H)
    ],
    dtype=np.float64,
)

# Equilibrium H2S (r_SH = 1.336 A, angle H-S-H = 92.1 deg)
H2S_SYMBOLS = ["S", "H", "H"]
_HALF_HSH = math.radians(92.1 / 2.0)
H2S_COORDS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.336 * math.sin(_HALF_HSH), 1.336 * math.cos(_HALF_HSH), 0.0],
        [-1.336 * math.sin(_HALF_HSH), 1.336 * math.cos(_HALF_HSH), 0.0],
    ],
    dtype=np.float64,
)

# Equilibrium linear N2O (r_NN = 1.128 A, r_NO = 1.184 A)
N2O_SYMBOLS = ["N", "N", "O"]
N2O_COORDS = np.array(
    [
        [-1.128, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.184, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@pytest.mark.parametrize(
    ("symbols", "coords"),
    [
        (TRANS_HCOOH_SYMBOLS, TRANS_HCOOH_COORDS),
        (CIS_HCOOH_SYMBOLS, CIS_HCOOH_COORDS),
    ],
)
def test_principal_frame_diagonalization_orthogonality_and_handedness(
    symbols: list[str],
    coords: np.ndarray,
) -> None:
    masses = atomic_masses_from_symbols(symbols)
    frame = build_principal_frame(coords, masses=masses)

    # Orthonormality R^T R = I and right-handed det(R) = +1.
    np.testing.assert_allclose(frame.axes.T @ frame.axes, np.eye(3), atol=1e-13)
    np.testing.assert_allclose(frame.axes @ frame.axes.T, np.eye(3), atol=1e-13)
    assert math.isclose(float(np.linalg.det(frame.axes)), 1.0, abs_tol=1e-13)

    # Moments sorted I_a <= I_b <= I_c and planar relation I_a + I_b == I_c.
    assert frame.moments[0] <= frame.moments[1] <= frame.moments[2]
    assert math.isclose(
        float(frame.moments[0] + frame.moments[1]),
        float(frame.moments[2]),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # Inertia tensor is diagonal in the principal frame.
    coords_frame = frame.lab_to_frame(coords)
    com_frame, inertia_frame = compute_inertia_tensor(coords_frame, masses)
    np.testing.assert_allclose(com_frame, np.zeros(3), atol=1e-13)
    np.testing.assert_allclose(inertia_frame, np.diag(frame.moments), atol=1e-12)


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll", "shift"),
    [
        (37.5, -52.0, 128.4, np.array([3.2, -7.1, 4.5])),
        (180.0, 0.0, 0.0, np.array([-10.0, 2.5, -1.3])),
        (-95.0, 89.2, -143.7, np.array([0.5, 0.5, -9.8])),
        (12.3, 45.6, 78.9, np.array([15.0, -22.0, 31.4])),
    ],
)
def test_frame_and_internal_coords_invariant_under_rigid_se3_transforms(
    yaw: float,
    pitch: float,
    roll: float,
    shift: np.ndarray,
) -> None:
    a_masses = atomic_masses_from_symbols(TRANS_HCOOH_SYMBOLS)
    b_masses = atomic_masses_from_symbols(H2S_SYMBOLS)

    frame_ref = build_principal_frame(TRANS_HCOOH_COORDS, masses=a_masses)
    b_placed = place_partner_at_com_coords(
        frame_a=frame_ref,
        partner_coords=H2S_COORDS,
        partner_masses=b_masses,
        r_com=3.85,
        theta_com_deg=137.5,
        phi_com_deg=-23.4,
        align_partner_to_frame_a=True,
    )
    internal_ref = cartesian_to_com_internal(
        TRANS_HCOOH_COORDS,
        a_masses,
        b_placed,
        b_masses,
        frame_a=frame_ref,
        partner_ref_atom_index=1,
    )

    rot = _rotation_matrix_zyx(yaw, pitch, roll)
    a_transformed = TRANS_HCOOH_COORDS @ rot.T + shift
    b_transformed = b_placed @ rot.T + shift

    frame_new = build_principal_frame(a_transformed, masses=a_masses)
    # Deterministic sign convention prevents +/-180 deg eigenvector flips.
    np.testing.assert_allclose(frame_new.moments, frame_ref.moments, atol=1e-11)
    np.testing.assert_allclose(frame_new.axes, frame_ref.axes @ rot.T, atol=1e-11)
    np.testing.assert_allclose(
        frame_new.lab_to_frame(a_transformed),
        frame_ref.lab_to_frame(TRANS_HCOOH_COORDS),
        atol=1e-11,
    )

    internal_new = cartesian_to_com_internal(
        a_transformed,
        a_masses,
        b_transformed,
        b_masses,
        frame_a=frame_new,
        partner_ref_atom_index=1,
    )
    assert math.isclose(internal_new.r_com, internal_ref.r_com, abs_tol=1e-11)
    assert math.isclose(internal_new.theta_com_deg, internal_ref.theta_com_deg, abs_tol=1e-10)
    assert math.isclose(internal_new.phi_com_deg, internal_ref.phi_com_deg, abs_tol=1e-10)
    assert internal_new.partner_dihedral_deg is not None
    assert internal_ref.partner_dihedral_deg is not None
    assert math.isclose(
        internal_new.partner_dihedral_deg,
        internal_ref.partner_dihedral_deg,
        abs_tol=1e-10,
    )


@pytest.mark.parametrize(
    ("r_com", "theta_deg", "phi_deg"),
    [
        (3.2, 0.0, 0.0),
        (3.6, 5.0, 0.0),
        (4.1, 90.0, 15.25),
        (3.8, 180.0, -30.0),
        (4.5, 275.5, 42.75),
        (5.0, 355.0, -68.125),
    ],
)
def test_cartesian_internal_com_roundtrip_precision(
    r_com: float,
    theta_deg: float,
    phi_deg: float,
) -> None:
    a_masses = atomic_masses_from_symbols(TRANS_HCOOH_SYMBOLS)
    b_masses = atomic_masses_from_symbols(N2O_SYMBOLS)

    # Rotate monomer A into an arbitrary lab orientation first.
    rot = _rotation_matrix_zyx(63.0, -29.0, 111.0)
    a_lab = TRANS_HCOOH_COORDS @ rot.T + np.array([1.25, -4.5, 2.75])
    frame_a = build_principal_frame(a_lab, masses=a_masses)

    partner_lab = place_partner_at_com_coords(
        frame_a=frame_a,
        partner_coords=N2O_COORDS,
        partner_masses=b_masses,
        r_com=r_com,
        theta_com_deg=theta_deg,
        phi_com_deg=phi_deg,
    )

    recovered = cartesian_to_com_internal(
        a_lab,
        a_masses,
        partner_lab,
        b_masses,
        frame_a=frame_a,
    )
    assert abs(recovered.r_com - r_com) < 1e-10
    assert abs(recovered.theta_com_deg - (theta_deg % 360.0)) < 1e-10
    assert abs(recovered.phi_com_deg - phi_deg) < 1e-10

    # Round-trip back to Cartesian COM vector.
    com_b_recovered = com_internal_to_cartesian_vector(
        recovered.r_com,
        recovered.theta_com_deg,
        recovered.phi_com_deg,
        frame_a=frame_a,
    )
    com_b_actual = compute_com(partner_lab, b_masses)
    np.testing.assert_allclose(com_b_recovered, com_b_actual, atol=1e-11)


def test_partner_frame_dihedral_helper_bounds() -> None:
    a_masses = atomic_masses_from_symbols(TRANS_HCOOH_SYMBOLS)
    b_masses = atomic_masses_from_symbols(H2S_SYMBOLS)
    frame_a = build_principal_frame(TRANS_HCOOH_COORDS, masses=a_masses)

    partner_lab = place_partner_at_com_coords(
        frame_a=frame_a,
        partner_coords=H2S_COORDS,
        partner_masses=b_masses,
        r_com=4.0,
        theta_com_deg=45.0,
        phi_com_deg=0.0,
        partner_rotation=_rotation_matrix_zyx(25.0, 40.0, -15.0),
        align_partner_to_frame_a=True,
    )
    dih = compute_partner_frame_dihedral(frame_a, partner_lab, b_masses, partner_ref_atom_index=1)
    assert -180.0 <= dih < 180.0


def test_grid_generators_exact_bin_counts_and_endpoints() -> None:
    legacy_grid = generate_legacy_15deg_polar_grid(r_min=2.8, r_max=5.2, r_step=0.2)
    canonical_grid = generate_canonical_5deg_polar_grid(r_min=2.8, r_max=5.2, r_step=0.2)
    tier1_grid = generate_tier1_mlff_valley_grid()
    tier2_grid = generate_tier2_gpu4pyscf_valley_grid()
    r_grid = generate_r_com_grid(r_min=2.8, r_max=5.2, r_step=0.2)

    # Legacy 15-deg -> 24 theta bins; canonical 5-deg -> 72 theta bins.
    assert legacy_grid.n_theta == 24
    assert legacy_grid.theta_deg[0] == 0.0
    assert legacy_grid.theta_deg[-1] == 345.0

    assert canonical_grid.n_theta == 72
    assert canonical_grid.theta_deg[0] == 0.0
    assert canonical_grid.theta_deg[-1] == 355.0
    assert r_grid.size == 13
    assert math.isclose(float(r_grid[0]), 2.8, abs_tol=1e-12)
    assert math.isclose(float(r_grid[-1]), 5.2, abs_tol=1e-12)
    assert len(canonical_grid) == 72 * 13
    assert len(canonical_grid.points()) == 72 * 13

    # Tier-2 GPU4PySCF 1.0-deg -> 360 bins (0.0 to 359.0 deg).
    assert tier2_grid.size == 360
    assert tier2_grid[0] == 0.0
    assert tier2_grid[-1] == 359.0
    np.testing.assert_allclose(np.diff(tier2_grid), 1.0, atol=1e-12)

    # Tier-1 MLFF 0.1-deg -> 3,600 bins (0.0 to 359.9 deg).
    assert tier1_grid.size == 3600
    assert tier1_grid[0] == 0.0
    assert math.isclose(float(tier1_grid[-1]), 359.9, abs_tol=1e-12)
    np.testing.assert_allclose(np.diff(tier1_grid), 0.1, atol=1e-12)


def test_clash_filter_catches_overlap_and_passes_vdw_equilibrium() -> None:
    a_masses = atomic_masses_from_symbols(TRANS_HCOOH_SYMBOLS)
    b_masses_h2s = atomic_masses_from_symbols(H2S_SYMBOLS)
    b_masses_n2o = atomic_masses_from_symbols(N2O_SYMBOLS)
    frame_a = build_principal_frame(TRANS_HCOOH_COORDS, masses=a_masses)

    # Overlapping HCOOH-H2S geometry at R_COM = 1.2 A must be flagged as clash.
    b_clashing = place_partner_at_com_coords(
        frame_a=frame_a,
        partner_coords=H2S_COORDS,
        partner_masses=b_masses_h2s,
        r_com=1.2,
        theta_com_deg=0.0,
        phi_com_deg=0.0,
    )
    clash_res = check_interatomic_clash(TRANS_HCOOH_COORDS, b_clashing, min_distance_cutoff=1.6)
    assert clash_res.status == "skipped_clash"
    assert clash_res.min_distance_angstrom < 1.6

    # Equilibrium vdW separation for HCOOH-H2S (R_COM = 4.2 A) must pass.
    b_vdw_h2s = place_partner_at_com_coords(
        frame_a=frame_a,
        partner_coords=H2S_COORDS,
        partner_masses=b_masses_h2s,
        r_com=4.2,
        theta_com_deg=90.0,
        phi_com_deg=0.0,
    )
    valid_h2s = check_interatomic_clash(TRANS_HCOOH_COORDS, b_vdw_h2s, min_distance_cutoff=1.6)
    assert valid_h2s.status == "valid"
    assert valid_h2s.min_distance_angstrom >= 1.6

    # Equilibrium vdW separation for HCOOH-N2O (R_COM = 4.4 A, out-of-plane) must pass.
    b_vdw_n2o = place_partner_at_com_coords(
        frame_a=frame_a,
        partner_coords=N2O_COORDS,
        partner_masses=b_masses_n2o,
        r_com=4.4,
        theta_com_deg=210.0,
        phi_com_deg=30.0,
    )
    valid_n2o = check_interatomic_clash(TRANS_HCOOH_COORDS, b_vdw_n2o, min_distance_cutoff=1.6)
    assert valid_n2o.status == "valid"
    assert valid_n2o.min_distance_angstrom >= 1.6

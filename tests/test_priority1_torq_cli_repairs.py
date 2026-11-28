"""Zero-mock regression tests for FRIC-05 (local doctor default) and FRIC-06 (cochem-torq torsional-scan & parse-vpt2 CLI)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from cochem_torq import cli


def test_cli_doctor_defaults_to_local_validation_outside_github_actions(
    capsys,
) -> None:
    """FRIC-05: Outside GITHUB_ACTIONS=true, `cochem-torq doctor` checks local_validation without blocking on gh CLI."""
    previous = os.environ.pop("GITHUB_ACTIONS", None)
    try:
        rc = cli.main(["doctor"])
    finally:
        if previous is not None:
            os.environ["GITHUB_ACTIONS"] = previous
    out = json.loads(capsys.readouterr().out)
    assert out["execution"] == "local_validation"
    assert not any("GitHub CLI" in r for r in out["blocking_reasons"])
    assert rc in (0, 3)


def test_cli_torsional_scan_h2o2_real_pyscf_geometric(tmp_path: Path, capsys) -> None:
    """FRIC-06: Real PySCF + geomeTRIC relaxed 1D torsional scan on H2O2 via `cochem-torq torsional-scan`."""
    h2o2_xyz = tmp_path / "h2o2.xyz"
    h2o2_xyz.write_text(
        "4\nH2O2 start\n"
        "H  0.80  0.50  0.73\n"
        "O  0.00  0.00  0.73\n"
        "O  0.00  0.00 -0.73\n"
        "H -0.80  0.50 -0.73\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "h2o2_scan.json"
    rc = cli.main(
        [
            "torsional-scan",
            "--molecule-id",
            "H2O2",
            "--xyz",
            str(h2o2_xyz),
            "--dihedral",
            "0",
            "1",
            "2",
            "3",
            "--angles",
            "0,115,180",
            "--method",
            "rhf",
            "--basis",
            "6-31g*",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "cochem.torq.relaxed-torsional-scan/1"
    assert len(receipt["points"]) == 3
    assert all(pt["scf_converged"] is True for pt in receipt["points"])
    # Polarized 6-31G* reproduces BOTH cis (> 0) and trans (> 0) barriers of H2O2!
    assert receipt["cis_barrier_kcal_mol"] is not None and receipt["cis_barrier_kcal_mol"] > 4.0
    assert receipt["trans_barrier_kcal_mol"] is not None and receipt["trans_barrier_kcal_mol"] > 0.2
    _ = capsys.readouterr()


def test_cli_parse_vpt2_real_orca_fixture(tmp_path: Path, capsys) -> None:
    """FRIC-06 companion: `cochem-torq parse-vpt2` parses real ORCA 6.1.1 VPT2 output and exports handoff."""
    fixture = Path(__file__).resolve().parent / "fixtures" / "chem490_vpt2" / "vpt2_water_b3lyp.out"
    out_json = tmp_path / "water_vpt2.json"
    handoff_dir = tmp_path / "handoff"
    rc = cli.main(
        [
            "parse-vpt2",
            str(fixture),
            "--output",
            str(out_json),
            "--handoff-dir",
            str(handoff_dir),
            "--molecule-id",
            "H2O_VPT2",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["has_vpt2_block"] is True
    assert data["b0_status"] == "AVAILABLE"
    assert Path(data["handoff_packet_path"]).is_file()
    assert (handoff_dir / "H2O_VPT2_handoff.json").is_file()
    _ = capsys.readouterr()

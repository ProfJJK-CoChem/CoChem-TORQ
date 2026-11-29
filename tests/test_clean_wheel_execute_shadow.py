"""Zero-mock regression test: clean-wheel cochem-torq execute under CWD cochem/ shadowing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.real_engine
def test_cochem_torq_execute_isolated_under_cwd_cochem_shadowing(
    tmp_path: Path,
) -> None:
    """Verify `cochem-torq execute` succeeds when CWD contains a shadowing `cochem/` package.

    Reproduces the GitHub Codespace failure where running `cochem-torq execute`
    from `/workspaces/CoChem-BASE` (which contains a top-level `cochem/` directory)
    shadowed `CoChem-TORQ`'s wheel-packaged `cochem.orchestration.campaign` whenever
    the wrapper omitted Python isolated mode (`-I`).
    """
    repo_root = Path(__file__).resolve().parents[1]
    request_src = (
        repo_root / "benchmarks" / "published-values" / "qm9-water" / "request.json"
    )
    assert request_src.is_file(), f"Missing canonical request fixture: {request_src}"

    shadow_cwd = tmp_path / "shadow_base_cwd"
    (shadow_cwd / "cochem" / "orchestration").mkdir(parents=True)
    (shadow_cwd / "cochem" / "__init__.py").write_text("", encoding="utf-8")
    (shadow_cwd / "cochem" / "orchestration" / "__init__.py").write_text(
        "", encoding="utf-8"
    )

    out_dir = tmp_path / "torq_exec_out"
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        (
            "import sys; from cochem_torq.cli import main; "
            "sys.argv[0] = 'cochem-torq'; raise SystemExit(main())"
        ),
        "execute",
        "--request",
        str(request_src),
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(shadow_cwd),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"cochem-torq execute failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    result_path = out_dir / "result.json"
    assert result_path.is_file(), f"Expected result.json at {result_path}"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "complete", payload
    assert not payload.get("errors"), payload.get("errors")
    assert payload["stages"]["equilibrium_geometry"]["status"] == "available"
    assert payload["stages"]["harmonic_analysis"]["status"] == "available"
    assert payload["stages"]["equilibrium_constants"]["status"] == "available"

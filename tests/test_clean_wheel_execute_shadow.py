"""Zero-mock test: clean-wheel cochem-torq execute under CWD cochem/ shadowing."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


def _run_isolated_torq(
    cli_args: list[str],
    *,
    cwd: Path,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    """Invoke cochem-torq CLI in Python isolated mode (-I -B) from cwd."""
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-c",
        (
            "import sys; from cochem_torq.cli import main; "
            "sys.argv[0] = 'cochem-torq'; raise SystemExit(main())"
        ),
        *cli_args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.mark.real_engine
def test_cochem_torq_execute_isolated_under_cwd_cochem_shadowing(
    tmp_path: Path,
) -> None:
    """Verify `cochem-torq` plan/approve/execute succeeds under CWD `cochem/` shadowing.

    Reproduces the GitHub Codespace failure where running `cochem-torq execute`
    from `/workspaces/CoChem-BASE` (which contains a top-level `cochem/` directory)
    shadowed `CoChem-TORQ`'s wheel-packaged `cochem.orchestration.campaign` whenever
    the wrapper omitted Python isolated mode (`-I`), while satisfying the canonical
    hosted execution approval gate (`GITHUB_ACTIONS=true`) via real `plan` and
    `approve-plan` CLI invocations.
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

    plan_path = tmp_path / "plan.json"
    plan_proc = _run_isolated_torq(
        [
            "plan",
            "--request",
            str(request_src),
            "--output",
            str(plan_path),
        ],
        cwd=shadow_cwd,
        timeout=60,
    )
    assert plan_proc.returncode == 0, (
        f"cochem-torq plan failed (rc={plan_proc.returncode}):\n"
        f"STDOUT:\n{plan_proc.stdout}\nSTDERR:\n{plan_proc.stderr}"
    )
    assert plan_path.is_file(), f"Expected plan.json at {plan_path}"

    approved_plan_path = tmp_path / "approved_plan.json"
    approve_proc = _run_isolated_torq(
        [
            "approve-plan",
            "--plan",
            str(plan_path),
            "--actor",
            "ci-clean-wheel-shadow-test",
            "--output",
            str(approved_plan_path),
        ],
        cwd=shadow_cwd,
        timeout=60,
    )
    assert approve_proc.returncode == 0, (
        f"cochem-torq approve-plan failed (rc={approve_proc.returncode}):\n"
        f"STDOUT:\n{approve_proc.stdout}\nSTDERR:\n{approve_proc.stderr}"
    )
    assert approved_plan_path.is_file(), (
        f"Expected approved_plan.json at {approved_plan_path}"
    )
    approval_sha256 = hashlib.sha256(
        approved_plan_path.read_bytes()
    ).hexdigest()

    out_dir = tmp_path / "torq_exec_out"
    proc = _run_isolated_torq(
        [
            "execute",
            "--request",
            str(request_src),
            "--approved-plan",
            str(approved_plan_path),
            "--expected-approval-sha256",
            approval_sha256,
            "--output-dir",
            str(out_dir),
        ],
        cwd=shadow_cwd,
        timeout=180,
    )
    diag = ""
    if proc.returncode != 0:
        for cand in (out_dir / "result.json", out_dir / "worker.log"):
            if cand.is_file():
                body = cand.read_text(encoding="utf-8", errors="replace")[:2000]
                diag += f"\n--- {cand.name} ---\n{body}"
    assert proc.returncode == 0, (
        f"cochem-torq execute failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}{diag}"
    )

    result_path = out_dir / "result.json"
    assert result_path.is_file(), f"Expected result.json at {result_path}"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["status"] == "complete", payload
    assert not payload.get("errors"), payload.get("errors")
    assert payload["stages"]["equilibrium_geometry"]["status"] == "available"
    assert payload["stages"]["harmonic_analysis"]["status"] == "available"
    assert payload["stages"]["equilibrium_constants"]["status"] == "available"

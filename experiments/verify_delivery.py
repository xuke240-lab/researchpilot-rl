"""Final delivery checks: real HTTP, installed wheel, lesson coverage and test report."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

from researchpilot_rl.io import DATA, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]


def command(arguments, log, cwd=ROOT, timeout=120):
    result = subprocess.run(
        arguments,
        cwd=cwd,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text(result.stdout + result.stderr, encoding="utf-8")
    return dict(command=arguments, returncode=result.returncode, log=str(log))


def verify():
    checks = {}
    checks["lint"] = command(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "mini_llm",
            "researchpilot_rl",
            "teaching",
            "competition",
            "experiments",
            "demo",
            "src/train",
            "--select",
            "F",
        ],
        "reports/lint.log",
    )
    checks["tests"] = command(
        [sys.executable, "-m", "pytest", "-q", "--junitxml=reports/test-results.xml"],
        "reports/pytest.log",
    )
    checks["dependencies"] = command(
        [sys.executable, "-m", "pip", "check"], "reports/pip_check.log"
    )
    checks["teaching"] = command(
        [sys.executable, "-m", "teaching.audit"], "reports/teaching_audit.log"
    )
    example = next(
        row for row in read_jsonl(DATA / "qa.jsonl") if row["split"] == "test"
    )
    with httpx.Client(base_url="http://127.0.0.1:18084", timeout=60) as client:
        health = client.get("/health")
        health.raise_for_status()
        response = client.post(
            "/ask", json={"question": example["question"], "budget": 8}
        )
        response.raise_for_status()
        value = response.json()
        trace = client.get("/trace/" + value["request_id"])
        trace.raise_for_status()
        evaluation = client.post("/eval")
        evaluation.raise_for_status()
        checks["docker_http"] = dict(
            health=health.json(),
            actual=value["result"]["answer"],
            expected=example["answer"],
            answer_matches=value["result"]["answer"] == example["answer"],
            trace_retrieved=True,
            calls=value["calls"],
            fixed_100_eval=evaluation.json(),
        )
    wheel_check = command(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            "data/dist",
            ".",
        ],
        "reports/wheel_build.log",
    )
    checks["wheel_build"] = wheel_check
    if wheel_check["returncode"] == 0:
        environment = ROOT / "data/package-check"
        checks["isolated_venv"] = command(
            [sys.executable, "-m", "venv", "--system-site-packages", str(environment)],
            "reports/venv.log",
        )
        python = environment / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        wheel = max((ROOT / "data/dist").glob("*.whl"), key=lambda p: p.stat().st_mtime)
        checks["wheel_install"] = command(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--force-reinstall",
                str(wheel),
            ],
            "reports/wheel_install.log",
        )
        # -I and an unrelated cwd prevent imports from accidentally resolving to checkout.
        script = """import json
from researchpilot_rl.io import DATA, read_jsonl
from demo.app import ask
from experiments.gradcheck import run
row = next(x for x in read_jsonl(DATA/'qa.jsonl') if x['split']=='test')
assert ask(row['question'])['answer'] == row['answer']
assert run()['passed']
print(json.dumps({'installed_demo':'passed','installed_gradcheck':'passed'}))"""
        with tempfile.TemporaryDirectory() as directory:
            checks["installed_outside_checkout"] = command(
                [str(python), "-I", "-c", script],
                "reports/installed_check.log",
                cwd=directory,
            )
    checks["scope"] = dict(
        docker="Actual clean Linux CPU image build and HTTP smoke/eval",
        venv="Isolated interpreter and installed wheel; shares preinstalled ML dependencies (not a fresh GPU dependency rebuild)",
        learner_understanding="Not inferred or graded by automation",
        competition="Synthetic smoke only; no official submission",
    )
    import xml.etree.ElementTree as ET

    tree = ET.parse("reports/test-results.xml")
    checks["test_count"] = sum(
        int(s.attrib.get("tests", 0)) for s in tree.findall(".//testsuite")
    )
    checks["all_required_passed"] = (
        all(
            value.get("returncode", 0) == 0
            for value in checks.values()
            if isinstance(value, dict)
        )
        and checks["docker_http"]["answer_matches"]
    )
    write_json("reports/validation.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    if not checks["all_required_passed"]:
        raise RuntimeError("Delivery checks failed; inspect reports/validation.json")
    return checks


if __name__ == "__main__":
    verify()

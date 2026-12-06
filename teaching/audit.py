"""Check all 84 authored lessons and their local reading targets; do not score learners."""

import ast
import json
import re
from pathlib import Path
from urllib.parse import unquote

from researchpilot_rl.io import write_json
from teaching.curriculum import records

ROOT = Path(__file__).resolve().parents[1]


def audit():
    lessons = records()
    rows = json.loads(
        (ROOT / "teaching/original_plan.json").read_text(encoding="utf-8")
    )[1:]
    errors = []
    for row in rows:
        day = row[0]
        for target in lessons[day]["files"]:
            filename, _, symbol = target.partition("#")
            path = ROOT / filename
            if not path.exists():
                errors.append(f"{day}: missing {filename}")
                continue
            if symbol and path.suffix == ".py":
                names = {
                    node.name
                    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
                }
                if symbol not in names:
                    errors.append(f"{day}: missing symbol {target}")
        for category in ["days", "submissions"]:
            if not (ROOT / f"teaching/{category}/{day}.md").exists():
                errors.append(f"Missing {category}/{day}")
    # Validate the actual reading route, not merely that 84 page filenames exist.
    documents = [ROOT / "README.md", ROOT / "portfolio.md"]
    for directory in ["docs", "reports", "teaching"]:
        documents.extend((ROOT / directory).rglob("*.md"))
    links_checked = 0
    for document in documents:
        for reference in re.findall(
            r"!?\[[^\]]*\]\(([^)]+)\)", document.read_text(encoding="utf-8")
        ):
            if reference.startswith(("http:", "https:", "#")):
                continue
            target = unquote(reference.split("#")[0])
            links_checked += 1
            if target and not (document.parent / target).exists():
                errors.append(
                    f"Broken link in {document.relative_to(ROOT)}: {reference}"
                )
    result = dict(
        days=len(rows),
        unique_days=len({row[0] for row in rows}),
        original_hours=sum(float(row[11]) for row in rows),
        lesson_files=len(list((ROOT / "teaching/days").glob("D*.md"))),
        submission_templates=len(list((ROOT / "teaching/submissions").glob("D*.md"))),
        links_checked=links_checked,
        errors=errors,
        learner_completed_inferred=False,
    )
    write_json(ROOT / "reports/teaching_audit.json", result)
    if errors:
        raise ValueError("\n".join(errors))
    return result


if __name__ == "__main__":
    print(audit())

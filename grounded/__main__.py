"""CLI.

  python -m grounded --cases                      run every example case
  python -m grounded REF.txt ANSWER.txt [--required FACTS.txt] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checker import check, Report

ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "cases"


def load_case(path: Path) -> dict:
    case = json.loads(path.read_text(encoding="utf-8"))
    if "reference_file" in case:
        case["reference"] = (path.parent / case["reference_file"]).read_text(encoding="utf-8")
    return case


def all_cases() -> list[tuple[Path, dict]]:
    return [(p, load_case(p)) for p in sorted(CASES_DIR.glob("*.json"))]


def render(report: Report) -> str:
    lines = [f"Overall: {report.overall}"]
    for i, r in enumerate(report.claims, 1):
        lines.append(f"  [{i}] {r.verdict:<12} cov={r.coverage:.2f}  {r.claim}")
        if r.evidence and r.verdict != "UNSUPPORTED":
            lines.append(f"        evidence: {r.evidence}")
        if r.reason:
            lines.append(f"        why: {r.reason}")
    for fact in report.missing_required:
        lines.append(f"  MISSING required fact: {fact}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="grounded", description="Check an AI answer against a reference document.")
    ap.add_argument("reference", nargs="?", help="reference document (text file)")
    ap.add_argument("answer", nargs="?", help="AI answer (text file, or '-' for stdin)")
    ap.add_argument("--required", help="text file with one required fact per line")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--cases", action="store_true", help="run all example cases in cases/")
    args = ap.parse_args(argv)

    if args.cases:
        for path, case in all_cases():
            report = check(case["reference"], case["answer"], case.get("required_facts"))
            print(f"=== {path.stem}: {case.get('description', '')}")
            print(json.dumps(report.to_dict(), indent=2) if args.json else render(report))
            print()
        return 0

    if not (args.reference and args.answer):
        ap.error("give REFERENCE and ANSWER files, or --cases")

    reference = Path(args.reference).read_text(encoding="utf-8")
    answer = sys.stdin.read() if args.answer == "-" else Path(args.answer).read_text(encoding="utf-8")
    required = None
    if args.required:
        required = [l.strip() for l in Path(args.required).read_text(encoding="utf-8").splitlines() if l.strip()]

    report = check(reference, answer, required)
    print(json.dumps(report.to_dict(), indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

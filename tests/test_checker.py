from pathlib import Path

import pytest

from grounded import check
from grounded.__main__ import all_cases, main

POLICY = (Path(__file__).resolve().parent.parent / "cases" / "policy.txt").read_text(encoding="utf-8")
CASES = all_cases()


# --- The example cases (expected verdicts written by hand, before running) ---

@pytest.mark.parametrize("path,case", CASES, ids=[p.stem for p, _ in CASES])
def test_example_case(path, case):
    report = check(case["reference"], case["answer"], case.get("required_facts"))
    got = [c.verdict for c in report.claims]
    assert got == case["expected_claims"], f"\n{report.to_dict()}"
    assert report.overall == case["expected_overall"]
    assert report.missing_required == case.get("expected_missing", [])


def test_have_the_three_required_kinds():
    overall = {c["expected_overall"] for _, c in CASES}
    assert {"GROUNDED", "UNGROUNDED", "PARTIALLY_GROUNDED"} <= overall


# --- Unit checks on the individual signals ---

def test_contradiction_explains_the_number():
    r = check(POLICY, "Damaged items can be reported within 30 days of delivery.").claims[0]
    assert r.verdict == "CONTRADICTED"
    assert "14" in r.reason and "30" in r.reason


def test_contractions_count_as_negation():
    r = check(POLICY, "Gift cards can't be returned.").claims[0]
    assert r.verdict == "SUPPORTED"


def test_number_words_are_normalised():
    r = check(POLICY, "Customers may return most items within thirty days of delivery for a full refund.").claims[0]
    assert r.verdict == "SUPPORTED"


def test_missing_terms_are_shown_as_written():
    r = check(POLICY, "Damaged items can be reported within 14 days of delivery for a free replacement or a cash bonus.").claims[0]
    assert r.missing_terms == ["cash", "bonus"]
    assert "bonus" in r.reason


def test_empty_answer():
    assert check(POLICY, "").overall == "EMPTY"


def test_cli_runs_cases(capsys):
    assert main(["--cases"]) == 0
    assert "CONTRADICTS_REFERENCE" in capsys.readouterr().out


# --- Known failures: what a human would say vs. what the checker says ---
# strict=True: if one of these starts passing, the test suite tells us.

KNOWN_FAILURES = [
    # (claim, correct verdict, why the checker gets it wrong)
    ("You'll get your money back if you send it back within a month.",
     "SUPPORTED", "pure paraphrase, no shared words -> UNSUPPORTED"),
    ("You don't need to pay for return shipping on orders over $50.",
     "SUPPORTED", "negated paraphrase of 'free' -> false CONTRADICTED"),
    ("Items must be used and in their original packaging.",
     "CONTRADICTED", "antonym (used/unused) is just a missing word -> PARTIAL"),
    ("Refunds take 30 days.",
     "CONTRADICTED", "bag of words: '30 days' belongs to returns, not refunds -> SUPPORTED"),
]


@pytest.mark.xfail(strict=True, reason="documented limitation of word-overlap matching")
@pytest.mark.parametrize("claim,correct,why", KNOWN_FAILURES, ids=[w for *_, w in KNOWN_FAILURES])
def test_known_failure(claim, correct, why):
    assert check(POLICY, claim).claims[0].verdict == correct

"""Deterministic grounding checker.

Given a reference document and an AI answer, split the answer into claims and
decide for each claim whether the reference supports it.

How a claim is judged (no ML, no API):
  1. Normalise text into content tokens (lowercase, drop stopwords, light
     suffix stemming, number words -> digits).
  2. Find the reference sentence that covers the largest share of the claim's
     tokens ("coverage").
  3. Check for two kinds of conflict against that sentence:
       - numbers: the claim uses a number the sentence doesn't, while the
         sentence has a different number (e.g. 60 days vs 30 days)
       - polarity: one side is negated ("cannot") and the other isn't
  4. Verdict:
       CONTRADICTED  conflict found and coverage >= PARTIAL_AT
       SUPPORTED     coverage >= SUPPORTED_AT, no conflict, no new numbers
       PARTIAL       coverage >= PARTIAL_AT (some of the claim is extra)
       UNSUPPORTED   otherwise
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

SUPPORTED_AT = 0.85
PARTIAL_AT = 0.5
OFF_TOPIC_BELOW = 0.15  # claim-vs-whole-document coverage
REQUIRED_FACT_AT = 0.6

STOPWORDS = set(
    """
    a an the and or but if then so to of in on at by for from with within into
    onto over under about after before as is are was were be been being am do
    does did done have has had having will would shall should can could may
    might must i you your yours we our ours us they them their it its this that
    these those there here what which who whom when where why how all any most
    some such only own same than too very just also each every other more
    otherwise me my he she his her up out off again further once
    """.split()
) | set(
    # light verbs / particles that carry little policy meaning
    "get gets got go goes going went back make makes made take takes took".split()
)

NEGATIONS = {"not", "no", "never", "cannot", "none", "nor", "without"}

NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "fourteen": "14", "fifteen": "15", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "ninety": "90", "hundred": "100",
}

TOKEN_RE = re.compile(r"\d+(?:\.\d+)?|[a-z]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|;\s*|\n+")


# --------------------------------------------------------------------------
# Text processing
# --------------------------------------------------------------------------

def split_sentences(text: str) -> list[str]:
    parts = SENTENCE_RE.split(text)
    out = []
    for p in parts:
        p = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", p).strip()  # bullets
        if len(TOKEN_RE.findall(p.lower())) >= 2:
            out.append(p)
    return out


def _stem(word: str) -> str:
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            break
    else:
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
    if len(word) > 4 and word.endswith("e"):
        word = word[:-1]
    return word


def _raw_words(text: str) -> list[str]:
    text = text.lower().replace(",", "")
    text = re.sub(r"\b(ca|wo)n['’]t\b", lambda m: {"ca": "can", "wo": "will"}[m.group(1)] + " not", text)
    text = re.sub(r"n['’]t\b", " not", text)  # don't -> do not
    return TOKEN_RE.findall(text)


def _token_pairs(text: str) -> list[tuple[str, str]]:
    """(normalised token, word as written) for each content word."""
    out = []
    for raw in _raw_words(text):
        w = NUMBER_WORDS.get(raw, raw)
        if w in STOPWORDS or w in NEGATIONS:
            continue
        out.append((w if w[0].isdigit() else _stem(w), raw))
    return out


def tokens(text: str) -> list[str]:
    """Content tokens: no stopwords/negations, stemmed, numbers normalised."""
    return [t for t, _ in _token_pairs(text)]


def numbers(text: str) -> set[str]:
    return {t for t in tokens(text) if t[0].isdigit()}


def is_negated(text: str) -> bool:
    return any(w in NEGATIONS for w in _raw_words(text))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

@dataclass
class ClaimResult:
    claim: str
    verdict: str
    coverage: float
    evidence: str | None
    missing_terms: list[str] = field(default_factory=list)
    reason: str = ""
    off_topic: bool = False


@dataclass
class Report:
    overall: str
    claims: list[ClaimResult]
    missing_required: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------
# Core logic
# --------------------------------------------------------------------------

def _coverage(claim_toks: list[str], sent_toks: set[str]) -> tuple[float, list[str]]:
    if not claim_toks:
        return 0.0, []
    unique = list(dict.fromkeys(claim_toks))
    missing = [t for t in unique if t not in sent_toks]
    return 1 - len(missing) / len(unique), missing


def _best_match(text: str, sentences: list[str]) -> tuple[float, str | None, list[str]]:
    """Best evidence sentence. Missing terms are reported as written in the claim."""
    pairs = _token_pairs(text)
    claim_toks = [t for t, _ in pairs]
    as_written = {}
    for t, raw in pairs:
        as_written.setdefault(t, raw)
    best = (0.0, None, list(dict.fromkeys(claim_toks)))
    for s in sentences:
        cov, missing = _coverage(claim_toks, set(tokens(s)))
        if cov > best[0]:
            best = (cov, s, missing)
    cov, evidence, missing = best
    return cov, evidence, [as_written[t] for t in missing]


def check_claim(claim: str, ref_sentences: list[str], ref_all_tokens: set[str]) -> ClaimResult:
    cov, evidence, missing = _best_match(claim, ref_sentences)
    cov = round(cov, 2)

    if evidence is None:
        return ClaimResult(claim, "UNSUPPORTED", 0.0, None, missing,
                           "off topic: shares no content words with reference", off_topic=True)

    # Conflicts are only meaningful when the claim is clearly about the same thing.
    if cov >= PARTIAL_AT:
        claim_nums, ev_nums = numbers(claim), numbers(evidence)
        new_nums = claim_nums - ev_nums
        if new_nums and ev_nums:
            return ClaimResult(
                claim, "CONTRADICTED", cov, evidence, missing,
                f"claim says {sorted(new_nums)}, reference says {sorted(ev_nums)}")
        if is_negated(claim) != is_negated(evidence):
            side = "reference" if is_negated(evidence) else "claim"
            return ClaimResult(claim, "CONTRADICTED", cov, evidence, missing,
                               f"negation mismatch: only the {side} is negated")
        if new_nums:
            return ClaimResult(claim, "UNSUPPORTED", cov, evidence, missing,
                               f"number(s) {sorted(new_nums)} not in reference")

    if cov >= SUPPORTED_AT:
        return ClaimResult(claim, "SUPPORTED", cov, evidence, missing, "")
    if cov >= PARTIAL_AT:
        return ClaimResult(claim, "PARTIAL", cov, evidence, missing,
                           f"not in reference: {', '.join(missing)}")

    doc_cov, _ = _coverage(tokens(claim), ref_all_tokens)
    off = doc_cov < OFF_TOPIC_BELOW
    reason = "off topic" if off else f"weak overlap; not in reference: {', '.join(missing)}"
    return ClaimResult(claim, "UNSUPPORTED", cov, evidence, missing, reason, off_topic=off)


def _overall(results: list[ClaimResult]) -> str:
    verdicts = [r.verdict for r in results]
    if not verdicts:
        return "EMPTY"
    if "CONTRADICTED" in verdicts:
        return "CONTRADICTS_REFERENCE"
    if all(v == "SUPPORTED" for v in verdicts):
        return "GROUNDED"
    if all(r.off_topic for r in results):
        return "OFF_TOPIC"
    if any(v in ("SUPPORTED", "PARTIAL") for v in verdicts):
        return "PARTIALLY_GROUNDED"
    return "UNGROUNDED"


def check(reference: str, answer: str, required_facts: list[str] | None = None) -> Report:
    ref_sentences = split_sentences(reference)
    ref_all = set(tokens(reference))
    results = [check_claim(c, ref_sentences, ref_all) for c in split_sentences(answer)]

    missing_required = []
    answer_claims = split_sentences(answer)
    for fact in required_facts or []:
        cov, _, _ = _best_match(fact, answer_claims)
        if cov < REQUIRED_FACT_AT:
            missing_required.append(fact)

    return Report(_overall(results), results, missing_required)

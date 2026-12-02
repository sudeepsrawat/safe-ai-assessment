# Grounded or not

A small, deterministic checker: give it a reference document and an AI answer,
and it says, claim by claim, whether the document supports the answer.
Python standard library only. No API, no model.

**Live demo:** https://sudeepsrawat.github.io/safe-ai-assessment/ runs the same `checker.py` in the browser via Pyodide. The page is [docs/index.html](docs/index.html).

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt      # only pytest

python -m pytest                     # the tests (one command, Python 3.10+)
python -m grounded --cases           # print the verdicts for every example case
```

Check your own text:

```bash
python -m grounded cases/policy.txt answer.txt
echo "Refunds are issued within 10 business days." | python -m grounded cases/policy.txt -
python -m grounded cases/policy.txt answer.txt --required facts.txt --json
```

Example output:

```
Overall: CONTRADICTS_REFERENCE
  [1] CONTRADICTED cov=0.80  Refunds are issued within 10 business days.
        evidence: Refunds are issued to the original payment method within 5 to 7 business days after we receive the return.
        why: claim says ['10'], reference says ['5', '7']
```

## How it works

All of it is in [grounded/checker.py](grounded/checker.py).

1. **Claims.** The answer is split into sentences, and also at semicolons and line breaks. Each piece is one claim.
2. **Tokens.** Text is lowercased. Stopwords and light verbs ("goes", "back") are dropped, a light suffix stemmer runs, and number words become digits ("thirty" → 30).
3. **Evidence.** For each claim, the checker finds the reference sentence that contains the largest share of the claim's tokens. That share is the `coverage`.
4. **Conflicts.** These only count when coverage is ≥ 0.5, meaning the claim is clearly about the same thing:
   - **numbers**: the claim uses a number the evidence sentence doesn't, and the sentence has a different number (60 days vs 30 days).
   - **negation**: one side is negated ("cannot", "don't", "no") and the other isn't.
5. **Verdict per claim:**

| Verdict | Rule |
|---|---|
| `CONTRADICTED` | a conflict was found |
| `SUPPORTED` | coverage ≥ 0.85 and no new numbers |
| `PARTIAL` | coverage ≥ 0.5. Part of the claim is backed and part is extra; the extra words are listed |
| `UNSUPPORTED` | otherwise. Marked off topic if it barely overlaps the whole document |

**Overall verdict:** `GROUNDED`, `PARTIALLY_GROUNDED`, `UNGROUNDED`, `CONTRADICTS_REFERENCE` or `OFF_TOPIC`.

**Required facts (stretch):** pass a list of facts the answer must contain. Any fact that is not covered by some answer sentence (coverage < 0.6) is reported as missing.

## Cases

All cases use one fictional returns policy, [cases/policy.txt](cases/policy.txt).
I wrote each expected verdict by hand before running the checker.

| Case | What it tests | Expected |
|---|---|---|
| [01_supported](cases/01_supported.json) | light paraphrase of the policy | GROUNDED |
| [02_unsupported](cases/02_unsupported.json) | plausible policy that isn't in the document | UNGROUNDED |
| [03_in_between](cases/03_in_between.json) | 2 supported, 1 padded ("or a cash bonus"), 1 invented | PARTIALLY_GROUNDED |
| [04_contradicts](cases/04_contradicts.json) *(stretch)* | wrong number, flipped negation | CONTRADICTS_REFERENCE |
| [05_off_topic](cases/05_off_topic.json) *(stretch)* | answer about something else | OFF_TOPIC |
| [06_missing_required](cases/06_missing_required.json) *(stretch)* | correct, but leaves out "include your order number" | GROUNDED + 1 missing fact |

## Checking my own work

The first run did not match my expectations, and that showed three bugs:

- **Case 01** came out `PARTIAL`. The answer said "goes **back** to the original payment method", and the filler words lowered coverage to 0.83. Fix: added a short list of generic light verbs to the stopwords. This is tuning, and I'm saying so.
- **Case 05** came out `UNGROUNDED` instead of `OFF_TOPIC`. The overall verdict was checked by comparing the `reason` string, and claims with zero overlap took a different code path with different wording. Fix: added an explicit `off_topic` flag.
- **Case 03, claim 4** was labelled "off topic", but a prepaid return label is about returns. Fix: tightened the threshold.
- A unit test then found a fourth bug: "can't" turned into "ca not", leaving a stray token. Fixed.

## Where it gets it wrong

Each of these is an `xfail(strict=True)` test in [tests/test_checker.py](tests/test_checker.py). If a later change fixes one, the suite reports it.

| Claim | Correct | Checker says | Why |
|---|---|---|---|
| "You'll get your money back if you send it back within a month." | SUPPORTED | UNSUPPORTED | pure paraphrase, no shared words |
| "You don't need to pay for return shipping on orders over $50." | SUPPORTED | CONTRADICTED | "don't need to pay" means "free", but the negation check only sees "don't" |
| "Items must be **used** and in their original packaging." | CONTRADICTED | PARTIAL | an antonym just looks like one missing word |
| "Refunds take 30 days." | CONTRADICTED | **SUPPORTED** | bag of words: "refund", "30" and "days" all appear in the *return window* sentence |

The last one is the dangerous kind: a confident wrong answer that the checker approves.

Other limits:

- A claim joined with "and" is judged as one claim.
- A claim that needs two reference sentences together can only score as `PARTIAL`.
- The thresholds were set by hand against six cases, so they are not calibrated.

## One thing I'd change

I'd replace word overlap with an **entailment check** (a small NLI model such as a DeBERTa MNLI cross-encoder, run locally) applied to the top few evidence sentences. I'd keep the deterministic number and negation checks as a second opinion. NLI handles paraphrase and antonyms, which covers 3 of the 4 known failures. The number check would still catch what NLI models are notoriously bad at. Then I'd grow the case set to 50+ labelled examples and pick the thresholds from that data, not by eye.

If I had more time with the current design, the first fix would be to tie numbers to the noun they modify ("5 to 7 business days" ↔ refunds). That closes the false SUPPORTED in the last known failure.

## Layout

```
grounded/checker.py     the logic
grounded/__main__.py    CLI
cases/                  policy + 6 example cases (JSON)
tests/test_checker.py   case tests, unit tests, known failures
```

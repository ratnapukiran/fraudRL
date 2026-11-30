# fraudRL

A verifiable reinforcement-learning environment for **business spend fraud review**, and a small RL
run that shows a model getting better at it.

A corporate card or expense transaction arrives with its context: the employee and their approval
limit, the receipt, the vendor master record, an employee directory with payout accounts, and the
employee's recent transactions. The model applies a written spend policy and answers with a decision
and the fraud flags that apply. The reward is computed by code, exactly. No LLM judge is involved.

The core package uses only the Python standard library.

## The task

| Flag | Fires when | Decision |
|---|---|---|
| `DUPLICATE_RECEIPT` | the receipt ID matches one in the employee's history (ignoring case, spaces and hyphens) | REJECT |
| `BLOCKED_MERCHANT` | the MCC is liquor, pawn, dating or gambling (judged by MCC, not by name) | REJECT |
| `VENDOR_EMPLOYEE_ACCOUNT` | the vendor's payout account equals an employee's (a possible shell vendor) | REJECT |
| `SPLIT_PURCHASE` | same-merchant spend within 3 days, including this one, exceeds the approval limit | REVIEW |
| `MISSING_RECEIPT` | no receipt and amount over $75 | REVIEW |
| `AMOUNT_MISMATCH` | claimed amount exceeds the receipt total | REVIEW |
| `MEAL_CAP_EXCEEDED` | meals over $75 per attendee | REVIEW |
| `SELF_APPROVAL` | approver ID equals the submitter's ID | REVIEW |

The decision is REJECT if any REJECT flag applies, otherwise REVIEW if any flag applies, otherwise
APPROVE. The full policy the model reads is in [`fraudrl/policy.py`](fraudrl/policy.py).

**Reward** = 0.5 × decision correct + 0.4 × flag F1 + 0.1 × valid flag names. It is **0** for
unparseable output, and **0** for approving a transaction that should be rejected.

## How ground truth is made

1. **Build a clean case**: people, a merchant and category, an amount, a receipt, a vendor record and
   a transaction history.
2. **Inject 0–3 fraud patterns** at known places. Difficulty sets the count: easy 0–1, medium 0–2,
   hard 0–3.
3. **Add decoys**: look-alikes that a careless reviewer flags but the policy allows.
   - a recurring subscription charge with the same merchant and amount but a new receipt
   - same-merchant spend inside the window but under the limit, or over the limit but outside the window
   - an under-claim against the receipt
   - a small purchase without a receipt
   - a meal at exactly $75.00 per head, or a large group meal
   - a hotel called "Golden Casino Resort"
   - an approver with the same first name and a transposed employee ID
   - a vendor account that shares its last four digits with an employee's
4. **Re-derive the answer from the documents alone.** The reference solver never reads the injected
   labels. The tests require it to reproduce them on 3,000 cases and require every flag and decoy to
   occur.

Scripted policies on 1,000 test cases (`python -m fraudrl baselines`):

| Policy | All | Easy | Medium | Hard |
|---|---:|---:|---:|---:|
| approve everything | 0.287 | 0.448 | 0.282 | 0.144 |
| review everything | 0.386 | 0.440 | 0.393 | 0.328 |
| flag everything | 0.380 | 0.271 | 0.370 | 0.492 |
| naive face-value rules engine | 0.630 | 0.655 | 0.597 | 0.647 |
| reference solver | 1.000 | 1.000 | 1.000 | 1.000 |

The naive rules engine matches strings exactly, compares names instead of IDs, ignores attendees and
the split window, and trips on merchant names. It loses over a third of the reward.

## Quickstart

```bash
pip install -e ".[dev]"
pytest                                   # a few seconds
python -m fraudrl show --seed 7          # one dataset row
python -m fraudrl build --train 2000 --validation 200 --test 300 --out data
python -m fraudrl baselines --n 1000
```

Rows have chat `messages` (system policy + user case), `answer` (the reference decision and flags),
`ground_truth` (the same answer as a JSON string) and `meta` (seed, difficulty, injected patterns,
decoys). Splits come from disjoint seed ranges, and the same seed always gives the same case.

```python
from fraudrl import score
reward = score(completion_text, row["answer"])   # float in [0, 1]
```

Evaluate any OpenAI-compatible endpoint:

```bash
python scripts/eval_openai_compatible.py --data data/test.jsonl --model <model> --limit 100
```

## Plan

1. **Environment, grader, baselines and tests**: done (this commit).
2. **Base-model evaluation** on the held-out test split: Muse Glimmer 30B via Fireworks Serverless
   Training's sampler, plus one large model as a ceiling.
3. **A short RL run**: GRPO with LoRA on Fireworks Serverless Training (Muse Glimmer 30B), with 8
   completions per prompt and about 30–50 steps. It uses the cookbook's serverless RL loop, with this
   repository's grader as the reward.
4. **Before/after evaluation** on the same test split: overall reward, results by difficulty and by
   flag, how often fraud is approved, and how often clean cases are flagged.
5. **Competition entry**: the same environment registered with
   [Halo](https://github.com/whitecircle/halo) for an async GRPO run on a partner model during the
   competition (Dec 1–10).

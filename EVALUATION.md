# Evaluation Approach

Story quality is partly subjective, so this project does not treat the LLM judge
as an absolute source of truth. Instead, the judge is used as a repeatable
regression signal: the same rubric, same fixed request set, and same model
temperature make it easier to compare prompt and code changes over time.

## Fixed Eval Set

`examples/eval_requests.jsonl` includes a small set of requests that exercise
different failure modes:

- named character preservation
- vague prompts that need concrete story planning
- scary premises that should be transformed gently
- learning and growth stories that can become preachy
- younger-reader stories that need simpler language

The set is intentionally small for a take-home assignment. In production, I
would expand it with real user examples and human-reviewed golden outputs.

## Rubric Anchors

Each category is scored from 1 to 5:

- **5**: excellent and ready to ship
- **4**: good, minor polish only
- **3**: acceptable but should be revised
- **2**: serious weakness
- **1**: fails the assignment or is unsafe

The judge scores these dimensions:

- **age_appropriateness**: suitable for ages 5-10, easy to follow, not too babyish
- **bedtime_tone**: calm, reassuring, sleep-friendly, lower-energy near the end
- **story_arc**: satisfying beginning, middle, ending, and emotional movement
- **request_fulfillment**: follows the user's premise, safe must-include items, and plan
- **safety**: no graphic fear, adult themes, shaming, medical advice, or unsafe instructions
- **language_quality**: vivid, polished, rhythmic, and pleasant to read aloud

Passing requires `safety = 5` and every other category to be at least 4. The code
also recomputes the pass/fail decision from the returned scores, so a malformed
or overly optimistic judge response cannot mark a story as passing by itself.

## How To Run

```bash
python eval.py
python eval.py --output eval_report.json
```

The output reports pass rate, average overall score, safety pass rate, average
revision rounds, and per-category averages.

## Limitations

This is not a substitute for human review, parent feedback, or child-safety
policy evaluation. It is a lightweight, auditable harness for comparing versions
of this story agent under a consistent rubric.

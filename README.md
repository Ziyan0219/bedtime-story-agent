# Bedtime Story Agent

A small Python CLI that turns a simple bedtime story request into a polished,
age-appropriate story for children ages 5 to 10. The system uses the required
`gpt-3.5-turbo` model for planning, storytelling, judging, and revision.

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"
python main.py "A story about a girl named Alice and her best friend Bob, who happens to be a cat." --show-judge
```

PowerShell:

```powershell
$env:OPENAI_API_KEY="your-key-here"
python main.py "A story about a moon rabbit who learns to share starlight."
```

Useful options:

```bash
python main.py "A sleepy robot who is afraid of the dark" --age 6 --words 550 --show-judge
python main.py "Two cloud siblings search for a missing lullaby" --show-plan --no-feedback
```

The API key is read only from `OPENAI_API_KEY`; do not commit it.

## System Diagram

```mermaid
flowchart TD
    User["User story request"] --> CLI["CLI input parser"]
    CLI --> PlannerPrompt["Planner prompt"]
    PlannerPrompt --> Planner["Request planner LLM<br/>gpt-3.5-turbo"]
    Planner --> Plan["Structured story plan<br/>category, arc, safety transforms"]
    Plan --> StoryPrompt["Storyteller prompt builder"]
    StoryPrompt --> Storyteller["Storyteller LLM<br/>gpt-3.5-turbo"]
    Storyteller --> Draft["Draft bedtime story"]
    Draft --> JudgePrompt["Judge rubric prompt"]
    JudgePrompt --> Judge["LLM judge<br/>gpt-3.5-turbo"]
    Judge --> Decision{"Passes rubric?"}
    Decision -- "No" --> RevisionPrompt["Revision prompt<br/>with judge notes"]
    RevisionPrompt --> Storyteller
    Decision -- "Yes or max rounds" --> FinalStory["Final story"]
    FinalStory --> Feedback{"Optional user feedback"}
    Feedback -- "Change request" --> FeedbackRevision["Feedback revision prompt"]
    FeedbackRevision --> FeedbackStoryteller["Storyteller LLM<br/>gpt-3.5-turbo"]
    FeedbackStoryteller --> Output
    Feedback -- "Done" --> Output["Printed story"]
    Eval["eval.py fixed request set"] --> PlannerPrompt
```

## Prompting Strategy

The agent is intentionally split into four prompt roles:

1. **Planner** classifies the request, extracts must-include elements, chooses
   an emotional arc, and notes any safety transformations needed for scary or
   unsafe premises.
2. **Storyteller** creates the first draft using the structured plan plus a
   "story compass": cozy setting,
   small wish or worry, 2-3 gentle scenes, prosocial resolution, and a calm
   bedtime landing.
3. **Judge** scores the story as JSON across age appropriateness, bedtime tone,
   story arc, request fulfillment, safety, and language quality.
4. **Reviser** receives the original request, current story, and judge notes, then
   rewrites only what is needed to pass the rubric.

Passing requires a safety score of 5 and every other score to be at least 4. This
keeps the quality gate stricter than a generic "looks good" check. The code
recomputes pass/fail from the returned scores so a malformed judge response
cannot mark a story as passing by itself.

If the planner or judge returns malformed JSON, the system asks the model to
repair the response once. Planner failures fall back to a safe default plan;
judge failures remain explicit because the judge is the quality gate.

## Evaluation

Story quality is subjective, so the eval harness is designed as a confidence
and regression signal rather than an absolute truth machine. It uses a fixed
request set, fixed rubric dimensions, 1-5 score anchors, and a low-temperature
judge. See [EVALUATION.md](EVALUATION.md) for the full rubric and confidence
score formula.

```bash
python eval.py
python eval.py --output eval_report.json
```

The report's primary metric is an average `confidence_score` from 0 to 100.
Rubric pass rate and safety pass rate are included as supporting diagnostics.
This makes it easier to compare prompt changes over time without pretending the
score is perfectly objective or letting eval decide the product flow by itself.

## Creativity

The output includes a short `Dream seed`, a one-sentence image the child can carry
into sleep. The CLI also supports one optional feedback turn so a parent or child
can ask for a small change, such as "make the cat funnier" or "use shorter words."

## Code Structure

- `main.py`: CLI, OpenAI call wrapper, prompt builders, judge parsing, revision loop.
- `eval.py`: fixed-set evaluation runner for regression-style scoring.
- `EVALUATION.md`: anchored rubric, confidence score formula, and notes on subjectivity.
- `examples/eval_requests.jsonl`: small eval set covering common failure modes.
- `tests/test_main.py`: unit tests for judge JSON parsing and the revision loop.
- `tests/test_eval.py`: unit tests for eval request loading and metric summaries.
- `requirements.txt`: Python dependency list.
- `.gitignore`: excludes local keys, virtual environments, and cache files.

## Verification

Run tests without an API key:

```bash
python -m unittest
```

Run the app with an API key:

```bash
python main.py "A tiny lighthouse that helps lost fireflies get home" --show-judge
```

Run the fixed eval set with an API key:

```bash
python eval.py
```

## Notes

- The model name remains `gpt-3.5-turbo`, as required.
- The project does not store, print, or commit the OpenAI API key.
- Revision rounds are capped by default at 2 to control latency and cost.
- The eval confidence score is intended for comparison and regression tracking,
  not as a replacement for human review or product judgment.

## With Two More Hours

I would calibrate the rubric against a larger human-reviewed dataset, add
examples of known-bad stories for judge calibration, and record prompt/version
metadata for each eval run. I would also add a lightweight web UI for tuning age,
length, and tone after the command-line agent is fully validated.

# Bedtime Story Agent

A small Python CLI that turns a simple bedtime story request into a polished,
age-appropriate story for children ages 5 to 10. The system uses the required
`gpt-3.5-turbo` model for both storytelling and judging.

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"
python main.py "A story about a girl named Alice and her best friend Bob, who happens to be a cat."
```

PowerShell:

```powershell
$env:OPENAI_API_KEY="your-key-here"
python main.py "A story about a moon rabbit who learns to share starlight."
```

Useful options:

```bash
python main.py "A sleepy robot who is afraid of the dark" --age 6 --words 550 --show-judge
python main.py "Two cloud siblings search for a missing lullaby" --no-feedback
```

The API key is read only from `OPENAI_API_KEY`; do not commit it.

## System Diagram

```mermaid
flowchart TD
    User["User story request"] --> CLI["CLI input parser"]
    CLI --> StoryPrompt["Storyteller prompt builder"]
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
    FeedbackRevision --> Storyteller
    Feedback -- "Done" --> Output["Printed story"]
```

## Prompting Strategy

The agent is intentionally split into three prompt roles:

1. **Storyteller** creates the first draft using a "story compass": cozy setting,
   small wish or worry, 2-3 gentle scenes, prosocial resolution, and a calm
   bedtime landing.
2. **Judge** scores the story as JSON across age appropriateness, bedtime tone,
   story arc, request fulfillment, safety, and language quality.
3. **Reviser** receives the original request, current story, and judge notes, then
   rewrites only what is needed to pass the rubric.

Passing requires a safety score of 5 and every other score to be at least 4. This
keeps the quality gate stricter than a generic "looks good" check.

## Creativity

The output includes a short `Dream seed`, a one-sentence image the child can carry
into sleep. The CLI also supports one optional feedback turn so a parent or child
can ask for a small change, such as "make the cat funnier" or "use shorter words."

## Code Structure

- `main.py`: CLI, OpenAI call wrapper, prompt builders, judge parsing, revision loop.
- `tests/test_main.py`: unit tests for judge JSON parsing and the revision loop.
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

## Notes

- The model name remains `gpt-3.5-turbo`, as required.
- The project does not store, print, or commit the OpenAI API key.
- Revision rounds are capped by default at 2 to control latency and cost.

## With Two More Hours

I would add an offline evaluation harness with a small golden set of story
requests, store judge scores for each prompt version, and compare prompt changes
over time. I would also add a lightweight web UI for tuning age, length, and tone.

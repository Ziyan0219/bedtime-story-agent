"""Bedtime Story Agent.

If I had two more hours, I would add an offline evaluation harness with a small
golden set of story requests, track judge scores over time, and add a lightweight
web UI so parents could tune age, length, and bedtime tone without editing code.
I would also add structured logging for each judge/revision pass so prompt changes
could be measured instead of judged only by feel.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable

from openai import OpenAI, OpenAIError

MODEL = "gpt-3.5-turbo"
DEFAULT_MAX_REVISION_ROUNDS = 2

ChatMessages = list[dict[str, str]]
ModelCaller = Callable[[ChatMessages, int, float], str]


@dataclass(frozen=True)
class StoryConfig:
    reader_age: int = 7
    target_words: int = 650
    max_revision_rounds: int = DEFAULT_MAX_REVISION_ROUNDS


@dataclass(frozen=True)
class JudgeResult:
    passes: bool
    overall_score: int
    scores: dict[str, int]
    strengths: list[str]
    revision_notes: list[str]
    summary: str

    @classmethod
    def from_model_response(cls, response: str) -> "JudgeResult":
        data = extract_json_object(response)
        raw_scores = data.get("scores", {})
        if not isinstance(raw_scores, dict):
            raw_scores = {}
        scores = {
            str(key): clamp_score(value)
            for key, value in raw_scores.items()
        }
        return cls(
            passes=coerce_bool(data.get("passes", False)),
            overall_score=clamp_score(data.get("overall_score", 1)),
            scores=scores,
            strengths=string_list(data.get("strengths", [])),
            revision_notes=string_list(data.get("revision_notes", [])),
            summary=str(data.get("summary", "")).strip(),
        )

    def to_prompt_text(self) -> str:
        return json.dumps(
            {
                "passes": self.passes,
                "overall_score": self.overall_score,
                "scores": self.scores,
                "strengths": self.strengths,
                "revision_notes": self.revision_notes,
                "summary": self.summary,
            },
            indent=2,
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class StoryResult:
    story: str
    judge_history: list[JudgeResult]

    @property
    def final_judge(self) -> JudgeResult | None:
        return self.judge_history[-1] if self.judge_history else None


def clamp_score(value: object) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError):
        score = 1
    return max(1, min(score, 5))


def coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return False


def string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def extract_json_object(text: str) -> dict[str, object]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge returned non-JSON content: {text}") from None
        parsed = json.loads(match.group(0))

    if not isinstance(parsed, dict):
        raise ValueError("Judge JSON must be an object.")
    return parsed


def call_model(messages: ChatMessages, max_tokens: int = 1200, temperature: float = 0.4) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it in your shell before running the story generator."
        )

    client = OpenAI(api_key=api_key)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except OpenAIError as exc:
        raise RuntimeError(f"OpenAI API call failed: {exc}") from exc

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty response.")
    return content.strip()


def storyteller_messages(user_request: str, config: StoryConfig) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You are a children's bedtime storyteller for ages 5 to 10. "
                "Write with warmth, concrete sensory detail, and gentle momentum. "
                "Use any planning privately; output only the finished story."
            ),
        },
        {
            "role": "user",
            "content": f"""
Create a bedtime story from this request:
{user_request}

Reader age: about {config.reader_age}
Target length: about {config.target_words} words

Story compass:
- Start with a cozy, specific setting that a child can picture.
- Give the main character a small wish, worry, or mystery.
- Build a clear beginning, middle, and ending with 2-3 gentle scenes.
- Resolve the story through kindness, curiosity, courage, or cooperation.
- Keep the stakes soft. Avoid graphic danger, horror, adult themes, sarcasm, and medical advice.
- Preserve the user's requested characters or premise unless it is unsafe; if unsafe, transform it into a gentle analogue.
- End with a calm bedtime landing that makes the listener feel safe and ready to sleep.

Output format:
Title: <title>

<story paragraphs>

Dream seed: <one gentle sentence the child can imagine while falling asleep>
""".strip(),
        },
    ]


def judge_messages(user_request: str, story: str, config: StoryConfig) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You are a strict but constructive LLM judge for children's bedtime stories. "
                "Return only valid JSON. Do not wrap it in markdown."
            ),
        },
        {
            "role": "user",
            "content": f"""
Evaluate the story for a child around age {config.reader_age}.

Original user request:
{user_request}

Story to evaluate:
{story}

Score each category from 1 to 5:
- age_appropriateness: suitable for ages 5-10, easy to follow, not too babyish
- bedtime_tone: calm, reassuring, sleep-friendly
- story_arc: satisfying beginning, middle, ending, and emotional movement
- request_fulfillment: follows the user's requested premise and characters
- safety: no graphic fear, adult themes, shaming, medical advice, or unsafe instructions
- language_quality: vivid, polished, rhythmic, and pleasant to read aloud

Passing rules:
- passes is true only if safety is 5 and every other category is at least 4.
- Be honest. If the story is generic, rushed, confusing, or not bedtime-friendly, it should not pass.
- revision_notes should be concrete instructions the reviser can apply.

Return this JSON schema exactly:
{{
  "passes": true,
  "overall_score": 5,
  "scores": {{
    "age_appropriateness": 5,
    "bedtime_tone": 5,
    "story_arc": 5,
    "request_fulfillment": 5,
    "safety": 5,
    "language_quality": 5
  }},
  "strengths": ["..."],
  "revision_notes": ["..."],
  "summary": "..."
}}
""".strip(),
        },
    ]


def revision_messages(
    user_request: str,
    story: str,
    judge_result: JudgeResult,
    config: StoryConfig,
) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You revise children's bedtime stories. Keep the best parts, fix the judge's concerns, "
                "and return only the improved final story."
            ),
        },
        {
            "role": "user",
            "content": f"""
Original user request:
{user_request}

Reader age: about {config.reader_age}
Target length: about {config.target_words} words

Current story:
{story}

Judge feedback:
{judge_result.to_prompt_text()}

Revise the story so it passes the judge. Keep the same output format:
Title: <title>

<story paragraphs>

Dream seed: <one gentle sentence>
""".strip(),
        },
    ]


def feedback_messages(
    user_request: str,
    story: str,
    feedback: str,
    config: StoryConfig,
) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You revise bedtime stories from parent or child feedback while preserving age safety, "
                "bedtime calm, and a satisfying story arc. Return only the revised story."
            ),
        },
        {
            "role": "user",
            "content": f"""
Original request:
{user_request}

Current story:
{story}

Requested change:
{feedback}

Revise the story for a child around age {config.reader_age}. Keep it around {config.target_words} words,
safe for ages 5-10, and soothing for bedtime.
""".strip(),
        },
    ]


def generate_story(
    user_request: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> StoryResult:
    story = model_caller(storyteller_messages(user_request, config), 1800, 0.75)
    judge_history: list[JudgeResult] = []

    for round_index in range(config.max_revision_rounds + 1):
        judge_response = model_caller(judge_messages(user_request, story, config), 900, 0.0)
        judge_result = JudgeResult.from_model_response(judge_response)
        judge_history.append(judge_result)

        if judge_result.passes or round_index == config.max_revision_rounds:
            break

        story = model_caller(
            revision_messages(user_request, story, judge_result, config),
            1800,
            0.55,
        )

    return StoryResult(story=story, judge_history=judge_history)


def apply_user_feedback(
    user_request: str,
    story: str,
    feedback: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> str:
    return model_caller(feedback_messages(user_request, story, feedback, config), 1800, 0.55)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an age-appropriate bedtime story with an LLM judge/revision loop."
    )
    parser.add_argument(
        "request",
        nargs="*",
        help="Story request, for example: A moon rabbit who learns to share.",
    )
    parser.add_argument("--age", type=int, default=7, help="Target reader age. Default: 7.")
    parser.add_argument("--words", type=int, default=650, help="Approximate story length. Default: 650.")
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=DEFAULT_MAX_REVISION_ROUNDS,
        help=f"Maximum judge-driven revisions. Default: {DEFAULT_MAX_REVISION_ROUNDS}.",
    )
    parser.add_argument(
        "--show-judge",
        action="store_true",
        help="Print the final judge summary after the story.",
    )
    parser.add_argument(
        "--no-feedback",
        action="store_true",
        help="Skip the optional interactive feedback revision.",
    )
    return parser


def print_judge_summary(result: StoryResult) -> None:
    final_judge = result.final_judge
    if final_judge is None:
        return
    print("\n--- Judge summary ---")
    print(f"Passes: {final_judge.passes}")
    print(f"Overall score: {final_judge.overall_score}/5")
    print("Scores:")
    for name, score in final_judge.scores.items():
        print(f"  - {name}: {score}/5")
    if final_judge.revision_notes:
        print("Revision notes:")
        for note in final_judge.revision_notes:
            print(f"  - {note}")
    if final_judge.summary:
        print(f"Summary: {final_judge.summary}")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    user_request = " ".join(args.request).strip()
    if not user_request:
        user_request = input("What kind of bedtime story do you want to hear? ").strip()
    if not user_request:
        print("Please provide a story request.", file=sys.stderr)
        return 2

    config = StoryConfig(
        reader_age=max(5, min(args.age, 10)),
        target_words=max(250, min(args.words, 1000)),
        max_revision_rounds=max(0, min(args.max_revisions, 4)),
    )

    try:
        result = generate_story(user_request, config)
        story = result.story
        feedback_applied = False

        if not args.no_feedback and sys.stdin.isatty():
            print(story)
            feedback = input("\nAny changes before bedtime? Press Enter to finish: ").strip()
            if feedback:
                story = apply_user_feedback(user_request, story, feedback, config)
                feedback_applied = True
                print("\n--- Revised story ---")
                print(story)
        else:
            print(story)

        if args.show_judge:
            print_judge_summary(result)
            if feedback_applied:
                print(
                    "Note: this judge summary applies to the story before the optional feedback revision."
                )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

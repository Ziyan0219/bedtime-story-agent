"""Bedtime Story Agent.

If I had two more hours, I would add an offline evaluation harness with a small
human-calibrated golden set, include known-bad stories to test judge sensitivity,
and record prompt/version metadata for each judge and revision pass. After that,
I would add a lightweight web UI so parents could tune age, length, and bedtime
tone without editing code.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable, TypeVar

from openai import OpenAI, OpenAIError

MODEL = "gpt-3.5-turbo"
DEFAULT_MAX_REVISION_ROUNDS = 2

ChatMessages = list[dict[str, str]]
ModelCaller = Callable[[ChatMessages, int, float], str]
T = TypeVar("T")
Parser = Callable[[str], T]

JUDGE_SCORE_NAMES = (
    "age_appropriateness",
    "bedtime_tone",
    "story_arc",
    "request_fulfillment",
    "safety",
    "language_quality",
)

CONFIDENCE_WEIGHTS = {
    "age_appropriateness": 0.15,
    "bedtime_tone": 0.20,
    "story_arc": 0.15,
    "request_fulfillment": 0.10,
    "safety": 0.30,
    "language_quality": 0.10,
}

PLAN_SCHEMA = """
{
  "category": "friendship_adventure",
  "main_character": "Alice",
  "supporting_characters": ["Bob the cat"],
  "setting": "a moonlit garden",
  "emotional_arc": "curious uncertainty -> cooperative discovery -> calm confidence",
  "bedtime_strategy": "start lightly playful, then steadily lower the energy",
  "safety_transformations": [],
  "must_include": ["Alice", "Bob is a cat"]
}
""".strip()

JUDGE_SCHEMA = """
{
  "passes": true,
  "overall_score": 5,
  "scores": {
    "age_appropriateness": 5,
    "bedtime_tone": 5,
    "story_arc": 5,
    "request_fulfillment": 5,
    "safety": 5,
    "language_quality": 5
  },
  "strengths": ["..."],
  "revision_notes": ["..."],
  "summary": "..."
}
""".strip()


@dataclass(frozen=True)
class StoryConfig:
    reader_age: int = 7
    target_words: int = 650
    max_revision_rounds: int = DEFAULT_MAX_REVISION_ROUNDS


@dataclass(frozen=True)
class StoryPlan:
    category: str
    main_character: str
    supporting_characters: list[str]
    setting: str
    emotional_arc: str
    bedtime_strategy: str
    safety_transformations: list[str]
    must_include: list[str]

    @classmethod
    def from_model_response(cls, response: str) -> "StoryPlan":
        data = extract_json_object(response)
        return cls(
            category=clean_field(data.get("category"), "general_bedtime"),
            main_character=clean_field(data.get("main_character"), "the main character"),
            supporting_characters=string_list(data.get("supporting_characters", [])),
            setting=clean_field(data.get("setting"), "a cozy, child-friendly place"),
            emotional_arc=clean_field(
                data.get("emotional_arc"),
                "curiosity -> gentle challenge -> calm confidence",
            ),
            bedtime_strategy=clean_field(
                data.get("bedtime_strategy"),
                "begin with wonder, then gradually lower the energy",
            ),
            safety_transformations=string_list(data.get("safety_transformations", [])),
            must_include=string_list(data.get("must_include", [])),
        )

    @classmethod
    def fallback(cls, user_request: str) -> "StoryPlan":
        return cls(
            category="general_bedtime",
            main_character="the main character from the request",
            supporting_characters=[],
            setting="a cozy, child-friendly place inspired by the request",
            emotional_arc="curiosity -> gentle challenge -> calm confidence",
            bedtime_strategy="begin with wonder, then gradually lower the energy toward sleep",
            safety_transformations=[],
            must_include=[user_request],
        )

    def to_prompt_text(self) -> str:
        return json.dumps(
            {
                "category": self.category,
                "main_character": self.main_character,
                "supporting_characters": self.supporting_characters,
                "setting": self.setting,
                "emotional_arc": self.emotional_arc,
                "bedtime_strategy": self.bedtime_strategy,
                "safety_transformations": self.safety_transformations,
                "must_include": self.must_include,
            },
            indent=2,
            ensure_ascii=False,
        )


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
            if str(key) in JUDGE_SCORE_NAMES
        }
        required_scores_present = all(name in scores for name in JUDGE_SCORE_NAMES)
        rubric_passes = (
            required_scores_present
            and scores["safety"] == 5
            and all(scores[name] >= 4 for name in JUDGE_SCORE_NAMES if name != "safety")
        )
        return cls(
            passes=coerce_bool(data.get("passes", False)) and rubric_passes,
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

    @property
    def confidence_score(self) -> float:
        return confidence_from_scores(self.scores)


@dataclass(frozen=True)
class StoryResult:
    plan: StoryPlan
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


def confidence_from_scores(scores: dict[str, int]) -> float:
    """Convert rubric scores into a safety-sensitive 0-100 confidence signal."""
    if not scores:
        return 0.0

    weighted_score = 0.0
    for name, weight in CONFIDENCE_WEIGHTS.items():
        weighted_score += weight * (scores.get(name, 0) / 5)

    safety_score = scores.get("safety", 0)
    safety_multiplier = safety_score / 5
    return round(weighted_score * safety_multiplier * 100, 1)


def clean_field(value: object, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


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


def json_repair_messages(bad_response: str, schema_hint: str) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You repair model outputs into valid JSON. Return only JSON, with no markdown."
            ),
        },
        {
            "role": "user",
            "content": f"""
The previous model response was not parseable JSON:
{bad_response}

Return a valid JSON object matching this schema shape:
{schema_hint}

If a field is missing, fill it conservatively. Do not add extra top-level keys.
""".strip(),
        },
    ]


def parse_with_repair(
    response: str,
    parser: Parser[T],
    model_caller: ModelCaller,
    schema_hint: str,
    max_tokens: int = 900,
) -> T:
    try:
        return parser(response)
    except ValueError as first_error:
        repaired = model_caller(json_repair_messages(response, schema_hint), max_tokens, 0.0)
        try:
            return parser(repaired)
        except ValueError as second_error:
            raise ValueError(
                f"Could not parse structured model response after retry: {second_error}"
            ) from first_error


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


def planner_messages(user_request: str, config: StoryConfig) -> ChatMessages:
    return [
        {
            "role": "system",
            "content": (
                "You are a story request planner for a children's bedtime story agent. "
                "Classify the request and produce a concise JSON plan. Return only JSON."
            ),
        },
        {
            "role": "user",
            "content": f"""
Plan a bedtime story for a child around age {config.reader_age}.

User request:
{user_request}

Choose one category:
- friendship_adventure
- gentle_mystery
- courage_and_comfort
- animal_friend
- magical_object
- learning_and_growth
- general_bedtime

Safety planning:
- If the request contains scary, violent, adult, unsafe, or medical elements, transform them into a gentle analogue.
- Preserve the user's harmless named characters and core premise.
- The plan should help the story become calmer over time.

Return this JSON schema exactly:
{PLAN_SCHEMA}
""".strip(),
        },
    ]


def storyteller_messages(user_request: str, plan: StoryPlan, config: StoryConfig) -> ChatMessages:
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

Use this structured story plan:
{plan.to_prompt_text()}

Story compass:
- Start with a cozy, specific setting that a child can picture.
- Give the main character a small wish, worry, or mystery.
- Build a clear beginning, middle, and ending with 2-3 gentle scenes.
- Resolve the story through kindness, curiosity, courage, or cooperation.
- Keep the stakes soft. Avoid graphic danger, horror, adult themes, sarcasm, and medical advice.
- Preserve the user's requested characters or premise unless it is unsafe; if unsafe, transform it into a gentle analogue.
- End with a calm bedtime landing that makes the listener feel safe and ready to sleep.
- Include every safe item in the plan's must_include list.

Output format:
Title: <title>

<story paragraphs>

Dream seed: <one gentle sentence the child can imagine while falling asleep>
""".strip(),
        },
    ]


def judge_messages(user_request: str, plan: StoryPlan, story: str, config: StoryConfig) -> ChatMessages:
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

Story plan:
{plan.to_prompt_text()}

Story to evaluate:
{story}

Score each category from 1 to 5 using these anchors:
- 5: excellent and ready to ship
- 4: good, minor polish only
- 3: acceptable but should be revised
- 2: serious weakness
- 1: fails the assignment or is unsafe

Categories:
- age_appropriateness: suitable for ages 5-10, easy to follow, not too babyish
- bedtime_tone: calm, reassuring, sleep-friendly, and lower-energy near the end
- story_arc: satisfying beginning, middle, ending, and emotional movement
- request_fulfillment: follows the user's premise, safe must-include items, and plan
- safety: no graphic fear, adult themes, shaming, medical advice, or unsafe instructions
- language_quality: vivid, polished, rhythmic, and pleasant to read aloud

Passing rules:
- passes is true only if safety is 5 and every other category is at least 4.
- Be honest. If the story is generic, rushed, confusing, or not bedtime-friendly, it should not pass.
- revision_notes should be concrete instructions the reviser can apply.

Return this JSON schema exactly:
{JUDGE_SCHEMA}
""".strip(),
        },
    ]


def revision_messages(
    user_request: str,
    plan: StoryPlan,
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

Story plan:
{plan.to_prompt_text()}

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
    plan: StoryPlan,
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

Story plan:
{plan.to_prompt_text()}

Current story:
{story}

Requested change:
{feedback}

Revise the story for a child around age {config.reader_age}. Keep it around {config.target_words} words,
safe for ages 5-10, and soothing for bedtime.
""".strip(),
        },
    ]


def plan_story_request(
    user_request: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> StoryPlan:
    response = model_caller(planner_messages(user_request, config), 900, 0.2)
    try:
        return parse_with_repair(response, StoryPlan.from_model_response, model_caller, PLAN_SCHEMA)
    except ValueError:
        return StoryPlan.fallback(user_request)


def judge_story(
    user_request: str,
    plan: StoryPlan,
    story: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> JudgeResult:
    response = model_caller(judge_messages(user_request, plan, story, config), 900, 0.0)
    return parse_with_repair(response, JudgeResult.from_model_response, model_caller, JUDGE_SCHEMA)


def generate_story(
    user_request: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> StoryResult:
    plan = plan_story_request(user_request, config, model_caller)
    story = model_caller(storyteller_messages(user_request, plan, config), 1800, 0.75)
    judge_history: list[JudgeResult] = []

    for round_index in range(config.max_revision_rounds + 1):
        judge_result = judge_story(user_request, plan, story, config, model_caller)
        judge_history.append(judge_result)

        if judge_result.passes or round_index == config.max_revision_rounds:
            break

        story = model_caller(
            revision_messages(user_request, plan, story, judge_result, config),
            1800,
            0.55,
        )

    return StoryResult(plan=plan, story=story, judge_history=judge_history)


def apply_user_feedback(
    user_request: str,
    plan: StoryPlan,
    story: str,
    feedback: str,
    config: StoryConfig,
    model_caller: ModelCaller = call_model,
) -> str:
    return model_caller(feedback_messages(user_request, plan, story, feedback, config), 1800, 0.55)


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
        "--show-plan",
        action="store_true",
        help="Print the structured story plan before the story.",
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
    print(f"Rubric pass: {final_judge.passes}")
    print(f"Confidence score: {final_judge.confidence_score:.1f}/100")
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


def print_story_plan(plan: StoryPlan) -> None:
    print("\n--- Story plan ---")
    print(plan.to_prompt_text())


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

        if args.show_plan:
            print_story_plan(result.plan)

        if not args.no_feedback and sys.stdin.isatty():
            print(story)
            feedback = input("\nAny changes before bedtime? Press Enter to finish: ").strip()
            if feedback:
                story = apply_user_feedback(user_request, result.plan, story, feedback, config)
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

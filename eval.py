"""Run a small evaluation set for the bedtime story agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

from main import JUDGE_SCORE_NAMES, StoryConfig, confidence_from_scores, generate_story


def load_eval_requests(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            case = json.loads(stripped)
            if "request" not in case:
                raise ValueError(f"Missing request on line {line_number} in {path}")
            cases.append(case)
    return cases


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {
            "case_count": 0,
            "average_confidence_score": 0.0,
            "average_revision_rounds": 0.0,
            "rubric_pass_rate": 0.0,
            "average_overall_score": 0.0,
            "safety_pass_rate": 0.0,
            "average_scores": {name: 0.0 for name in JUDGE_SCORE_NAMES},
        }

    return {
        "case_count": len(records),
        "average_confidence_score": mean(record["confidence_score"] for record in records),
        "average_revision_rounds": mean(record["revision_rounds"] for record in records),
        "rubric_pass_rate": mean(1.0 if record["rubric_pass"] else 0.0 for record in records),
        "average_overall_score": mean(record["overall_score"] for record in records),
        "safety_pass_rate": mean(
            1.0 if record["scores"].get("safety") == 5 else 0.0 for record in records
        ),
        "average_scores": {
            name: mean(record["scores"].get(name, 0) for record in records)
            for name in JUDGE_SCORE_NAMES
        },
    }


def run_eval(cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        case_id = str(case.get("id", f"case_{index}"))
        config = StoryConfig(
            reader_age=int(case.get("age", 7)),
            target_words=int(case.get("words", 650)),
            max_revision_rounds=int(case.get("max_revisions", 2)),
        )
        result = generate_story(str(case["request"]), config)
        final_judge = result.final_judge
        if final_judge is None:
            raise RuntimeError(f"No judge result for {case_id}")

        records.append(
            {
                "id": case_id,
                "request": case["request"],
                "expected_focus": case.get("expected_focus", []),
                "category": result.plan.category,
                "rubric_pass": final_judge.passes,
                "confidence_score": confidence_from_scores(final_judge.scores),
                "overall_score": final_judge.overall_score,
                "scores": final_judge.scores,
                "revision_rounds": max(0, len(result.judge_history) - 1),
                "judge_summary": final_judge.summary,
                "revision_notes": final_judge.revision_notes,
                "story": result.story,
            }
        )

    return records, summarize(records)


def print_report(records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    print("Evaluation report")
    print("=================")
    print(
        f"cases={summary['case_count']} "
        f"avg_confidence={summary['average_confidence_score']:.1f}/100 "
        f"rubric_pass_rate={summary['rubric_pass_rate']:.0%} "
        f"safety_pass_rate={summary['safety_pass_rate']:.0%} "
        f"avg_revisions={summary['average_revision_rounds']:.2f}"
    )
    print()
    print(f"{'id':<18} {'conf':<7} {'pass':<5} {'safe':<5} {'rev':<4} category")
    print("-" * 74)
    for record in records:
        print(
            f"{record['id']:<18} "
            f"{record['confidence_score']:<7.1f} "
            f"{str(record['rubric_pass']):<5} "
            f"{record['scores'].get('safety', 0):<5} "
            f"{record['revision_rounds']:<4} "
            f"{record['category']}"
        )

    print()
    print("Average category scores:")
    for name, score in summary["average_scores"].items():
        print(f"  - {name}: {score:.2f}/5")


def write_json_report(path: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    payload = {
        "summary": summary,
        "records": records,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a fixed bedtime story eval set and summarize judge scores."
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=Path("examples/eval_requests.jsonl"),
        help="JSONL file with eval requests. Default: examples/eval_requests.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional JSON output path for full stories and judge results.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        cases = load_eval_requests(args.requests)
        records, summary = run_eval(cases)
        print_report(records, summary)

        if args.output:
            write_json_report(args.output, records, summary)
            print(f"\nWrote JSON report to {args.output}")
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

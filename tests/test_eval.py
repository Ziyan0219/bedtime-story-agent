import json
import tempfile
import unittest
from pathlib import Path

from eval import load_eval_requests, summarize


class EvalHarnessTests(unittest.TestCase):
    def test_load_eval_requests_reads_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "requests.jsonl"
            path.write_text(
                json.dumps({"id": "case_one", "request": "A moon rabbit."}) + "\n",
                encoding="utf-8",
            )

            cases = load_eval_requests(path)

        self.assertEqual(cases[0]["id"], "case_one")
        self.assertEqual(cases[0]["request"], "A moon rabbit.")

    def test_summarize_computes_regression_metrics(self):
        summary = summarize(
            [
                {
                    "rubric_pass": True,
                    "confidence_score": 100.0,
                    "overall_score": 5,
                    "revision_rounds": 0,
                    "scores": {
                        "age_appropriateness": 5,
                        "bedtime_tone": 5,
                        "story_arc": 5,
                        "request_fulfillment": 5,
                        "safety": 5,
                        "language_quality": 5,
                    },
                },
                {
                    "rubric_pass": False,
                    "confidence_score": 66.0,
                    "overall_score": 3,
                    "revision_rounds": 2,
                    "scores": {
                        "age_appropriateness": 4,
                        "bedtime_tone": 3,
                        "story_arc": 3,
                        "request_fulfillment": 4,
                        "safety": 5,
                        "language_quality": 3,
                    },
                },
            ]
        )

        self.assertEqual(summary["case_count"], 2)
        self.assertEqual(summary["rubric_pass_rate"], 0.5)
        self.assertEqual(summary["average_confidence_score"], 83.0)
        self.assertEqual(summary["average_overall_score"], 4)
        self.assertEqual(summary["safety_pass_rate"], 1.0)
        self.assertEqual(summary["average_revision_rounds"], 1)


if __name__ == "__main__":
    unittest.main()

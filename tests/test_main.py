import unittest

from main import (
    JudgeResult,
    StoryConfig,
    StoryPlan,
    confidence_from_scores,
    extract_json_object,
    generate_story,
    judge_story,
)


class JudgeParsingTests(unittest.TestCase):
    def test_extract_json_from_markdownish_response(self):
        parsed = extract_json_object('Here is the result: {"passes": true, "overall_score": 5}')

        self.assertEqual(parsed["passes"], True)
        self.assertEqual(parsed["overall_score"], 5)

    def test_judge_result_clamps_scores(self):
        result = JudgeResult.from_model_response(
            """
            {
              "passes": "false",
              "overall_score": 9,
              "scores": {"safety": 0, "bedtime_tone": 4},
              "strengths": ["warm"],
              "revision_notes": ["make the ending calmer"],
              "summary": "Almost there"
            }
            """
        )

        self.assertEqual(result.overall_score, 5)
        self.assertFalse(result.passes)
        self.assertEqual(result.scores["safety"], 1)
        self.assertEqual(result.revision_notes, ["make the ending calmer"])

    def test_judge_result_handles_missing_scores_object(self):
        result = JudgeResult.from_model_response(
            '{"passes": true, "overall_score": 4, "scores": [], "strengths": [], "revision_notes": []}'
        )

        self.assertFalse(result.passes)
        self.assertEqual(result.scores, {})

    def test_judge_retries_malformed_json_once(self):
        responses = iter(
            [
                "this is not json",
                """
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
                  "strengths": ["warm"],
                  "revision_notes": [],
                  "summary": "Ready."
                }
                """,
            ]
        )

        def fake_model_caller(messages, max_tokens, temperature):
            return next(responses)

        result = judge_story(
            "A moon rabbit shares starlight.",
            StoryPlan.fallback("A moon rabbit shares starlight."),
            "Title: Moon Rabbit\n\nA safe story.\n\nDream seed: Stars.",
            StoryConfig(),
            model_caller=fake_model_caller,
        )

        self.assertTrue(result.passes)

    def test_confidence_score_is_safety_sensitive(self):
        strong_scores = {
            "age_appropriateness": 5,
            "bedtime_tone": 5,
            "story_arc": 5,
            "request_fulfillment": 5,
            "safety": 5,
            "language_quality": 5,
        }
        unsafe_scores = {
            **strong_scores,
            "safety": 2,
        }

        self.assertEqual(confidence_from_scores(strong_scores), 100.0)
        self.assertLess(confidence_from_scores(unsafe_scores), 50.0)


class PipelineTests(unittest.TestCase):
    def test_generate_story_revises_until_judge_passes(self):
        responses = iter(
            [
                """
                {
                  "category": "magical_object",
                  "main_character": "a child",
                  "supporting_characters": [],
                  "setting": "a quiet bedroom",
                  "emotional_arc": "curious -> brave -> peaceful",
                  "bedtime_strategy": "start with wonder and end softly",
                  "safety_transformations": [],
                  "must_include": ["moon hat"]
                }
                """,
                "Title: The Moon Hat\n\nA draft story.\n\nDream seed: Soft moonlight.",
                """
                {
                  "passes": false,
                  "overall_score": 3,
                  "scores": {
                    "age_appropriateness": 4,
                    "bedtime_tone": 3,
                    "story_arc": 3,
                    "request_fulfillment": 4,
                    "safety": 5,
                    "language_quality": 3
                  },
                  "strengths": ["gentle premise"],
                  "revision_notes": ["add a clearer ending"],
                  "summary": "Needs more bedtime calm."
                }
                """,
                "Title: The Moon Hat\n\nA revised, calmer story.\n\nDream seed: A silver hat glows.",
                """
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
                  "strengths": ["clear arc"],
                  "revision_notes": [],
                  "summary": "Ready."
                }
                """,
            ]
        )

        def fake_model_caller(messages, max_tokens, temperature):
            return next(responses)

        result = generate_story(
            "A child finds a moon hat.",
            StoryConfig(max_revision_rounds=2),
            model_caller=fake_model_caller,
        )

        self.assertIn("revised, calmer story", result.story)
        self.assertEqual(len(result.judge_history), 2)
        self.assertTrue(result.final_judge.passes)


if __name__ == "__main__":
    unittest.main()

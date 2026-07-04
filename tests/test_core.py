from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from second_brain_ta.agent import SecondBrainTA, extract_inline_fields, parse_topic_part
from second_brain_ta.backends.hybrid import HybridBackend
from second_brain_ta.backends.llm import LLMBackend, LLMClient
from second_brain_ta.backends.rules import RuleBasedBackend
from second_brain_ta.core import (
    default_objectives_for_topic,
    evaluate_teaching,
    generate_course_artifact,
    grade_submission,
    load_objective_catalog,
    load_rubric,
    resolve_objectives,
)
from second_brain_ta.objective_cache import ObjectiveCache


ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.objective_catalog = load_objective_catalog(ROOT / "samples" / "learning_objectives.json")
        self.objectives = resolve_objectives(self.objective_catalog, "recursion")
        self.rubric = load_rubric(ROOT / "samples" / "rubric.json")
        self.rules_backend = RuleBasedBackend(self.objective_catalog)

    def test_teaching_evaluation_finds_covered_and_missing_objectives(self) -> None:
        result = evaluate_teaching(
            "Recursion needs a base case to stop. The recursive case handles a smaller subproblem.",
            self.objectives,
            topic="recursion",
        )
        self.assertGreaterEqual(result.mastery_score, 35)
        self.assertTrue(result.covered_objectives)
        self.assertTrue(result.targeted_questions)

    def test_grade_submission_returns_bounded_score(self) -> None:
        report = grade_submission(
            "The solution has a base case that stops recursion. Each recursive step uses a smaller input.",
            self.rubric,
        )
        self.assertGreaterEqual(report.earned, 0)
        self.assertLessEqual(report.earned, report.possible)
        self.assertTrue(report.feedback)

    def test_generate_course_artifact_includes_marking_scheme(self) -> None:
        artifact = generate_course_artifact("lab", "recursion", self.objectives)
        self.assertIn("Marking Scheme", artifact)
        self.assertIn("recursion", artifact.lower())

    def test_agent_routes_slack_style_command(self) -> None:
        agent = SecondBrainTA(self.objective_catalog, self.rubric, backend=self.rules_backend)
        response = agent.handle(
            "teach recursion :: A recursive function needs a base case and a recursive case."
        )
        self.assertIn("Mastery score", response)
        self.assertIn("Keyword rules", response)

    def test_agent_uses_topic_specific_objectives(self) -> None:
        agent = SecondBrainTA(self.objective_catalog, self.rubric, backend=self.rules_backend)
        response = agent.handle(
            "teach arrays :: An array stores elements in contiguous memory and supports constant-time index access."
        )
        self.assertIn("arrays", response.lower())
        self.assertNotIn("recursive solution needs a base case", response.lower())

    def test_unknown_topic_uses_discipline_templates(self) -> None:
        objectives = default_objectives_for_topic("chiaroscuro", discipline="arts")
        self.assertTrue(objectives)
        self.assertIn("technique", objectives[0].text.lower())

    def test_llm_coerces_text_coverage_labels(self) -> None:
        from second_brain_ta.backends.llm import _coerce_coverage, _teaching_evaluation_from_llm
        from second_brain_ta.models import LearningObjective

        self.assertEqual(_coerce_coverage("partial"), 0.6)
        self.assertEqual(_coerce_coverage("full"), 1.0)

        objectives = (
            LearningObjective(objective_id="1", text="Explain chiaroscuro.", keywords=("chiaroscuro",)),
        )
        result = _teaching_evaluation_from_llm(
            "chiaroscuro",
            objectives,
            {
                "mastery_score": 0,
                "strengths": ["Mentions contrast"],
                "targeted_questions": ["Can you give an example?"],
                "next_step": "Add a painting example.",
                "objectives": [
                    {
                        "id": "1",
                        "coverage": "partial",
                        "matched_evidence": "light-dark contrast",
                        "missing": ["example"],
                    }
                ],
            },
        )
        self.assertEqual(result.evaluator, "llm")
        self.assertGreaterEqual(result.mastery_score, 60)
        self.assertIn("light-dark contrast", result.covered_objectives[0].matched_keywords[0])

    def test_parse_topic_part_with_discipline_prefix(self) -> None:
        fields, topic = parse_topic_part("discipline=arts chiaroscuro")
        self.assertEqual(fields["discipline"], "arts")
        self.assertEqual(topic, "chiaroscuro")

        fields, body = extract_inline_fields(
            "discipline=arts; objectives=light, contrast; Caravaggio used dramatic contrast."
        )
        self.assertEqual(fields["discipline"], "arts")
        self.assertEqual(fields["objectives"], "light, contrast")
        self.assertIn("Caravaggio", body)

    def test_hybrid_uses_llm_for_unknown_topic_objectives(self) -> None:
        class FakeClient:
            def chat_json(self, system_prompt: str, user_prompt: str) -> dict:
                return {
                    "objectives": [
                        {
                            "id": "A1",
                            "text": "Describe how chiaroscuro creates depth in painting.",
                            "keywords": ["chiaroscuro", "depth", "contrast"],
                            "weight": 1.0,
                        }
                    ]
                }

        cache_path = ROOT / ".cache" / "test_objectives.json"
        if cache_path.exists():
            cache_path.unlink()
        backend = HybridBackend(
            rules_backend=self.rules_backend,
            llm_backend=LLMBackend(FakeClient()),  # type: ignore[arg-type]
            objective_cache=ObjectiveCache(cache_path),
        )
        objectives = backend.suggest_objectives("chiaroscuro", discipline="arts")
        self.assertIn("chiaroscuro", objectives[0].text.lower())
        cache_path.unlink(missing_ok=True)

    @patch.dict("os.environ", {"SECOND_BRAIN_EVAL_BACKEND": "rules"}, clear=False)
    def test_create_backend_falls_back_to_rules_without_api_key(self) -> None:
        from second_brain_ta.backends.hybrid import create_backend_from_environment

        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
            backend = create_backend_from_environment(self.objective_catalog)
        self.assertIsInstance(backend, RuleBasedBackend)


if __name__ == "__main__":
    unittest.main()

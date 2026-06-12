from __future__ import annotations

import unittest
from pathlib import Path

from second_brain_ta.agent import SecondBrainTA
from second_brain_ta.core import (
    evaluate_teaching,
    generate_course_artifact,
    grade_submission,
    load_learning_objectives,
    load_rubric,
)


ROOT = Path(__file__).resolve().parents[1]


class CoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.objectives = load_learning_objectives(ROOT / "samples" / "learning_objectives.json")
        self.rubric = load_rubric(ROOT / "samples" / "rubric.json")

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
        agent = SecondBrainTA(self.objectives, self.rubric)
        response = agent.handle(
            "teach recursion :: A recursive function needs a base case and a recursive case."
        )
        self.assertIn("Mastery score", response)


if __name__ == "__main__":
    unittest.main()

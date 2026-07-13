from __future__ import annotations

from ..core import (
    default_objectives_for_topic,
    evaluate_teaching,
    grade_submission,
    resolve_objectives,
)
from ..models import GradeReport, GradingContext, LearningObjective, RubricCriterion, TeachingEvaluation
from .base import EvaluationBackend


class RuleBasedBackend(EvaluationBackend):
    def __init__(
        self,
        objective_catalog: dict[str, tuple[LearningObjective, ...]],
    ) -> None:
        self.objective_catalog = objective_catalog

    def suggest_objectives(
        self,
        topic: str,
        discipline: str | None = None,
        explicit: tuple[LearningObjective, ...] | None = None,
    ) -> tuple[LearningObjective, ...]:
        if explicit:
            return explicit
        catalog_objectives = resolve_objectives(self.objective_catalog, topic)
        if self._is_catalog_hit(topic):
            return catalog_objectives
        return default_objectives_for_topic(topic, discipline=discipline)

    def evaluate_teaching(
        self,
        topic: str,
        explanation: str,
        objectives: tuple[LearningObjective, ...],
        discipline: str | None = None,
    ) -> TeachingEvaluation:
        result = evaluate_teaching(explanation, objectives, topic=topic)
        return TeachingEvaluation(
            topic=result.topic,
            mastery_score=result.mastery_score,
            covered_objectives=result.covered_objectives,
            missing_objectives=result.missing_objectives,
            strengths=result.strengths,
            targeted_questions=result.targeted_questions,
            next_step=result.next_step,
            evaluator="rules",
        )

    def grade_submission(
        self,
        submission: str,
        rubric: tuple[RubricCriterion, ...],
        topic: str | None = None,
        discipline: str | None = None,
        grading_context: GradingContext | None = None,
    ) -> GradeReport:
        report = grade_submission(submission, rubric, grading_context=grading_context)
        return GradeReport(
            earned=report.earned,
            possible=report.possible,
            percentage=report.percentage,
            confidence=report.confidence,
            criterion_grades=report.criterion_grades,
            feedback=report.feedback,
            revision_targets=report.revision_targets,
            evaluator="rules",
        )

    def _is_catalog_hit(self, topic: str) -> bool:
        from ..core import _normalize_topic_key, _topics_related

        normalized = _normalize_topic_key(topic)
        if normalized in self.objective_catalog:
            return True
        return any(_topics_related(catalog_key, normalized) for catalog_key in self.objective_catalog)

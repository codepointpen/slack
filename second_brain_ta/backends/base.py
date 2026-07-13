from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import GradeReport, GradingContext, LearningObjective, RubricCriterion, TeachingEvaluation


class EvaluationBackend(ABC):
    @abstractmethod
    def suggest_objectives(
        self,
        topic: str,
        discipline: str | None = None,
        explicit: tuple[LearningObjective, ...] | None = None,
    ) -> tuple[LearningObjective, ...]:
        raise NotImplementedError

    @abstractmethod
    def evaluate_teaching(
        self,
        topic: str,
        explanation: str,
        objectives: tuple[LearningObjective, ...],
        discipline: str | None = None,
    ) -> TeachingEvaluation:
        raise NotImplementedError

    @abstractmethod
    def grade_submission(
        self,
        submission: str,
        rubric: tuple[RubricCriterion, ...],
        topic: str | None = None,
        discipline: str | None = None,
        grading_context: GradingContext | None = None,
    ) -> GradeReport:
        raise NotImplementedError

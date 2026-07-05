from __future__ import annotations

import json

from ..core import resolve_objectives
from ..models import GradeReport, LearningObjective, RubricCriterion, TeachingEvaluation
from ..objective_cache import ObjectiveCache, objectives_are_valid
from .base import EvaluationBackend
from .llm import LLMBackend, LLMClient, _coerce_score
from .rules import RuleBasedBackend


class HybridBackend(EvaluationBackend):
    def __init__(
        self,
        rules_backend: RuleBasedBackend,
        llm_backend: LLMBackend | None,
        objective_cache: ObjectiveCache | None = None,
        use_llm_for_evaluation: bool = True,
        use_llm_for_unknown_objectives: bool = True,
    ) -> None:
        self.rules_backend = rules_backend
        self.llm_backend = llm_backend
        self.objective_cache = objective_cache
        self.use_llm_for_evaluation = use_llm_for_evaluation
        self.use_llm_for_unknown_objectives = use_llm_for_unknown_objectives

    def suggest_objectives(
        self,
        topic: str,
        discipline: str | None = None,
        explicit: tuple[LearningObjective, ...] | None = None,
    ) -> tuple[LearningObjective, ...]:
        if explicit:
            return explicit

        if self._is_catalog_hit(topic):
            return resolve_objectives(self.rules_backend.objective_catalog, topic)

        if self.objective_cache is not None:
            cached = self.objective_cache.get(topic, discipline)
            if cached:
                return cached

        if self.llm_backend and self.use_llm_for_unknown_objectives:
            try:
                objectives = self.llm_backend.suggest_objectives(topic, discipline=discipline)
                if self.objective_cache is not None and objectives_are_valid(objectives):
                    self.objective_cache.put(topic, objectives, discipline=discipline)
                return objectives
            except (RuntimeError, json.JSONDecodeError, ValueError, AttributeError):
                pass

        return self.rules_backend.suggest_objectives(topic, discipline=discipline)

    def evaluate_teaching(
        self,
        topic: str,
        explanation: str,
        objectives: tuple[LearningObjective, ...],
        discipline: str | None = None,
    ) -> TeachingEvaluation:
        if self.llm_backend and self.use_llm_for_evaluation:
            try:
                return self.llm_backend.evaluate_teaching(
                    topic,
                    explanation,
                    objectives,
                    discipline=discipline,
                )
            except (RuntimeError, json.JSONDecodeError, ValueError, AttributeError):
                pass
        return self.rules_backend.evaluate_teaching(
            topic,
            explanation,
            objectives,
            discipline=discipline,
        )

    def grade_submission(
        self,
        submission: str,
        rubric: tuple[RubricCriterion, ...],
        topic: str | None = None,
        discipline: str | None = None,
    ) -> GradeReport:
        if self.llm_backend and self.use_llm_for_evaluation:
            try:
                return self.llm_backend.grade_submission(
                    submission,
                    rubric,
                    topic=topic,
                    discipline=discipline,
                )
            except (RuntimeError, json.JSONDecodeError, ValueError, AttributeError):
                try:
                    return self._grade_with_llm_summary(
                        submission,
                        rubric,
                        topic=topic,
                        discipline=discipline,
                    )
                except (RuntimeError, json.JSONDecodeError, ValueError, AttributeError):
                    pass
        return self.rules_backend.grade_submission(
            submission,
            rubric,
            topic=topic,
            discipline=discipline,
        )

    def _grade_with_llm_summary(
        self,
        submission: str,
        rubric: tuple[RubricCriterion, ...],
        topic: str | None = None,
        discipline: str | None = None,
    ) -> GradeReport:
        if self.llm_backend is None:
            raise RuntimeError("LLM backend is not configured.")

        rules_report = self.rules_backend.grade_submission(
            submission,
            rubric,
            topic=topic,
            discipline=discipline,
        )
        summary = self.llm_backend.suggest_grade_summary(submission, topic, discipline)
        percentage = int(max(0, min(100, round(_coerce_score(summary.get("percentage", rules_report.percentage))))))
        earned = round(rules_report.possible * percentage / 100, 2) if rules_report.possible else rules_report.earned
        feedback = str(summary.get("feedback", "")).strip() or rules_report.feedback
        confidence = str(summary.get("confidence", "")).strip() or rules_report.confidence
        return GradeReport(
            earned=earned,
            possible=rules_report.possible,
            percentage=percentage,
            confidence=confidence,
            criterion_grades=rules_report.criterion_grades,
            feedback=feedback,
            revision_targets=rules_report.revision_targets,
            evaluator="llm",
        )

    def _is_catalog_hit(self, topic: str) -> bool:
        return self.rules_backend._is_catalog_hit(topic)


def create_backend_from_environment(
    objective_catalog: dict[str, tuple[LearningObjective, ...]],
) -> EvaluationBackend:
    import os
    from pathlib import Path

    mode = os.getenv("SECOND_BRAIN_EVAL_BACKEND", "hybrid").strip().lower()
    rules_backend = RuleBasedBackend(objective_catalog)
    llm_client = LLMClient.from_environment()
    llm_backend = LLMBackend(llm_client) if llm_client else None

    cache_path = os.getenv("SECOND_BRAIN_OBJECTIVE_CACHE", ".cache/objectives.json")
    objective_cache = ObjectiveCache(Path(cache_path))

    if mode == "rules" or llm_backend is None:
        return rules_backend

    if mode == "llm":
        if llm_backend is None:
            return rules_backend
        return llm_backend

    return HybridBackend(
        rules_backend=rules_backend,
        llm_backend=llm_backend,
        objective_cache=objective_cache,
        use_llm_for_evaluation=_env_flag("SECOND_BRAIN_LLM_EVALUATE", default=True),
        use_llm_for_unknown_objectives=_env_flag("SECOND_BRAIN_LLM_OBJECTIVES", default=True),
    )


def _env_flag(name: str, default: bool) -> bool:
    import os

    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}

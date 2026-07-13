from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LearningObjective:
    objective_id: str
    text: str
    keywords: tuple[str, ...] = field(default_factory=tuple)
    weight: float = 1.0


@dataclass(frozen=True)
class RubricCriterion:
    name: str
    points: float
    description: str
    keywords: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class GradingContext:
    scheme: str = ""
    marked_examples: tuple[str, ...] = field(default_factory=tuple)
    weights: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    image_references: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_guidance(self) -> bool:
        return bool(self.scheme.strip() or self.marked_examples or self.weights or self.image_references)


@dataclass(frozen=True)
class ObjectiveCoverage:
    objective: LearningObjective
    matched_keywords: tuple[str, ...]
    missing_keywords: tuple[str, ...]
    coverage: float


@dataclass(frozen=True)
class TeachingEvaluation:
    topic: str
    mastery_score: int
    covered_objectives: tuple[ObjectiveCoverage, ...]
    missing_objectives: tuple[ObjectiveCoverage, ...]
    strengths: tuple[str, ...]
    targeted_questions: tuple[str, ...]
    next_step: str
    evaluator: str = "rules"


@dataclass(frozen=True)
class CriterionGrade:
    criterion: RubricCriterion
    earned: float
    possible: float
    matched_keywords: tuple[str, ...]
    missing_keywords: tuple[str, ...]
    evidence: tuple[str, ...]
    comment: str


@dataclass(frozen=True)
class GradeReport:
    earned: float
    possible: float
    percentage: int
    confidence: str
    criterion_grades: tuple[CriterionGrade, ...]
    feedback: str
    revision_targets: tuple[str, ...]
    evaluator: str = "rules"


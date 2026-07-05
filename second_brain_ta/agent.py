from __future__ import annotations

import os
import re
from pathlib import Path

from .backends import EvaluationBackend, create_backend_from_environment
from .env_loader import load_dotenv
from .core import (
    format_grade_report,
    format_teaching_evaluation,
    generate_course_artifact,
    load_objective_catalog,
    load_rubric,
    objectives_from_text,
    rubric_from_objectives,
    rubric_matches_topic,
)
from .disciplines import normalize_discipline
from .models import LearningObjective, RubricCriterion


class SecondBrainTA:
    def __init__(
        self,
        objective_catalog: dict[str, tuple[LearningObjective, ...]],
        rubric: tuple[RubricCriterion, ...],
        backend: EvaluationBackend | None = None,
    ) -> None:
        self.objective_catalog = objective_catalog
        self.rubric = rubric
        self.backend = backend or create_backend_from_environment(objective_catalog)

    @classmethod
    def from_environment(cls) -> "SecondBrainTA":
        load_dotenv()
        root = Path(__file__).resolve().parents[1]
        objectives_path = Path(os.getenv("SECOND_BRAIN_DEFAULT_OBJECTIVES", root / "samples" / "learning_objectives.json"))
        rubric_path = Path(os.getenv("SECOND_BRAIN_DEFAULT_RUBRIC", root / "samples" / "rubric.json"))
        objective_catalog = load_objective_catalog(objectives_path)
        return cls(
            objective_catalog=objective_catalog,
            rubric=load_rubric(rubric_path),
            backend=create_backend_from_environment(objective_catalog),
        )

    def handle(self, message: str) -> str:
        text = _clean_slack_text(message)
        if not text or text.lower() in {"help", "start"}:
            return self.help_text()

        command, rest = _split_command(text)
        if command in {"teach", "train", "mock"}:
            return self._handle_teach(rest)
        if command in {"grade", "mark", "assess"}:
            return self._handle_grade(rest)
        if command in {"generate", "create", "draft"}:
            return self._handle_generate(rest)
        if command in {"rubric", "scheme"}:
            return self._handle_generate(f"assignment :: topic={rest or 'course concept'}")
        return (
            "I can help with `teach`, `grade`, or `generate`.\n\n"
            "Example: `teach discipline=arts chiaroscuro :: Caravaggio used strong light-dark contrast...`"
        )

    def help_text(self) -> str:
        backend_mode = os.getenv("SECOND_BRAIN_EVAL_BACKEND", "hybrid")
        return (
            "*Second Brain TA commands*\n"
            "- `teach <topic> :: <your explanation>` - mock-student evaluation with knowledge gaps.\n"
            "- `teach <topic> :: discipline=arts; objectives=technique, context; <explanation>` - cross-discipline topics.\n"
            "- `grade <topic> :: discipline=biology; <student answer>` - rubric grading for that topic.\n"
            "- `grade :: discipline=history; topic=WWI; <answer>` - alternate grading format.\n"
            "- `generate <assignment|lab|quiz|lesson> :: topic=<topic>; discipline=<field>; objectives=<list>`\n\n"
            f"*Evaluation backend:* `{backend_mode}` (rules offline, hybrid/llm when `OPENAI_API_KEY` is set)\n\n"
            "*Demo examples*\n"
            "- `teach recursion :: Recursion needs a base case and a recursive case that gets closer to it.`\n"
            "- `teach chiaroscuro :: discipline=arts; Caravaggio used dramatic light-dark contrast to create depth.`\n"
            "- `grade :: discipline=biology; topic=mitosis; The cell duplicates chromosomes before dividing.`\n"
            "- `generate lesson :: topic=impressionism; discipline=arts; objectives=color, light, brushwork`"
        )

    def _handle_teach(self, rest: str) -> str:
        topic_part, explanation_part = _split_double_colon(rest, default_left="course concept")
        topic_fields, topic = parse_topic_part(topic_part)
        explanation_fields, explanation = extract_inline_fields(explanation_part)
        fields = {**topic_fields, **explanation_fields}
        discipline = normalize_discipline(fields.get("discipline"))
        explicit_objectives = objectives_from_text(fields.get("objectives", ""))

        if not explanation:
            return (
                "Use `teach <topic> :: <your explanation>` so I can evaluate what you taught me.\n"
                "Optional: `discipline=arts; objectives=technique, context; <explanation>`"
            )

        objectives = self.backend.suggest_objectives(
            topic,
            discipline=discipline,
            explicit=explicit_objectives or None,
        )
        result = self.backend.evaluate_teaching(
            topic,
            explanation,
            objectives,
            discipline=discipline,
        )
        return format_teaching_evaluation(result)

    def _handle_grade(self, rest: str) -> str:
        left, submission_part = _split_double_colon(rest, default_left="")
        topic_fields, inline_topic = parse_topic_part(left)
        submission_fields, submission = extract_inline_fields(submission_part or rest)
        fields = {**topic_fields, **submission_fields}

        if not submission.strip():
            return (
                "Use `grade <topic> :: <student answer>` or `grade :: discipline=biology; topic=mitosis; <answer>`.\n"
                "Example: `grade mitosis :: discipline=biology; The cell duplicates chromosomes before dividing.`"
            )

        discipline = normalize_discipline(fields.get("discipline"))
        topic = fields.get("topic") or inline_topic or None
        submission = _normalize_submission(submission)
        rubric = self._resolve_rubric(topic, discipline)
        report = self.backend.grade_submission(
            submission,
            rubric,
            topic=topic,
            discipline=discipline,
        )
        return format_grade_report(report)

    def _resolve_rubric(
        self,
        topic: str | None,
        discipline: str | None,
    ) -> tuple[RubricCriterion, ...]:
        if not topic or rubric_matches_topic(self.rubric, topic):
            return self.rubric

        llm_backend = getattr(self.backend, "llm_backend", None)
        if llm_backend is not None:
            try:
                return llm_backend.suggest_rubric(topic, discipline)
            except (RuntimeError, AttributeError):
                pass

        objectives = self.backend.suggest_objectives(topic, discipline=discipline)
        generated = rubric_from_objectives(objectives)
        return generated or self.rubric

    def _handle_generate(self, rest: str) -> str:
        left, body = _split_double_colon(rest, default_left="assignment")
        kind_words = left.split(maxsplit=1)
        kind = kind_words[0] if kind_words else "assignment"
        inline_topic = kind_words[1] if len(kind_words) > 1 else ""
        fields = _parse_semicolon_fields(body)
        topic = fields.get("topic") or inline_topic or "course concept"
        discipline = normalize_discipline(fields.get("discipline"))
        explicit_objectives = objectives_from_text(fields.get("objectives", ""))
        objectives = self.backend.suggest_objectives(
            topic,
            discipline=discipline,
            explicit=explicit_objectives or None,
        )
        examples = tuple(item.strip() for item in fields.get("examples", "").split(",") if item.strip())
        return generate_course_artifact(kind, topic, objectives, examples=examples)


def _normalize_submission(text: str) -> str:
    cleaned = re.sub(r"<https?://[^>|]+(?:\|[^>]+)?>", "", text)
    cleaned = re.sub(r"\[\d+\]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _clean_slack_text(text: str) -> str:
    return re.sub(r"<@[A-Z0-9]+>", "", text).strip()


def _split_command(text: str) -> tuple[str, str]:
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return "", ""
    return parts[0].lower(), parts[1] if len(parts) > 1 else ""


def _split_double_colon(text: str, default_left: str) -> tuple[str, str]:
    if "::" not in text:
        return default_left.strip(), text.strip()
    left, right = text.split("::", 1)
    return (left.strip() or default_left.strip(), right.strip())


def _parse_semicolon_fields(text: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in text.split(";"):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        fields[key.strip().lower()] = value.strip()
    return fields


def extract_inline_fields(text: str) -> tuple[dict[str, str], str]:
    fields: dict[str, str] = {}
    remainder = text.strip()
    while True:
        match = re.match(r"^([a-zA-Z][\w-]*)=([^;]+);\s*", remainder)
        if not match:
            break
        fields[match.group(1).lower()] = match.group(2).strip()
        remainder = remainder[match.end() :].strip()
    return fields, remainder


def parse_topic_part(text: str) -> tuple[dict[str, str], str]:
    fields, remainder = extract_inline_fields(text)
    candidate = remainder or text.strip()

    discipline_match = re.match(r"^discipline=([^\s;]+)\s+(.+)$", candidate, re.IGNORECASE)
    if discipline_match:
        fields.setdefault("discipline", discipline_match.group(1).strip())
        return fields, discipline_match.group(2).strip()

    if remainder:
        return fields, remainder

    return fields, text.strip()

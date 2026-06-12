from __future__ import annotations

import os
import re
from pathlib import Path

from .core import (
    evaluate_teaching,
    format_grade_report,
    format_teaching_evaluation,
    generate_course_artifact,
    load_learning_objectives,
    load_rubric,
)
from .models import LearningObjective, RubricCriterion


class SecondBrainTA:
    def __init__(
        self,
        objectives: tuple[LearningObjective, ...],
        rubric: tuple[RubricCriterion, ...],
    ) -> None:
        self.objectives = objectives
        self.rubric = rubric

    @classmethod
    def from_environment(cls) -> "SecondBrainTA":
        root = Path(__file__).resolve().parents[1]
        objectives_path = Path(os.getenv("SECOND_BRAIN_DEFAULT_OBJECTIVES", root / "samples" / "learning_objectives.json"))
        rubric_path = Path(os.getenv("SECOND_BRAIN_DEFAULT_RUBRIC", root / "samples" / "rubric.json"))
        return cls(
            objectives=load_learning_objectives(objectives_path),
            rubric=load_rubric(rubric_path),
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
            "Example: `teach recursion :: A recursive function needs a base case...`"
        )

    def help_text(self) -> str:
        return (
            "*Second Brain TA commands*\n"
            "- `teach <topic> :: <your explanation>` - I act as a mock student and find knowledge gaps.\n"
            "- `grade :: <student answer>` - I apply the sample rubric and draft feedback.\n"
            "- `generate <assignment|lab|quiz|lesson> :: topic=<topic>; objectives=<comma-separated objectives>` - I draft course materials.\n\n"
            "*Demo examples*\n"
            "- `teach recursion :: Recursion needs a base case and a recursive case that gets closer to it.`\n"
            "- `grade :: The answer mentions recursive calls but does not describe a base case.`\n"
            "- `generate lab :: topic=recursion; objectives=base case, recursive case, stack frames`"
        )

    def _handle_teach(self, rest: str) -> str:
        topic, explanation = _split_double_colon(rest, default_left="course concept")
        if not explanation:
            return "Use `teach <topic> :: <your explanation>` so I can evaluate what you taught me."
        objectives = _filter_objectives(self.objectives, topic) or self.objectives
        result = evaluate_teaching(explanation, objectives, topic=topic)
        return format_teaching_evaluation(result)

    def _handle_grade(self, rest: str) -> str:
        _left, submission = _split_double_colon(rest, default_left="")
        submission = submission or rest
        if not submission.strip():
            return "Use `grade :: <student answer>` and I will apply the rubric."
        report = grade_with_default_rubric(submission, self.rubric)
        return format_grade_report(report)

    def _handle_generate(self, rest: str) -> str:
        left, body = _split_double_colon(rest, default_left="assignment")
        kind_words = left.split(maxsplit=1)
        kind = kind_words[0] if kind_words else "assignment"
        inline_topic = kind_words[1] if len(kind_words) > 1 else ""
        fields = _parse_semicolon_fields(body)
        topic = fields.get("topic") or inline_topic or "course concept"
        explicit_objectives = _objectives_from_text(fields.get("objectives", ""))
        objectives = explicit_objectives or _filter_objectives(self.objectives, topic) or self.objectives
        examples = tuple(item.strip() for item in fields.get("examples", "").split(",") if item.strip())
        return generate_course_artifact(kind, topic, objectives, examples=examples)


def grade_with_default_rubric(submission: str, rubric: tuple[RubricCriterion, ...]):
    from .core import grade_submission

    return grade_submission(submission, rubric)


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


def _objectives_from_text(text: str) -> tuple[LearningObjective, ...]:
    items = [item.strip() for item in re.split(r",|\n", text) if item.strip()]
    return tuple(
        LearningObjective(
            objective_id=f"custom-{index}",
            text=item,
            keywords=tuple(word for word in re.findall(r"[a-z0-9]+", item.lower()) if len(word) >= 4)[:6],
        )
        for index, item in enumerate(items, start=1)
    )


def _filter_objectives(
    objectives: tuple[LearningObjective, ...],
    topic: str,
) -> tuple[LearningObjective, ...]:
    topic_terms = {word for word in re.findall(r"[a-z0-9]+", topic.lower()) if len(word) >= 4}
    if not topic_terms:
        return ()
    matched = []
    for objective in objectives:
        objective_text = f"{objective.text} {' '.join(objective.keywords)}".lower()
        if any(term in objective_text for term in topic_terms):
            matched.append(objective)
    return tuple(matched)


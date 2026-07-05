from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

from ..core import (
    _next_step,
    grade_submission,
    infer_keywords,
    objectives_from_text,
)
from ..disciplines import discipline_objective_templates, normalize_discipline
from ..objective_cache import objectives_are_valid
from ..models import (
    CriterionGrade,
    GradeReport,
    LearningObjective,
    ObjectiveCoverage,
    RubricCriterion,
    TeachingEvaluation,
)
from .base import EvaluationBackend


def _score_json_candidate(payload: Any) -> int:
    if isinstance(payload, list):
        if not payload:
            return 0
        return max(_score_json_candidate(item) for item in payload)
    if not isinstance(payload, dict):
        return 0

    score = 0
    if str(payload.get("feedback", "")).strip():
        score += 4
    if payload.get("percentage") not in (None, "", 0):
        score += 2
    if payload.get("mastery_score") not in (None, "", 0):
        score += 2
    criteria = payload.get("criteria") or payload.get("objectives") or []
    if isinstance(criteria, list) and criteria:
        score += 2
        for item in criteria:
            if not isinstance(item, dict):
                continue
            if str(item.get("comment", "")).strip():
                score += 2
            if item.get("earned") not in (None, "", 0) or item.get("coverage") not in (None, "", 0):
                score += 1
            if str(item.get("text", "")).strip() not in {"", "..."}:
                score += 1
    return score


def _parse_json_payload(content: str) -> Any:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        payload = json.loads(stripped)
        if _score_json_candidate(payload) > 0:
            return payload
    except json.JSONDecodeError:
        pass

    patterns = (
        r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        r"\[\s*\{.*?\}\s*\]",
    )
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(match.group() for match in re.finditer(pattern, stripped, re.DOTALL))

    best_payload: Any | None = None
    best_score = 0
    for candidate in matches:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        score = _score_json_candidate(payload)
        if score > best_score:
            best_payload = payload
            best_score = score

    if best_payload is not None and best_score > 0:
        return best_payload

    raise RuntimeError(f"LLM returned non-JSON content: {stripped[:200]}") from None


def _parse_json_content(content: str) -> dict[str, Any]:
    payload = _parse_json_payload(content)
    if isinstance(payload, dict):
        return payload
    raise RuntimeError("LLM returned JSON, but a JSON object was required.")


def _coerce_coverage(value: Any) -> float:
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric > 1.0:
            return max(0.0, min(1.0, numeric / 100.0))
        return max(0.0, min(1.0, numeric))

    label = str(value).strip().lower()
    if not label:
        return 0.0

    mappings = {
        "full": 1.0,
        "complete": 1.0,
        "high": 0.85,
        "strong": 0.85,
        "mostly": 0.75,
        "partial": 0.6,
        "medium": 0.6,
        "moderate": 0.6,
        "some": 0.45,
        "low": 0.25,
        "minimal": 0.25,
        "weak": 0.25,
        "none": 0.0,
        "missing": 0.0,
        "no": 0.0,
    }
    if label in mappings:
        return mappings[label]

    try:
        return _coerce_coverage(float(label))
    except ValueError:
        if "%" in label:
            return _coerce_coverage(label.replace("%", ""))
        return 0.0


def _coerce_score(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _items_from_llm_payload(data: Any, key: str) -> list[Any]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        items = data.get(key)
        if isinstance(items, list):
            return items
        for value in data.values():
            if isinstance(value, list) and value and isinstance(value[0], dict):
                return value
    return []


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @classmethod
    def from_environment(cls) -> "LLMClient | None":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            return None
        return cls(
            api_key=api_key,
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
            timeout=int(os.getenv("OPENAI_TIMEOUT", "60")),
        )

    def chat_json(self, system_prompt: str, user_prompt: str) -> Any:
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                return self._chat_json_once(system_prompt, user_prompt)
            except RuntimeError as error:
                last_error = error
                if attempt == 0 and "empty content" in str(error).lower():
                    continue
                raise
        if last_error:
            raise last_error
        raise RuntimeError("LLM request failed")

    def _chat_json_once(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "2000")),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "second-brain-ta/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM request failed ({error.code}): {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"LLM request failed: {error.reason}") from error

        message = body["choices"][0]["message"]
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning") or "").strip()
        candidates = [content, reasoning]
        if content and reasoning:
            candidates.append(f"{content}\n{reasoning}")

        last_error: Exception | None = None
        for candidate in candidates:
            if not candidate.strip():
                continue
            try:
                return _parse_json_payload(candidate)
            except RuntimeError as error:
                last_error = error
                continue

        if last_error:
            raise last_error
        raise RuntimeError("LLM returned empty content")


class LLMBackend(EvaluationBackend):
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def suggest_objectives(
        self,
        topic: str,
        discipline: str | None = None,
        explicit: tuple[LearningObjective, ...] | None = None,
    ) -> tuple[LearningObjective, ...]:
        if explicit:
            return explicit

        discipline_label = normalize_discipline(discipline) or "general"
        templates = discipline_objective_templates(discipline_label)
        system_prompt = (
            "Return only valid JSON with this shape: "
            '{"objectives":[{"id":"1","text":"...","keywords":["term"],"weight":1.0}]}'
        )
        user_prompt = (
            f"Topic: {topic}\n"
            f"Discipline: {discipline_label}\n"
            "Use these teaching patterns as guidance:\n"
            + "\n".join(f"- {template}" for template in templates)
            + "\nCreate 3 or 4 objectives tailored to this topic."
        )
        data = self.client.chat_json(system_prompt, user_prompt)
        objectives = []
        for index, item in enumerate(_items_from_llm_payload(data, "objectives"), start=1):
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            keywords = tuple(str(keyword).lower() for keyword in item.get("keywords", infer_keywords(text)))
            objectives.append(
                LearningObjective(
                    objective_id=str(item.get("id", f"llm-{index}")),
                    text=text,
                    keywords=keywords[:6],
                    weight=float(item.get("weight", 1.0)),
                )
            )
        if not objectives:
            raise RuntimeError("LLM did not return any objectives.")
        if not objectives_are_valid(tuple(objectives)):
            raise RuntimeError("LLM returned placeholder objectives.")
        return tuple(objectives)

    def evaluate_teaching(
        self,
        topic: str,
        explanation: str,
        objectives: tuple[LearningObjective, ...],
        discipline: str | None = None,
    ) -> TeachingEvaluation:
        discipline_label = normalize_discipline(discipline) or "general"
        objective_lines = "\n".join(
            f"- {objective.objective_id}: {objective.text}" for objective in objectives
        )
        system_prompt = (
            "Return only valid JSON with mastery_score, strengths, targeted_questions, next_step, "
            "and objectives (each with id, coverage, matched_evidence, missing)."
        )
        user_prompt = (
            f"Topic: {topic}\n"
            f"Discipline: {discipline_label}\n"
            f"Learning objectives:\n{objective_lines}\n\n"
            f"TA explanation:\n{explanation}"
        )
        data = self.client.chat_json(system_prompt, user_prompt)
        if isinstance(data, list):
            data = {"objectives": data}
        if not isinstance(data, dict):
            raise RuntimeError("LLM teaching evaluation did not return a JSON object.")
        return _teaching_evaluation_from_llm(topic, objectives, data)

    def suggest_grade_summary(
        self,
        submission: str,
        topic: str | None,
        discipline: str | None,
    ) -> dict[str, Any]:
        discipline_label = normalize_discipline(discipline) or "general"
        system_prompt = (
            "Grade the student answer. Return JSON with percentage (0-100), "
            "confidence (one short sentence), and feedback (2-3 sentences)."
        )
        user_prompt = (
            f"Topic: {topic or 'course concept'}\n"
            f"Discipline: {discipline_label}\n"
            f"Student answer:\n{submission}"
        )
        data = self.client.chat_json(system_prompt, user_prompt)
        if isinstance(data, list):
            data = data[0] if data and isinstance(data[0], dict) else {}
        if not isinstance(data, dict):
            raise RuntimeError("LLM grade summary did not return a JSON object.")
        return data

    def grade_submission(
        self,
        submission: str,
        rubric: tuple[RubricCriterion, ...],
        topic: str | None = None,
        discipline: str | None = None,
    ) -> GradeReport:
        if not rubric:
            rubric = self.suggest_rubric(topic or "course concept", discipline)

        discipline_label = normalize_discipline(discipline) or "general"
        rubric_lines = "\n".join(
            f"- {criterion.name} ({criterion.points} pts): {criterion.description}"
            for criterion in rubric
        )
        system_prompt = (
            "You grade a student answer against a rubric. "
            "Return one JSON object with earned, possible, percentage, confidence, feedback, "
            "revision_targets, and criteria. Each criteria item needs name, earned, possible, "
            "comment, evidence, and missing_keywords."
        )
        user_prompt = (
            f"Topic: {topic or 'course concept'}\n"
            f"Discipline: {discipline_label}\n"
            f"Rubric:\n{rubric_lines}\n\n"
            f"Student answer:\n{submission}"
        )
        data = self.client.chat_json(system_prompt, user_prompt)
        if isinstance(data, list):
            data = {"criteria": data}
        if not isinstance(data, dict):
            raise RuntimeError("LLM grade response did not return a JSON object.")
        return _grade_report_from_llm(rubric, data)

    def suggest_rubric(
        self,
        topic: str,
        discipline: str | None,
    ) -> tuple[RubricCriterion, ...]:
        return self._build_rubric(topic, discipline)

    def _build_rubric(
        self,
        topic: str,
        discipline: str | None,
    ) -> tuple[RubricCriterion, ...]:
        discipline_label = normalize_discipline(discipline) or "general"
        system_prompt = (
            'Return one JSON object with a criteria array. '
            "Each item needs name, points, description, and keywords."
        )
        user_prompt = f"Topic: {topic}\nDiscipline: {discipline_label}\nCreate 4 criteria totaling about 15 points."
        data = self.client.chat_json(system_prompt, user_prompt)
        criteria = []
        for item in _items_from_llm_payload(data, "criteria"):
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            description = str(item.get("description", "")).strip()
            keywords = tuple(
                str(keyword).lower()
                for keyword in item.get("keywords", infer_keywords(f"{name} {description}"))
            )
            criteria.append(
                RubricCriterion(
                    name=name,
                    points=float(item.get("points", 3)),
                    description=description,
                    keywords=keywords[:7],
                )
            )
        if not criteria:
            raise RuntimeError("LLM did not return rubric criteria.")
        return tuple(criteria)


def _resolve_objective_for_item(
    item: dict[str, Any],
    objectives: tuple[LearningObjective, ...],
    index: int,
) -> LearningObjective | None:
    if not objectives:
        return None

    objective_id = str(item.get("id", "")).strip()
    if objective_id:
        for objective in objectives:
            if objective.objective_id == objective_id:
                return objective
        if objective_id.isdigit():
            numeric_index = int(objective_id) - 1
            if 0 <= numeric_index < len(objectives):
                return objectives[numeric_index]

    if 0 <= index < len(objectives):
        return objectives[index]
    return objectives[0]


def _mastery_score_from_evaluation(
    data: dict[str, Any],
    coverage_items: tuple[ObjectiveCoverage, ...],
) -> int:
    llm_score = int(max(0, min(100, round(_coerce_score(data.get("mastery_score", 0))))))
    if not coverage_items:
        return llm_score

    average_coverage = sum(item.coverage for item in coverage_items) / len(coverage_items)
    coverage_score = int(round(average_coverage * 100))
    if llm_score == 0 and coverage_score > 0:
        return coverage_score
    if llm_score > 0:
        return llm_score
    return coverage_score


def _teaching_evaluation_from_llm(
    topic: str,
    objectives: tuple[LearningObjective, ...],
    data: dict[str, Any],
) -> TeachingEvaluation:
    coverage_items: list[ObjectiveCoverage] = []
    for index, item in enumerate(_items_from_llm_payload(data, "objectives")):
        objective = _resolve_objective_for_item(item, objectives, index)
        if objective is None:
            continue
        coverage = _coerce_coverage(item.get("coverage", 0))
        matched = tuple(
            keyword.strip()
            for keyword in re.split(r",|;", str(item.get("matched_evidence", "")))
            if keyword.strip()
        )
        missing = tuple(
            keyword.strip()
            for keyword in item.get("missing", [])
            if str(keyword).strip()
        )
        coverage_items.append(
            ObjectiveCoverage(
                objective=objective,
                matched_keywords=matched,
                missing_keywords=missing,
                coverage=max(0.0, min(1.0, coverage)),
            )
        )

    if not coverage_items:
        coverage_items = [
            ObjectiveCoverage(
                objective=objective,
                matched_keywords=(),
                missing_keywords=objective.keywords,
                coverage=0.0,
            )
            for objective in objectives
        ]

    coverage_tuple = tuple(coverage_items)
    covered = tuple(item for item in coverage_tuple if item.coverage >= 0.45)
    missing_objectives = tuple(item for item in coverage_tuple if item.coverage < 0.45)
    mastery_score = _mastery_score_from_evaluation(data, coverage_tuple)
    strengths = tuple(
        str(item).strip()
        for item in data.get("strengths", [])
        if str(item).strip()
    )[:3]
    questions = tuple(
        str(item).strip()
        for item in data.get("targeted_questions", [])
        if str(item).strip()
    )[:3]
    if not questions:
        questions = _fallback_questions(missing_objectives or coverage_tuple[:2], topic)
    next_step = str(data.get("next_step", "")).strip() or _next_step(mastery_score, missing_objectives)

    return TeachingEvaluation(
        topic=topic,
        mastery_score=mastery_score,
        covered_objectives=covered,
        missing_objectives=missing_objectives,
        strengths=strengths,
        targeted_questions=questions,
        next_step=next_step,
        evaluator="llm",
    )


def _fallback_questions(
    items: tuple[ObjectiveCoverage, ...],
    topic: str,
) -> tuple[str, ...]:
    from ..core import _targeted_questions

    return _targeted_questions(items, topic)



def _resolve_criterion_for_item(
    item: dict[str, Any],
    rubric: tuple[RubricCriterion, ...],
    index: int,
) -> RubricCriterion | None:
    if not rubric:
        return None

    name = str(item.get("name", "")).strip()
    if name:
        for criterion in rubric:
            if criterion.name == name:
                return criterion

    if 0 <= index < len(rubric):
        return rubric[index]
    return rubric[0]


def _grade_report_from_llm(
    rubric: tuple[RubricCriterion, ...],
    data: dict[str, Any],
) -> GradeReport:
    grades: list[CriterionGrade] = []
    for index, item in enumerate(_items_from_llm_payload(data, "criteria")):
        criterion = _resolve_criterion_for_item(item, rubric, index)
        if criterion is None:
            continue
        earned = _coerce_score(item.get("earned", 0))
        grades.append(
            CriterionGrade(
                criterion=criterion,
                earned=min(criterion.points, earned),
                possible=criterion.points,
                matched_keywords=tuple(str(keyword) for keyword in item.get("matched_keywords", [])),
                missing_keywords=tuple(str(keyword) for keyword in item.get("missing_keywords", [])),
                evidence=tuple(str(sentence) for sentence in item.get("evidence", [])[:3]),
                comment=str(item.get("comment", "Graded with semantic review.")),
            )
        )

    if not grades:
        return grade_submission("", rubric)

    earned = round(sum(grade.earned for grade in grades), 2)
    possible = round(sum(grade.possible for grade in grades), 2)
    llm_percentage = int(max(0, min(100, round(_coerce_score(data.get("percentage", 0))))))
    computed_percentage = 0 if possible == 0 else int(round(100 * earned / possible))
    percentage = llm_percentage if llm_percentage > 0 else computed_percentage
    return GradeReport(
        earned=earned,
        possible=possible,
        percentage=percentage,
        confidence=str(data.get("confidence", "Medium - semantic review by AI")),
        criterion_grades=tuple(grades),
        feedback=str(data.get("feedback", "Review the rubric-aligned feedback above.")),
        revision_targets=tuple(str(item) for item in data.get("revision_targets", [])[:5]),
        evaluator="llm",
    )

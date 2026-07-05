from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

from .disciplines import discipline_objective_templates
from .models import (
    CriterionGrade,
    GradeReport,
    LearningObjective,
    ObjectiveCoverage,
    RubricCriterion,
    TeachingEvaluation,
)

STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "before",
    "being",
    "between",
    "both",
    "can",
    "cannot",
    "could",
    "does",
    "each",
    "from",
    "have",
    "into",
    "its",
    "like",
    "must",
    "not",
    "only",
    "other",
    "same",
    "should",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "this",
    "through",
    "using",
    "when",
    "where",
    "which",
    "while",
    "will",
    "with",
    "without",
    "your",
}


def _parse_objective_items(objectives: Iterable[dict]) -> tuple[LearningObjective, ...]:
    return tuple(
        LearningObjective(
            objective_id=str(item.get("id", index + 1)),
            text=item["text"],
            keywords=tuple(item.get("keywords") or infer_keywords(item["text"], limit=6)),
            weight=float(item.get("weight", 1.0)),
        )
        for index, item in enumerate(objectives)
    )


def load_objective_catalog(path: str | Path) -> dict[str, tuple[LearningObjective, ...]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"course": _parse_objective_items(data)}

    topics = data.get("topics")
    if isinstance(topics, dict):
        catalog = {
            _normalize_topic_key(topic_key): _parse_objective_items(topic_data.get("objectives", ()))
            for topic_key, topic_data in topics.items()
            if isinstance(topic_data, dict) and topic_data.get("objectives")
        }
        if catalog:
            return catalog

    objectives = data.get("objectives", ())
    if objectives:
        topic_key = _normalize_topic_key(str(data.get("topic", "course")))
        return {topic_key: _parse_objective_items(objectives)}
    return {}


def load_learning_objectives(
    path: str | Path,
    topic: str | None = None,
) -> tuple[LearningObjective, ...]:
    catalog = load_objective_catalog(path)
    if topic:
        return resolve_objectives(catalog, topic)
    if not catalog:
        return ()
    return next(iter(catalog.values()))


def resolve_objectives(
    catalog: dict[str, tuple[LearningObjective, ...]],
    topic: str,
    discipline: str | None = None,
) -> tuple[LearningObjective, ...]:
    if not catalog:
        return default_objectives_for_topic(topic, discipline=discipline)

    normalized = _normalize_topic_key(topic)
    if normalized in catalog:
        return catalog[normalized]

    for catalog_key, objectives in catalog.items():
        if _topics_related(catalog_key, normalized):
            return objectives

    return default_objectives_for_topic(topic, discipline=discipline)


def default_objectives_for_topic(
    topic: str,
    discipline: str | None = None,
) -> tuple[LearningObjective, ...]:
    clean_topic = topic.strip() or "the concept"
    templates = tuple(
        template.replace("the topic", clean_topic).replace("the idea", clean_topic)
        if "the topic" in template or "the idea" in template
        else f"{template} ({clean_topic})"
        for template in discipline_objective_templates(discipline)
    )
    return objectives_from_text("\n".join(templates))


def rubric_from_objectives(objectives: Iterable[LearningObjective]) -> tuple[RubricCriterion, ...]:
    objective_list = tuple(objectives)
    if not objective_list:
        return ()
    points_each = max(2.0, round(15 / len(objective_list), 1))
    return tuple(
        RubricCriterion(
            name=f"Objective {objective.objective_id}",
            points=points_each,
            description=objective.text,
            keywords=objective.keywords or infer_keywords(objective.text, limit=6),
        )
        for objective in objective_list
    )


def rubric_matches_topic(rubric: Iterable[RubricCriterion], topic: str) -> bool:
    criteria = tuple(rubric)
    if not criteria or not topic.strip():
        return True

    topic_key = _normalize_topic_key(topic)
    rubric_text = " ".join(f"{criterion.name} {criterion.description}" for criterion in criteria).lower()
    rubric_key = _normalize_topic_key(rubric_text)

    if topic_key and (topic_key in rubric_key or rubric_key in topic_key):
        return True
    if _topics_related(topic_key, "recursion") and "recurs" in rubric_text:
        return True

    topic_terms = {word for word in re.findall(r"[a-z0-9]+", topic.lower()) if len(word) >= 4}
    return any(term in rubric_text for term in topic_terms)


def objectives_from_text(text: str) -> tuple[LearningObjective, ...]:
    items = [item.strip() for item in re.split(r",|\n", text) if item.strip()]
    return tuple(
        LearningObjective(
            objective_id=f"custom-{index}",
            text=item,
            keywords=tuple(word for word in re.findall(r"[a-z0-9]+", item.lower()) if len(word) >= 4)[:6],
        )
        for index, item in enumerate(items, start=1)
    )


def _normalize_topic_key(topic: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", topic.lower())


def _topics_related(left: str, right: str) -> bool:
    if left == right:
        return True
    if left in right or right in left:
        return True
    shared_prefix = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        shared_prefix += 1
    return shared_prefix >= 5


def load_rubric(path: str | Path) -> tuple[RubricCriterion, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    criteria = data.get("criteria", data if isinstance(data, list) else [])
    return tuple(
        RubricCriterion(
            name=item["name"],
            points=float(item["points"]),
            description=item.get("description", ""),
            keywords=tuple(
                item.get("keywords")
                or infer_keywords(f"{item['name']} {item.get('description', '')}", limit=7)
            ),
        )
        for item in criteria
    )


def infer_keywords(text: str, limit: int = 8) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    for token in tokenize(text):
        if len(token) < 4 or token in STOPWORDS:
            continue
        counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts, key=lambda word: (-counts[word], word))
    return tuple(ranked[:limit])


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower()))


def sentence_split(text: str) -> tuple[str, ...]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return tuple(sentence.strip() for sentence in sentences if sentence.strip())


def evaluate_teaching(
    explanation: str,
    objectives: Iterable[LearningObjective],
    topic: str = "course concept",
) -> TeachingEvaluation:
    objective_list = tuple(objectives)
    coverage = tuple(_coverage_for_objective(explanation, objective) for objective in objective_list)
    covered = tuple(item for item in coverage if item.coverage >= 0.45)
    missing = tuple(item for item in coverage if item.coverage < 0.45)

    weighted_total = sum(item.objective.weight for item in coverage) or 1.0
    weighted_score = sum(item.coverage * item.objective.weight for item in coverage) / weighted_total
    detail_bonus = _detail_bonus(explanation)
    mastery_score = min(100, max(0, round(100 * weighted_score * detail_bonus)))

    strengths = _teaching_strengths(explanation, covered)
    questions = _targeted_questions(missing or coverage[:2], topic)
    next_step = _next_step(mastery_score, missing)

    return TeachingEvaluation(
        topic=topic,
        mastery_score=mastery_score,
        covered_objectives=covered,
        missing_objectives=missing,
        strengths=strengths,
        targeted_questions=questions,
        next_step=next_step,
    )


def grade_submission(
    submission: str,
    rubric: Iterable[RubricCriterion],
) -> GradeReport:
    criteria = tuple(rubric)
    grades = tuple(_grade_criterion(submission, criterion) for criterion in criteria)
    earned = round(sum(item.earned for item in grades), 2)
    possible = round(sum(item.possible for item in grades), 2)
    percentage = 0 if possible == 0 else round(100 * earned / possible)
    confidence = _confidence_label(grades, submission)
    revision_targets = tuple(
        f"{grade.criterion.name}: clarify {', '.join(grade.missing_keywords[:3])}"
        for grade in grades
        if grade.missing_keywords
    )

    feedback = _student_feedback(grades, percentage)
    return GradeReport(
        earned=earned,
        possible=possible,
        percentage=percentage,
        confidence=confidence,
        criterion_grades=grades,
        feedback=feedback,
        revision_targets=revision_targets,
    )


def generate_course_artifact(
    kind: str,
    topic: str,
    objectives: Iterable[LearningObjective],
    examples: Iterable[str] | None = None,
) -> str:
    clean_kind = kind.lower().replace("_", " ").strip()
    objective_list = tuple(objectives)
    example_list = tuple(examples or ())
    if clean_kind in {"assignment", "homework"}:
        return _generate_assignment(topic, objective_list, example_list)
    if clean_kind in {"lab", "practical"}:
        return _generate_lab(topic, objective_list, example_list)
    if clean_kind in {"quiz", "exam"}:
        return _generate_quiz(topic, objective_list)
    if clean_kind in {"lesson", "lesson plan", "lecture", "slides"}:
        return _generate_lesson_plan(topic, objective_list, example_list)
    return _generate_assignment(topic, objective_list, example_list)


def format_teaching_evaluation(result: TeachingEvaluation) -> str:
    covered = "\n".join(
        _format_covered_objective(item)
        for item in result.covered_objectives
    ) or "- None yet"
    missing = "\n".join(
        f"- {item.objective.objective_id}: {item.objective.text} "
        f"(missing: {', '.join(item.missing_keywords[:4]) or 'more detail'})"
        for item in result.missing_objectives
    ) or "- None"
    strengths = "\n".join(f"- {item}" for item in result.strengths) or "- Explanation is started and ready to refine."
    questions = "\n".join(f"- {item}" for item in result.targeted_questions) or (
        f"- Can you give a new example of {result.topic} and explain why it works?"
    )

    return (
        f"Mock student evaluation for *{result.topic}*\n"
        f"*Mastery score:* {result.mastery_score}/100\n"
        f"*Evaluator:* {_evaluator_label(result.evaluator)}\n\n"
        f"*What you covered:*\n{covered}\n\n"
        f"*Knowledge gaps:*\n{missing}\n\n"
        f"*Strengths:*\n{strengths}\n\n"
        f"*Questions I would ask as a student:*\n{questions}\n\n"
        f"*Next step:* {result.next_step}"
    )


def format_grade_report(report: GradeReport) -> str:
    lines = [
        "Rubric-aware grading suggestion",
        f"*Suggested score:* {report.earned:g}/{report.possible:g} ({report.percentage}%)",
        f"*Confidence:* {report.confidence}",
        f"*Evaluator:* {_evaluator_label(report.evaluator)}",
        "",
        "*Rubric breakdown:*",
    ]
    for grade in report.criterion_grades:
        missing = ", ".join(grade.missing_keywords[:4]) or "none"
        evidence = "; ".join(grade.evidence[:2]) or "No direct evidence found."
        lines.append(
            f"- *{grade.criterion.name}:* {grade.earned:g}/{grade.possible:g}. "
            f"{grade.comment} Missing/unclear: {missing}. Evidence: {evidence}"
        )
    lines.extend(["", "*Feedback draft:*", report.feedback])
    if report.revision_targets:
        lines.extend(["", "*Revision targets:*"])
        lines.extend(f"- {target}" for target in report.revision_targets[:5])
    lines.append("\nHuman-in-the-loop note: treat this as a suggested grade for TA/instructor review.")
    return "\n".join(lines)


def _evaluator_label(evaluator: str) -> str:
    if evaluator == "llm":
        return "Semantic AI review (human should confirm)"
    return "Keyword rules (offline fallback)"


def _format_covered_objective(item: ObjectiveCoverage) -> str:
    evidence = "; ".join(item.matched_keywords[:2])
    if evidence:
        return f"- {item.objective.objective_id}: {item.objective.text} (evidence: {evidence})"
    return f"- {item.objective.objective_id}: {item.objective.text}"


def _coverage_for_objective(text: str, objective: LearningObjective) -> ObjectiveCoverage:
    text_tokens = set(tokenize(text))
    keywords = objective.keywords or infer_keywords(objective.text, limit=6)
    normalized = tuple(dict.fromkeys(keyword.lower() for keyword in keywords if keyword.strip()))
    matched = tuple(keyword for keyword in normalized if keyword in text_tokens or keyword in text.lower())
    missing = tuple(keyword for keyword in normalized if keyword not in matched)
    coverage = 1.0 if not normalized else len(matched) / len(normalized)
    return ObjectiveCoverage(
        objective=objective,
        matched_keywords=matched,
        missing_keywords=missing,
        coverage=coverage,
    )


def _grade_criterion(submission: str, criterion: RubricCriterion) -> CriterionGrade:
    tokens = set(tokenize(submission))
    keywords = criterion.keywords or infer_keywords(criterion.description, limit=7)
    normalized = tuple(dict.fromkeys(keyword.lower() for keyword in keywords if keyword.strip()))
    matched = tuple(keyword for keyword in normalized if keyword in tokens or keyword in submission.lower())
    missing = tuple(keyword for keyword in normalized if keyword not in matched)
    coverage = 1.0 if not normalized else len(matched) / len(normalized)
    earned = _round_to_half(criterion.points * _score_curve(coverage, submission))
    evidence = _evidence_sentences(submission, matched)
    comment = _criterion_comment(coverage)
    return CriterionGrade(
        criterion=criterion,
        earned=min(criterion.points, earned),
        possible=criterion.points,
        matched_keywords=matched,
        missing_keywords=missing,
        evidence=evidence,
        comment=comment,
    )


def _score_curve(coverage: float, submission: str) -> float:
    length_factor = min(1.0, max(0.55, len(tokenize(submission)) / 80))
    if coverage >= 0.85:
        base = 1.0
    elif coverage >= 0.65:
        base = 0.82
    elif coverage >= 0.45:
        base = 0.62
    elif coverage >= 0.25:
        base = 0.38
    elif coverage > 0:
        base = 0.2
    else:
        base = 0.0
    return base * length_factor


def _round_to_half(value: float) -> float:
    return round(value * 2) / 2


def _evidence_sentences(submission: str, matched_keywords: Iterable[str]) -> tuple[str, ...]:
    keywords = tuple(matched_keywords)
    evidence: list[str] = []
    for sentence in sentence_split(submission):
        lowered = sentence.lower()
        if any(keyword in lowered for keyword in keywords):
            evidence.append(sentence)
    return tuple(evidence[:3])


def _criterion_comment(coverage: float) -> str:
    if coverage >= 0.85:
        return "Clear evidence for this criterion."
    if coverage >= 0.65:
        return "Mostly present, with a few details to tighten."
    if coverage >= 0.45:
        return "Partially present, but key explanation is thin."
    if coverage > 0:
        return "Limited evidence; likely needs substantial revision."
    return "No direct evidence found for this criterion."


def _confidence_label(grades: Iterable[CriterionGrade], submission: str) -> str:
    grade_list = tuple(grades)
    possible_keywords = sum(len(grade.matched_keywords) + len(grade.missing_keywords) for grade in grade_list)
    matched_keywords = sum(len(grade.matched_keywords) for grade in grade_list)
    coverage = 0 if possible_keywords == 0 else matched_keywords / possible_keywords
    word_count = len(tokenize(submission))
    if word_count < 25:
        return "Low - submission is short, so a human should inspect closely"
    if coverage >= 0.65:
        return "High - rubric evidence is visible in the answer"
    if coverage >= 0.35:
        return "Medium - some rubric evidence is visible"
    return "Low - rubric evidence is sparse"


def _student_feedback(grades: tuple[CriterionGrade, ...], percentage: int) -> str:
    strongest = max(grades, key=lambda grade: grade.earned / grade.possible if grade.possible else 0, default=None)
    weakest = min(grades, key=lambda grade: grade.earned / grade.possible if grade.possible else 0, default=None)
    if strongest is None or weakest is None:
        return "No rubric criteria were available."

    tone = "strong" if percentage >= 80 else "developing" if percentage >= 60 else "early"
    article = "an" if tone == "early" else "a"
    missing = ", ".join(weakest.missing_keywords[:3]) or "more explicit evidence"
    return (
        f"This is {article} {tone} answer overall. The clearest area is {strongest.criterion.name}. "
        f"The next improvement should be {weakest.criterion.name}: add {missing}, and connect it "
        "directly to the problem requirements."
    )


def _detail_bonus(explanation: str) -> float:
    tokens = tokenize(explanation)
    if len(tokens) < 20:
        return 0.65
    bonus = 1.0
    if re.search(r"\b(for example|e\.g\.|such as)\b", explanation.lower()):
        bonus += 0.05
    if re.search(r"\b(because|therefore|so that|as a result)\b", explanation.lower()):
        bonus += 0.05
    return min(1.1, bonus)


def _teaching_strengths(
    explanation: str,
    covered: Iterable[ObjectiveCoverage],
) -> tuple[str, ...]:
    strengths: list[str] = []
    covered_tuple = tuple(covered)
    if covered_tuple:
        strengths.append(f"You addressed {len(covered_tuple)} learning objective(s) with recognizable evidence.")
    if len(tokenize(explanation)) >= 50:
        strengths.append("Your explanation has enough detail to evaluate, not just a keyword mention.")
    if "example" in explanation.lower() or "such as" in explanation.lower():
        strengths.append("You used an example, which helps reveal whether the concept transfers.")
    return tuple(strengths[:3])


def _targeted_questions(
    missing: Iterable[ObjectiveCoverage],
    topic: str,
) -> tuple[str, ...]:
    questions: list[str] = []
    for item in missing:
        keyword = item.missing_keywords[0] if item.missing_keywords else "the core idea"
        questions.append(
            f"I am confused about {keyword}. Can you explain how it fits into {topic} without looking at notes?"
        )
    if not questions:
        questions.append(f"Can you give a new example of {topic} and explain why it works?")
    return tuple(questions[:3])


def _next_step(score: int, missing: tuple[ObjectiveCoverage, ...]) -> str:
    if score >= 85 and not missing:
        return "Move to transfer: ask the TA to apply the idea to a new scenario."
    if score >= 65:
        return "Ask one targeted follow-up, then re-score the explanation."
    return "Have the TA reteach the missing objectives using a concrete example."


def _objective_lines(objectives: Iterable[LearningObjective]) -> str:
    return "\n".join(f"{index}. {objective.text}" for index, objective in enumerate(objectives, start=1))


def _rubric_lines(objectives: Iterable[LearningObjective], total_points: int = 10) -> str:
    objective_list = tuple(objectives)
    if not objective_list:
        return "- Conceptual correctness: 6 pts\n- Clarity and evidence: 4 pts"
    points_each = total_points / len(objective_list)
    return "\n".join(
        f"- Objective {objective.objective_id}: {points_each:g} pts - {objective.text}"
        for objective in objective_list
    )


def _examples_block(examples: Iterable[str]) -> str:
    example_list = tuple(examples)
    if not example_list:
        return "No examples supplied."
    return "\n".join(f"- {example}" for example in example_list)


def _generate_assignment(
    topic: str,
    objectives: tuple[LearningObjective, ...],
    examples: tuple[str, ...],
) -> str:
    return (
        f"# Assignment: Teach and Apply {topic}\n\n"
        "## Learning Objectives\n"
        f"{_objective_lines(objectives)}\n\n"
        "## Student Task\n"
        f"Explain {topic} in your own words, solve one applied problem, and include a short reflection "
        "on the mistakes someone might make when learning it.\n\n"
        "## Requirements\n"
        "- Define the core concept without copying lecture notes.\n"
        "- Show one worked example.\n"
        "- Explain why each step is valid.\n"
        "- Identify one common misconception and correct it.\n\n"
        "## Instructor Examples\n"
        f"{_examples_block(examples)}\n\n"
        "## Marking Scheme\n"
        f"{_rubric_lines(objectives, total_points=20)}\n"
        "- Clarity, structure, and reflection: 4 pts\n"
    )


def _generate_lab(
    topic: str,
    objectives: tuple[LearningObjective, ...],
    examples: tuple[str, ...],
) -> str:
    return (
        f"# Lab: Investigating {topic}\n\n"
        "## Learning Objectives\n"
        f"{_objective_lines(objectives)}\n\n"
        "## Setup\n"
        f"Students work in pairs to build, test, and explain a small artifact related to {topic}.\n\n"
        "## Activities\n"
        "1. Predict what should happen before running anything.\n"
        "2. Build the smallest working version.\n"
        "3. Test one normal case and one edge case.\n"
        "4. Teach the result to a mock student in three minutes.\n\n"
        "## Examples to Adapt\n"
        f"{_examples_block(examples)}\n\n"
        "## Checkoff Questions\n"
        "- What is the most important idea in this lab?\n"
        "- What would break if one assumption changed?\n"
        "- How would you explain the result to someone seeing it for the first time?\n\n"
        "## Marking Scheme\n"
        f"{_rubric_lines(objectives, total_points=12)}\n"
        "- Tests and edge-case reasoning: 4 pts\n"
        "- Explanation quality: 4 pts\n"
    )


def _generate_quiz(topic: str, objectives: tuple[LearningObjective, ...]) -> str:
    questions = []
    for index, objective in enumerate(objectives, start=1):
        keyword = objective.keywords[0] if objective.keywords else "the main idea"
        questions.append(
            f"{index}. Explain {keyword} in the context of {topic}, then apply it to a new example."
        )
    return (
        f"# Quiz: {topic}\n\n"
        "## Questions\n"
        f"{chr(10).join(questions)}\n\n"
        "## Marking Scheme\n"
        f"{_rubric_lines(objectives, total_points=10)}\n"
        "- Communication and precision: 2 pts\n"
    )


def _generate_lesson_plan(
    topic: str,
    objectives: tuple[LearningObjective, ...],
    examples: tuple[str, ...],
) -> str:
    return (
        f"# Lesson Plan: {topic}\n\n"
        "## Goals\n"
        f"{_objective_lines(objectives)}\n\n"
        "## Opening Check\n"
        f"Ask students to write a one-sentence explanation of {topic} before instruction begins.\n\n"
        "## Mini Lesson\n"
        "1. Introduce the concept with a concrete example.\n"
        "2. Contrast a correct and incorrect explanation.\n"
        "3. Have students teach the idea back to a partner.\n\n"
        "## Practice\n"
        f"{_examples_block(examples)}\n\n"
        "## Exit Ticket\n"
        "- What part of the concept still feels unclear?\n"
        "- Give one example where the concept applies.\n"
        "- Explain one mistake you now know how to avoid.\n\n"
        "## Assessment Rubric\n"
        f"{_rubric_lines(objectives, total_points=10)}\n"
    )

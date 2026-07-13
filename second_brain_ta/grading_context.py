from __future__ import annotations

import re
from dataclasses import replace

from .models import GradingContext, RubricCriterion


def build_grading_context(fields: dict[str, str], text: str) -> tuple[GradingContext, str]:
    normalized = {_normalize_key(key): value for key, value in fields.items()}
    scheme = _first_field(normalized, ("scheme", "rubric", "marking", "markingscheme", "gradingscheme"))
    scheme = scheme or _labeled_section(text, ("scheme", "rubric", "marking scheme", "grading scheme", "criteria"))

    examples_text = _first_field(normalized, ("examples", "example", "markedexamples", "samplegrades"))
    examples_text = examples_text or _labeled_section(text, ("examples", "marked examples", "sample grades"))

    weights_text = _first_field(normalized, ("weights", "weighting", "marks"))
    weights_text = weights_text or _labeled_section(text, ("weights", "weighting", "marks"))

    image_text = _first_field(normalized, ("image", "images", "rubricimage", "rubricimages"))
    image_text = image_text or _labeled_section(text, ("image", "images", "rubric image", "rubric images"))

    submission = _first_field(normalized, ("student", "answer", "submission", "studentanswer"))
    submission = submission or _labeled_section(text, ("student", "answer", "submission", "student answer"))
    if not submission and not _has_context_label(text):
        submission = text.strip()

    return (
        GradingContext(
            scheme=scheme.strip(),
            marked_examples=_split_examples(examples_text),
            weights=parse_weight_items(weights_text),
            image_references=_split_list(image_text),
        ),
        submission.strip(),
    )


def prepare_rubric_for_grading(
    rubric: tuple[RubricCriterion, ...],
    context: GradingContext | None = None,
) -> tuple[RubricCriterion, ...]:
    context = context or GradingContext()
    criteria = tuple(rubric)
    if context.weights:
        criteria = _apply_weights(criteria, context.weights) or _criteria_from_weights(context.weights)
    if criteria:
        return criteria
    return _default_stem_rubric()


def format_grading_context_for_prompt(context: GradingContext | None) -> str:
    if context is None or not context.has_guidance:
        return "No pasted grading scheme, marked examples, weights, or rubric images were supplied."
    parts: list[str] = []
    if context.scheme:
        parts.append(f"Supplied grading scheme:\n{context.scheme}")
    if context.weights:
        parts.append("Weights:\n" + "\n".join(f"- {name}: {value:g}" for name, value in context.weights))
    if context.marked_examples:
        parts.append("Marked examples:\n" + "\n\n".join(context.marked_examples))
    if context.image_references:
        parts.append("Rubric image references/descriptions:\n" + "\n".join(context.image_references))
    return "\n\n".join(parts)


def parse_weight_items(text: str) -> tuple[tuple[str, float], ...]:
    weights: list[tuple[str, float]] = []
    for chunk in re.split(r",|;|\n|\|", text or ""):
        cleaned = chunk.strip()
        if not cleaned:
            continue
        match = re.match(r"(.+?)\s*(?:=|:|-)\s*(\d+(?:\.\d+)?)\s*(?:%|pts?|points?)?$", cleaned, re.I)
        if not match:
            match = re.match(r"(.+?)\s+(\d+(?:\.\d+)?)\s*(?:%|pts?|points?)?$", cleaned, re.I)
        if match:
            weights.append((match.group(1).strip(), float(match.group(2))))
    return tuple(weights)


def _apply_weights(
    criteria: tuple[RubricCriterion, ...],
    weights: tuple[tuple[str, float], ...],
) -> tuple[RubricCriterion, ...]:
    if not criteria:
        return ()
    scaled = _scale_weights(weights, total=sum(item.points for item in criteria) or 100.0)
    if len(scaled) == len(criteria) and not any(_find_weight(item.name, scaled) for item in criteria):
        return tuple(replace(item, points=scaled[index][1]) for index, item in enumerate(criteria))
    updated: list[RubricCriterion] = []
    changed = False
    for item in criteria:
        value = _find_weight(item.name, scaled)
        if value is None:
            updated.append(item)
        else:
            updated.append(replace(item, points=value))
            changed = True
    return tuple(updated) if changed else criteria


def _criteria_from_weights(weights: tuple[tuple[str, float], ...]) -> tuple[RubricCriterion, ...]:
    return tuple(
        RubricCriterion(name=name, points=value, description=f"Award credit for {name}.", keywords=_keywords(name))
        for name, value in _scale_weights(weights, total=100.0)
    )


def _scale_weights(weights: tuple[tuple[str, float], ...], total: float) -> tuple[tuple[str, float], ...]:
    raw_total = sum(value for _, value in weights) or 1.0
    if raw_total <= 1.5:
        scale = total
    elif abs(raw_total - total) <= 0.01:
        scale = 1.0
    else:
        scale = total / raw_total
    return tuple((name, round(value * scale, 2)) for name, value in weights)


def _default_stem_rubric() -> tuple[RubricCriterion, ...]:
    return (
        RubricCriterion("Conceptual correctness", 45, "Core STEM ideas are correct and relevant.", ("correct", "concept", "principle")),
        RubricCriterion("Process and reasoning", 30, "Work, logic, or mechanism is explained clearly.", ("because", "step", "reasoning")),
        RubricCriterion("Evidence or example", 15, "Uses a relevant example, calculation, diagram, or observation.", ("example", "evidence", "calculation")),
        RubricCriterion("Clarity", 10, "Answer is understandable enough to follow.", ("clear", "explain", "answer")),
    )


def _find_weight(name: str, weights: tuple[tuple[str, float], ...]) -> float | None:
    name_key = _slug(name)
    for weight_name, value in weights:
        weight_key = _slug(weight_name)
        if name_key == weight_key or name_key in weight_key or weight_key in name_key:
            return value
    return None


def _labeled_section(text: str, labels: tuple[str, ...]) -> str:
    all_labels = (
        "scheme", "rubric", "marking scheme", "grading scheme", "criteria",
        "weights", "weighting", "marks", "examples", "marked examples",
        "sample grades", "image", "images", "rubric image", "rubric images",
        "student", "answer", "submission", "student answer",
    )
    pattern = "|".join(re.escape(label) for label in sorted(all_labels, key=len, reverse=True))
    matches = list(re.finditer(rf"(?im)^\s*({pattern})\s*:\s*", text or ""))
    wanted = {_normalize_key(label) for label in labels}
    for index, match in enumerate(matches):
        if _normalize_key(match.group(1)) not in wanted:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        return text[match.end():end].strip()
    return ""


def _has_context_label(text: str) -> bool:
    return bool(re.search(r"(?im)^\s*(scheme|rubric|grading scheme|weights|examples|image)\s*:", text or ""))


def _first_field(fields: dict[str, str], names: tuple[str, ...]) -> str:
    for name in names:
        value = fields.get(_normalize_key(name), "")
        if value:
            return value
    return ""


def _split_examples(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in re.split(r"\s*\|\|\s*|\n\s*---+\s*\n", text or "") if part.strip())


def _split_list(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in re.split(r",|;|\n", text or "") if part.strip())


def _keywords(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(re.findall(r"[a-z0-9]+", text.lower())))[:6]


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _slug(text: str) -> str:
    return _normalize_key(text)

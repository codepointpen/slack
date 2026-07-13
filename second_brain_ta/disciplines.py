from __future__ import annotations

DISCIPLINE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "stem": (
        "Explain the core mechanism or principle.",
        "Walk through a concrete example step by step.",
        "Describe a common mistake and how to avoid it.",
    ),
    "cs": (
        "Explain the core mechanism or principle.",
        "Walk through a concrete example step by step.",
        "Describe a common mistake and how to avoid it.",
    ),
    "biology": (
        "Define the process or structure in plain language.",
        "Connect the idea to a real organism or experiment.",
        "Explain one misconception students often hold.",
    ),
    "chemistry": (
        "Describe the underlying model or reaction principle.",
        "Use a specific example to show how the idea applies.",
        "Identify a common error in reasoning or notation.",
    ),
    "physics": (
        "State the physical principle and its conditions.",
        "Solve or sketch a simple example with reasoning.",
        "Explain what breaks if an assumption is wrong.",
    ),
    "humanities": (
        "State a clear claim about the topic.",
        "Support the claim with specific evidence.",
        "Address a plausible counterargument or alternative view.",
    ),
    "history": (
        "State a clear claim about causes, effects, or significance.",
        "Support the claim with specific historical evidence.",
        "Acknowledge complexity or an alternative interpretation.",
    ),
    "arts": (
        "Describe the technique, element, or style involved.",
        "Analyze one concrete work or example.",
        "Connect the idea to historical or cultural context.",
    ),
    "writing": (
        "State the main argument or purpose clearly.",
        "Use specific textual evidence to support the point.",
        "Explain how structure or language shapes meaning.",
    ),
    "general": (
        "Explain the core idea in your own words.",
        "Give a concrete example that demonstrates the idea.",
        "Describe a common mistake and how to avoid it.",
    ),
}

DISCIPLINE_ALIASES: dict[str, str] = {
    "computer-science": "cs",
    "programming": "cs",
    "science": "stem",
    "engineering": "stem",
    "math": "stem",
    "mathematics": "stem",
    "english": "writing",
    "literature": "humanities",
    "art": "arts",
    "fine-arts": "arts",
    "social-science": "humanities",
    "psychology": "humanities",
}

STEM_DISCIPLINES = {"stem", "cs", "biology", "chemistry", "physics"}
NON_STEM_DISCIPLINES = {"humanities", "history", "arts", "writing"}


def normalize_discipline(discipline: str | None) -> str | None:
    if not discipline:
        return None
    key = discipline.strip().lower().replace("_", "-")
    key = key.replace(" ", "-")
    if not key:
        return None
    return DISCIPLINE_ALIASES.get(key, key)


def discipline_objective_templates(discipline: str | None) -> tuple[str, ...]:
    normalized = normalize_discipline(discipline) or "general"
    return DISCIPLINE_TEMPLATES.get(normalized, DISCIPLINE_TEMPLATES["general"])


def is_supported_stem_discipline(discipline: str | None) -> bool:
    normalized = normalize_discipline(discipline)
    if normalized is None:
        return True
    return normalized in STEM_DISCIPLINES and normalized not in NON_STEM_DISCIPLINES

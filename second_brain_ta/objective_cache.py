from __future__ import annotations

import json
from pathlib import Path

from .core import _normalize_topic_key, objectives_from_text
from .disciplines import normalize_discipline
from .models import LearningObjective


def _cache_key(topic: str, discipline: str | None) -> str:
    topic_key = _normalize_topic_key(topic)
    discipline_key = normalize_discipline(discipline) or "general"
    return f"{discipline_key}:{topic_key}"


def objectives_are_valid(objectives: tuple[LearningObjective, ...]) -> bool:
    return bool(objectives) and all(
        len(objective.text.strip()) > 15 and objective.text.strip() not in {"...", "…"}
        for objective in objectives
    )


class ObjectiveCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, topic: str, discipline: str | None = None) -> tuple[LearningObjective, ...] | None:
        data = self._read()
        entry = data.get(_cache_key(topic, discipline))
        if not entry:
            return None

        structured = entry.get("objectives")
        if isinstance(structured, list) and structured and isinstance(structured[0], dict):
            objectives = tuple(
                LearningObjective(
                    objective_id=str(item.get("id", index + 1)),
                    text=str(item["text"]),
                    keywords=tuple(str(keyword) for keyword in item.get("keywords", ())),
                    weight=float(item.get("weight", 1.0)),
                )
                for index, item in enumerate(structured, start=1)
                if item.get("text")
            )
            if objectives_are_valid(objectives):
                return objectives
            return None

        legacy_objectives = entry.get("objective_texts") or entry.get("objectives")
        if isinstance(legacy_objectives, list):
            objectives = objectives_from_text("\n".join(str(item) for item in legacy_objectives))
            return objectives if objectives_are_valid(objectives) else None
        return None

    def put(
        self,
        topic: str,
        objectives: tuple[LearningObjective, ...],
        discipline: str | None = None,
    ) -> None:
        data = self._read()
        data[_cache_key(topic, discipline)] = {
            "topic": topic,
            "discipline": normalize_discipline(discipline) or "general",
            "objectives": [
                {
                    "id": objective.objective_id,
                    "text": objective.text,
                    "keywords": list(objective.keywords),
                    "weight": objective.weight,
                }
                for objective in objectives
            ],
        }
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _read(self) -> dict:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

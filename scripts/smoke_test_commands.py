"""Smoke-test all Second Brain TA commands (rules backend, no API calls)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from second_brain_ta.agent import SecondBrainTA
from second_brain_ta.backends.rules import RuleBasedBackend
from second_brain_ta.core import load_objective_catalog, load_rubric

COMMANDS = [
    ("help", "help", ["Second Brain TA commands"]),
    ("teach recursion", "teach recursion :: A recursive function needs a base case and recursive case.", ["Mastery score", "recursion"]),
    ("teach arts", "teach chiaroscuro :: discipline=arts; Caravaggio used dramatic light-dark contrast.", ["Mastery score", "chiaroscuro"]),
    ("teach discipline prefix", "teach discipline=chemistry pH :: pH measures acidity from 0 to 14.", ["Mastery score", "pH"]),
    ("grade recursion", "grade :: The function has a base case and calls itself on a smaller input.", ["Suggested score", "Rubric"]),
    ("grade biology", "grade :: discipline=biology; topic=mitosis; The cell duplicates chromosomes before dividing.", ["Suggested score"]),
    ("generate lab", "generate lab :: topic=recursion; objectives=base case, recursive case", ["Lab:", "Marking Scheme"]),
    ("generate lesson", "generate lesson :: topic=photosynthesis; discipline=biology; objectives=light, chlorophyll", ["Lesson Plan", "photosynthesis"]),
    ("rubric alias", "rubric mitosis", ["Assignment", "mitosis"]),
]


def main() -> int:
    catalog = load_objective_catalog(ROOT / "samples" / "learning_objectives.json")
    rubric = load_rubric(ROOT / "samples" / "rubric.json")
    agent = SecondBrainTA(catalog, rubric, backend=RuleBasedBackend(catalog))

    failed = 0
    for name, command, must_contain in COMMANDS:
        try:
            response = agent.handle(command)
        except Exception as error:
            print(f"FAIL {name}: {error}")
            failed += 1
            continue
        missing = [token for token in must_contain if token not in response]
        if missing:
            print(f"FAIL {name}: missing {missing}")
            print(response[:300])
            failed += 1
        else:
            print(f"OK   {name}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

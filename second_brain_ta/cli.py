from __future__ import annotations

import argparse
from pathlib import Path

from .agent import SecondBrainTA
from .env_loader import load_dotenv

load_dotenv()
from .core import (
    evaluate_teaching,
    format_grade_report,
    format_teaching_evaluation,
    generate_course_artifact,
    grade_submission,
    load_learning_objectives,
    load_rubric,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Second Brain TA local demo CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("help", help="Show Slack command examples")

    teach = subparsers.add_parser("teach", help="Evaluate a TA explanation")
    teach.add_argument("--topic", required=True)
    teach.add_argument("--text", required=True)
    teach.add_argument("--objectives", default="samples/learning_objectives.json")

    grade = subparsers.add_parser("grade", help="Grade a student answer with a rubric")
    grade.add_argument("--submission", required=True)
    grade.add_argument("--rubric", default="samples/rubric.json")

    generate = subparsers.add_parser("generate", help="Generate a course artifact")
    generate.add_argument("--kind", required=True, choices=["assignment", "lab", "quiz", "lesson"])
    generate.add_argument("--topic", required=True)
    generate.add_argument("--objectives", default="samples/learning_objectives.json")

    chat = subparsers.add_parser("chat", help="Run a one-shot Slack-style command locally")
    chat.add_argument("message", nargs="+")

    args = parser.parse_args()
    if args.command == "help":
        print(SecondBrainTA.from_environment().help_text())
    elif args.command == "teach":
        objectives = load_learning_objectives(args.objectives, topic=args.topic)
        result = evaluate_teaching(args.text, objectives, topic=args.topic)
        print(format_teaching_evaluation(result))
    elif args.command == "grade":
        submission = Path(args.submission).read_text(encoding="utf-8")
        rubric = load_rubric(args.rubric)
        report = grade_submission(submission, rubric)
        print(format_grade_report(report))
    elif args.command == "generate":
        objectives = load_learning_objectives(args.objectives, topic=args.topic)
        print(generate_course_artifact(args.kind, args.topic, objectives))
    elif args.command == "chat":
        agent = SecondBrainTA.from_environment()
        print(agent.handle(" ".join(args.message)))


if __name__ == "__main__":
    main()


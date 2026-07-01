# Second Brain TA!

Second Brain TA is a Slack-native teaching assistant agent for instructors and TAs.
It has three demo-ready workflows:

- Mock student mode: the agent asks to be taught, then evaluates whether the TA hit the learning objectives.
- Rubric-aware grading: the agent suggests a score, evidence, missing concepts, and feedback from a marking scheme.
- Course artifact generation: the agent drafts assignments, labs, quizzes, lesson plans, and marking schemes from objectives.

The core engine is dependency-free Python so you can run and test it locally. The Slack app wrapper uses Bolt for Python, matching Slack's current agent quickstart path.

## Quick Start

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[slack]"
```

Run the local CLI demo:

```powershell
python -m second_brain_ta.cli help
python -m second_brain_ta.cli teach --topic "recursion" --text "Recursion solves a problem by calling the same function on a smaller input. A base case stops the calls, and the recursive case reduces the problem until it reaches that base case."
python -m second_brain_ta.cli grade --submission samples/sample_submission.txt --rubric samples/rubric.json
python -m second_brain_ta.cli generate --kind lab --topic "recursion" --objectives samples/learning_objectives.json
```

## Slack Setup

The official Slack agent quickstart uses the Slack CLI command `slack create agent` and supports Bolt for Python. This repo provides a Bolt app that you can run with Socket Mode for the hackathon sandbox.

1. Install the Slack CLI and log in:

```powershell
slack login
```

2. Create a Slack app from `manifest.json` or copy the manifest into your app settings.

3. Create `.env` from `.env.example`:

```powershell
Copy-Item .env.example .env
```

4. Fill in:

```text
SLACK_BOT_TOKEN=xoxb-...
SLACK_APP_TOKEN=xapp-...
```

5. Run the app:

```powershell
python -m second_brain_ta.slack_bolt_app
```

Try these in Slack:

```text
@Second Brain TA teach recursion :: Recursion needs a base case and a recursive step that makes progress toward the base case.
@Second Brain TA grade :: The function calls itself, but it forgets to describe the base case.
@Second Brain TA generate lab :: topic=recursion; objectives=base case, recursive case, stack frames
/second-brain-ta help
```

## Hackathon Positioning

Track recommendation: Slack Agent for Good.

Impact statement:

Second Brain TA helps universities and schools improve feedback quality by training TAs with mock-student interactions, making rubric application more consistent, and helping instructors create objective-aligned course materials faster.

## Architecture

```mermaid
flowchart LR
    U["Professor or TA in Slack"] --> A["Second Brain TA Slack Agent"]
    A --> B["Bolt for Python Listener"]
    B --> E["Education Engine"]
    E --> T["Mock Student Evaluator"]
    E --> G["Rubric Grading Assistant"]
    E --> C["Course Artifact Generator"]
    E --> S["Course Samples and Rubrics"]
    B --> W["Slack Web API"]
```

The same diagram is available in `architecture.mmd` for the submission.

## Privacy and Safety Notes

- Treat outputs as recommendations. A human instructor or TA should approve final grades.
- Avoid sending student names, IDs, or private details in hackathon demos.
- Use anonymized submissions and sample rubrics during judging.

## Project Layout

```text
second_brain_ta/
  agent.py           Slack/CLI command router
  core.py            Teaching, grading, and generation logic
  models.py          Dataclasses for rubrics, objectives, and results
  slack_bolt_app.py  Slack Bolt app entrypoint
  cli.py             Local demo commands
samples/
  learning_objectives.json
  rubric.json
  sample_submission.txt
tests/
  test_core.py
manifest.json
architecture.mmd
```


from __future__ import annotations

import os
import re
from pathlib import Path

from .agent import SecondBrainTA


def _load_dotenv() -> None:
    env_path = Path(".env")
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


_load_dotenv()

try:
    from slack_bolt import App
    from slack_bolt.adapter.socket_mode import SocketModeHandler
except ImportError as exc:  # pragma: no cover - depends on optional Slack install
    raise SystemExit(
        "Missing Slack dependencies. Install them with: pip install -e \".[slack]\""
    ) from exc


agent = SecondBrainTA.from_environment()
app = App(token=os.environ.get("SLACK_BOT_TOKEN"))


@app.event("app_home_opened")
def publish_home(client, event, logger):  # pragma: no cover - Slack runtime path
    try:
        client.views_publish(
            user_id=event["user"],
            view={
                "type": "home",
                "blocks": [
                    {
                        "type": "header",
                        "text": {"type": "plain_text", "text": "Second Brain TA"},
                    },
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                "Teach me a concept, grade a sample answer, or generate a course artifact. "
                                "I will keep the instructor or TA in the loop."
                            ),
                        },
                    },
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                "*Try:*\n"
                                "`teach recursion :: A recursive function needs a base case...`\n"
                                "`grade :: The answer mentions calls but not a base case.`\n"
                                "`generate lab :: topic=recursion; objectives=base case, recursive case`"
                            ),
                        },
                    },
                ],
            },
        )
    except Exception as error:
        logger.exception("Failed to publish app home: %s", error)


@app.event("app_mention")
def handle_app_mention(event, say, client, logger):  # pragma: no cover - Slack runtime path
    thread_ts = event.get("thread_ts") or event.get("ts")
    text = _strip_bot_mention(event.get("text", ""))
    _react(client, event, "eyes", logger)
    response = agent.handle(text)
    say(text=response, thread_ts=thread_ts)


@app.event("message")
def handle_dm_message(event, say, logger):  # pragma: no cover - Slack runtime path
    if event.get("subtype") or event.get("bot_id"):
        return
    if event.get("channel_type") != "im":
        return
    thread_ts = event.get("thread_ts") or event.get("ts")
    response = agent.handle(event.get("text", ""))
    say(text=response, thread_ts=thread_ts)


@app.command("/second-brain-ta")
def handle_slash_command(ack, respond, command):  # pragma: no cover - Slack runtime path
    ack()
    response = agent.handle(command.get("text", "help"))
    respond(response)


def _strip_bot_mention(text: str) -> str:
    return re.sub(r"<@[A-Z0-9]+>", "", text).strip()


def _react(client, event, name: str, logger) -> None:
    if event.get("thread_ts"):
        return
    try:
        client.reactions_add(channel=event["channel"], timestamp=event["ts"], name=name)
    except Exception as error:
        logger.debug("Could not add reaction: %s", error)


def main() -> None:
    app_token = os.environ.get("SLACK_APP_TOKEN")
    if not app_token:
        raise SystemExit("Set SLACK_APP_TOKEN in .env to run Socket Mode.")
    SocketModeHandler(app, app_token).start()


if __name__ == "__main__":
    main()


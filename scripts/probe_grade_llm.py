import json
import os
import re
import urllib.request

from second_brain_ta.env_loader import load_dotenv

load_dotenv()
key = os.environ["OPENAI_API_KEY"]
base = os.environ["OPENAI_BASE_URL"]
model = os.environ["OPENAI_MODEL"]
system = (
    'Output only JSON: {"percentage":0,"feedback":"","criteria":'
    '[{"name":"","earned":0,"possible":0,"comment":""}]}'
)
user = (
    "Grade this mitosis answer (0-100): "
    "The cell duplicates chromosomes before dividing into two daughter cells."
)
payload = {
    "model": model,
    "temperature": 0.1,
    "max_tokens": 1500,
    "messages": [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ],
}
req = urllib.request.Request(
    f"{base}/chat/completions",
    data=json.dumps(payload).encode(),
    headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "second-brain-ta/0.1",
    },
    method="POST",
)
with urllib.request.urlopen(req, timeout=120) as resp:
    body = json.loads(resp.read())
msg = body["choices"][0]["message"]
text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or "")
print("model used:", body.get("model"))
print("content len:", len(msg.get("content") or ""))
print("reasoning len:", len(msg.get("reasoning") or ""))
for match in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL):
    try:
        obj = json.loads(match.group())
        if "criteria" in obj or "percentage" in obj:
            print("FOUND JSON:", json.dumps(obj)[:300])
            break
    except json.JSONDecodeError:
        continue
else:
    print("no json found")
    print("tail:", repr(text[-500:]))

import httpx
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding="utf-8")

api_key = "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"
headers = {"Authorization": f"Bearer {api_key}"}

prompt = Path("prompt/ivan_response_generation.txt").read_text(encoding="utf-8")

payload = {
    "model": "nvidia/nemotron-3.5-lightning:free",
    "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": "What is Nav's LinkedIn?"}
    ]
}

r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=60.0)
print(r.status_code)
if r.status_code == 200:
    print(r.json()["choices"][0]["message"]["content"])
else:
    print(r.text)

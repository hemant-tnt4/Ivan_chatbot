import httpx

key = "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"
m = "nvidia/nemotron-3.5-lightning:free"

resp = httpx.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={
        "model": m,
        "messages": [
            {"role": "user", "content": "What is 2+2? Answer simply."}
        ],
        "max_tokens": 1000,
    },
    timeout=30.0
)
print("Status:", resp.status_code)
choice = resp.json()["choices"][0]
print("Content:", choice["message"].get("content"))
print("Reasoning length:", len(choice["message"].get("reasoning") or ""))

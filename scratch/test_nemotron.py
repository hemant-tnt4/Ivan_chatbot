import httpx

key = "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"
resp = httpx.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={
        "model": "nvidia/nemotron-3.5-lightning:free",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 50,
    },
    timeout=25.0
)
print("Status:", resp.status_code)
print("JSON:", resp.json())

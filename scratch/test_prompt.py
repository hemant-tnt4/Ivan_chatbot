import httpx

key = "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"
m = "nvidia/nemotron-3-super-120b-a12b:free"
resp = httpx.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={
        "model": m,
        "messages": [
            {"role": "system", "content": "You are Ivan, an AI assistant representing Nav Thethi. Return markdown links."},
            {"role": "user", "content": "What is Nav's LinkedIn?"}
        ],
        "max_tokens": 150,
    },
    timeout=30.0
)
print("Status:", resp.status_code)
print("JSON:", resp.json())

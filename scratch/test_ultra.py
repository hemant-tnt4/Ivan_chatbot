import httpx

key = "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"
m = "nvidia/nemotron-3-ultra-550b-a55b:free"
resp = httpx.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={
        "model": m,
        "messages": [{"role": "user", "content": "What is 2+2? Answer in one word."}],
        "max_tokens": 100,
    },
    timeout=20.0
)
print("Ultra status:", resp.status_code)
if resp.status_code == 200:
    msg = resp.json()["choices"][0]["message"]
    print("Content:", repr(msg.get("content")))

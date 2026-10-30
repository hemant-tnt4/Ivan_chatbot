import httpx

key = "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"
models = [
    "nvidia/nemotron-3.5-lightning:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemini-2.0-flash-exp:free",
    "mistralai/mistral-7b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
    "meta-llama/llama-3.1-8b-instruct:free",
]

for m in models:
    try:
        resp = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": m,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 10,
            },
            timeout=15.0
        )
        print(f"Model {m}: {resp.status_code}")
        if resp.status_code == 200:
            print("Response:", resp.json()["choices"][0]["message"]["content"][:50])
            break
        else:
            print("Error:", resp.text[:100])
    except Exception as e:
        print(f"Model {m} exception: {e}")

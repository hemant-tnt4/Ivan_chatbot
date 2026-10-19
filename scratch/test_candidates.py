import httpx

key = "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"
candidates = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "liquid/lfm-2.5-2.6b:free",
    "nvidia/nemotron-3.5-lightning:free",
]

for m in candidates:
    try:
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
        print(f"--- Model: {m} (Status: {resp.status_code}) ---")
        if resp.status_code == 200:
            msg = resp.json()["choices"][0]["message"]
            print("Content:", repr(msg.get("content")))
            print("Reasoning:", repr(msg.get("reasoning"))[:60] if msg.get("reasoning") else None)
        else:
            print("Error:", resp.text[:100])
    except Exception as e:
        print(f"Exception on {m}: {e}")

import httpx

key = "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"
models = [
    "liquid/lfm-2.5-2.6b:free",
    "thinkingmachines/inkling-small:free",
    "poolside/laguna-s-2.1:free",
    "cohere/north-mini-code:free",
    "dots-studio/dots-3-note-preview:free",
    "apodex/apodex-1.1-mini:free",
]

for m in models:
    try:
        resp = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": m,
                "messages": [{"role": "user", "content": "Hello! Reply with 'OK'."}],
                "max_tokens": 100,
            },
            timeout=15.0
        )
        if resp.status_code == 200:
            c = resp.json()["choices"][0]["message"].get("content")
            print(f"Model {m}: Content = {repr(c)}")
        else:
            print(f"Model {m}: Status {resp.status_code}")
    except Exception as e:
        print(f"Model {m}: Exception {e}")

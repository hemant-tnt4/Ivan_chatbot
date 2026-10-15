import httpx

api_key = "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"
headers = {"Authorization": f"Bearer {api_key}"}

candidates = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "dots-studio/dots-3-note-preview:free",
    "liquid/lfm-2.5-2.6b:free",
    "cohere/north-mini-code:free",
    "poolside/laguna-s-2.1:free",
]

for model in candidates:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Return the single word: OK"}]
    }
    try:
        r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload, timeout=15.0)
        if r.status_code == 200:
            print(f"[SUCCESS] {model}: {r.json()['choices'][0]['message']['content'].strip()}")
        else:
            print(f"[FAIL {r.status_code}] {model}: {r.text[:100]}")
    except Exception as e:
        print(f"[ERROR] {model}: {e}")

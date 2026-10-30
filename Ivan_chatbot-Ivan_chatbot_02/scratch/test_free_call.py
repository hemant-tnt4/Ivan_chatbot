import httpx

api_key = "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"
headers = {"Authorization": f"Bearer {api_key}"}

payload = {
    "model": "openrouter/free",
    "messages": [{"role": "user", "content": "Hello! Say hi in 3 words."}]
}

r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
print(r.status_code, r.text)

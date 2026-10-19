import httpx

api_key = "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"
headers = {"Authorization": f"Bearer {api_key}"}

payload = {
    "model": "openrouter/free",
    "messages": [
        {"role": "system", "content": "You are Ivan, Nav Thethi's AI executive assistant. When asked about Nav's LinkedIn, return [Nav Thethi on LinkedIn](https://www.linkedin.com/in/navthethi/)."},
        {"role": "user", "content": "What is Nav's LinkedIn?"}
    ]
}

r = httpx.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
print(r.status_code)
if r.status_code == 200:
    print(r.json()["choices"][0]["message"]["content"])
else:
    print(r.text)

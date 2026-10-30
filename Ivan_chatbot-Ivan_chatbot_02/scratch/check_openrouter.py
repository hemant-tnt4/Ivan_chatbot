import httpx

api_key = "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"
r = httpx.get("https://openrouter.ai/api/v1/auth/key", headers={"Authorization": f"Bearer {api_key}"})
print("Auth Key Status:", r.status_code, r.text)

r2 = httpx.get("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {api_key}"})
print("Credits Status:", r2.status_code, r2.text)

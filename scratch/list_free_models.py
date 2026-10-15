import httpx

resp = httpx.get("https://openrouter.ai/api/v1/models")
data = resp.json().get("data", [])
free_models = [m["id"] for m in data if m["id"].endswith(":free")]
print("Free models available:", len(free_models))
for fm in free_models:
    print("-", fm)

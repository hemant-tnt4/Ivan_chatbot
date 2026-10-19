import httpx

r = httpx.get("https://openrouter.ai/api/v1/models")
data = r.json()
free_models = [m["id"] for m in data.get("data", []) if ":free" in m["id"] or m.get("pricing", {}).get("prompt") == "0"]
print(f"Total free models: {len(free_models)}")
for m in sorted(free_models)[:30]:
    print(" -", m)

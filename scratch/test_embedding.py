import httpx

key = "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"
resp = httpx.post(
    "https://openrouter.ai/api/v1/embeddings",
    headers={"Authorization": f"Bearer {key}"},
    json={
        "model": "openai/text-embedding-3-small",
        "input": "test embedding",
    },
    timeout=20.0
)
print("Embedding status:", resp.status_code)
print("Body:", resp.text[:150])

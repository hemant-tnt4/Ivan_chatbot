import urllib.request
import json

api_key = ""
with open(".env", "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("IVAN_API_KEY="):
            api_key = line.split("=", 1)[1].strip("\"' \n")

queries = [
    "Where can I take the assessment?",
    "what is the latest epsidode of ctmc",
    "Where can I read about digital disruption being one of the greatest opportunities?"
]

for q in queries:
    print(f"\n==================== QUERY: {q} ====================")
    req = urllib.request.Request(
        "http://localhost:8001/api/v1/chat",
        data=json.dumps({"question": q}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Ivan-API-Key": api_key}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        print("ANSWER:\n" + data.get("answer", ""))

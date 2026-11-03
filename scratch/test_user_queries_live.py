import urllib.request
import json
import os

api_key = ""
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
with open(env_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line.startswith("IVAN_API_KEY="):
            api_key = line.split("=", 1)[1].strip("\"' ")

queries = [
    "what is the most recent blog of nav is",
    "can you peovide me the link of the SMAF",
    "What is the webinar youtube link?"
]

for q in queries:
    print("=" * 70)
    print("QUERY:", q)
    req = urllib.request.Request(
        "http://localhost:8001/api/v1/chat",
        data=json.dumps({"question": q}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Ivan-API-Key": api_key
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print("STATUS:", data.get("validation_status"))
            print("ANSWER:\n", data.get("answer"))
    except Exception as e:
        print("ERROR:", e)

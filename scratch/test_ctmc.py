import urllib.request
import json
import sys

api_key = ""
with open(".env", "r", encoding="utf-8") as f:
    for line in f:
        if line.startswith("IVAN_API_KEY="):
            api_key = line.split("=", 1)[1].strip("\"' \n")

query = sys.argv[1] if len(sys.argv) > 1 else "what is the latest epsidode of ctmc"
req = urllib.request.Request(
    "http://localhost:8001/api/v1/chat",
    data=json.dumps({"question": query}).encode("utf-8"),
    headers={"Content-Type": "application/json", "X-Ivan-API-Key": api_key}
)
with urllib.request.urlopen(req, timeout=60) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    print("ANSWER:", data.get("answer"))
    print("VALIDATION:", data.get("validation_status"))

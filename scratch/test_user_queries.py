import urllib.request
import json

api_key = ""
with open(".env", "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line.startswith("IVAN_API_KEY="):
            api_key = line.split("=", 1)[1].strip("\"' ")

def query(msg):
    req = urllib.request.Request(
        "http://localhost:8001/api/v1/chat",
        data=json.dumps({"question": msg}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Ivan-API-Key": api_key
        }
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

print("Query: what is the most recent blog of nav is")
res1 = query("what is the most recent blog of nav is")
print("Answer:\n", res1.get("answer"))

print("\n" + "="*60 + "\n")
print("Query: can you peovide me the link of the SMAF")
res2 = query("can you peovide me the link of the SMAF")
print("Answer:\n", res2.get("answer"))

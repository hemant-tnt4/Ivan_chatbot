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
        data = json.loads(resp.read().decode("utf-8"))
        return data

print("Testing Query 1: Gross Profit & Margin...")
res1 = query("Our SaaS company generated $250,000 in revenue and incurred $100,000 in COGS. Calculate gross profit and gross margin.")
print("Status:", res1.get("validation_status"))
print("Answer:\n", res1.get("answer"))

print("\n" + "="*60 + "\n")
print("Testing Query 2: CAC...")
res2 = query("We spent $48,000 on sales and marketing and acquired 240 new customers. Calculate CAC.")
print("Status:", res2.get("validation_status"))
print("Answer:\n", res2.get("answer"))

print("\n" + "="*60 + "\n")
print("Testing Query 3: Webinar Youtube Link...")
res3 = query("What is the webinar youtube link?")
print("Status:", res3.get("validation_status"))
print("Answer:\n", res3.get("answer"))

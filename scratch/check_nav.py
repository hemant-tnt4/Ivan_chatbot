import asyncio
import json
import subprocess
import time
import tempfile
import urllib.request
import websockets

async def cdp_call(ws, method, params=None, msg_id=[1]):
    mid = msg_id[0]
    msg_id[0] += 1
    req = {"id": mid, "method": method, "params": params or {}}
    await ws.send(json.dumps(req))
    while True:
        resp = json.loads(await ws.recv())
        if "method" in resp:
            # Event message
            if resp["method"] == "Runtime.consoleAPICalled":
                args = [a.get("value", a) for a in resp["params"].get("args", [])]
                print(f"[BROWSER CONSOLE] {resp['params'].get('type')}: {args}", flush=True)
            elif resp["method"] == "Runtime.exceptionThrown":
                print(f"[BROWSER EXCEPTION] {resp['params']}", flush=True)
        if resp.get("id") == mid:
            return resp.get("result")

async def main():
    temp_dir = tempfile.mkdtemp(prefix="chrome_test_")
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    port = 9222
    proc = subprocess.Popen([
        chrome_path,
        "--headless=new",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={temp_dir}",
        "--disable-gpu",
        "--no-first-run",
        "about:blank"
    ])
    
    try:
        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    data = json.loads(r.read())
                    if data:
                        ws_url = data[0]["webSocketDebuggerUrl"]
                        break
            except Exception:
                await asyncio.sleep(0.5)
        
        if not ws_url:
            print("Failed to get CDP WebSocket URL", flush=True)
            return

        print(f"Connecting to CDP: {ws_url}", flush=True)
        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)
            await cdp_call(ws, "Network.enable", msg_id=msg_id)
            
            print("Navigating to http://127.0.0.1:8001/...", flush=True)
            await cdp_call(ws, "Page.navigate", {"url": "http://127.0.0.1:8001/"}, msg_id=msg_id)
            
            # Wait for readyState
            for _ in range(20):
                await asyncio.sleep(0.5)
                res = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": "document.readyState"
                }, msg_id=msg_id)
                state = res.get("result", {}).get("value")
                if state == "complete":
                    print(f"Page readyState: {state}", flush=True)
                    break

            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.location.href"
            }, msg_id=msg_id)
            print("Current URL:", res.get("result", {}).get("value"), flush=True)

            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.title"
            }, msg_id=msg_id)
            print("Document Title:", res.get("result", {}).get("value"), flush=True)

            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "typeof formatMessage"
            }, msg_id=msg_id)
            print("typeof formatMessage:", res.get("result", {}).get("value"), flush=True)

            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.body.innerHTML"
            }, msg_id=msg_id)
            print("Body HTML snippet:", res.get("result", {}).get("value")[:300], flush=True)

    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

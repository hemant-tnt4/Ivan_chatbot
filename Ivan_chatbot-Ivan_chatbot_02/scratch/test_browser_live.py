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
        raw = await ws.recv()
        resp = json.loads(raw)
        if "method" in resp:
            if resp["method"] == "Runtime.consoleAPICalled":
                args = [a.get("value", a) for a in resp["params"].get("args", [])]
                print(f"[CONSOLE] {resp['params'].get('type')}: {args}", flush=True)
            elif resp["method"] == "Runtime.exceptionThrown":
                print(f"[EXCEPTION] {resp['params']}", flush=True)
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
        "http://127.0.0.1:8001/"
    ])
    
    try:
        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    items = json.loads(r.read())
                    for item in items:
                        if item.get("type") == "page":
                            ws_url = item["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
            except Exception:
                await asyncio.sleep(0.5)
        
        if not ws_url:
            print("Failed to get CDP WebSocket URL for page", flush=True)
            return

        print(f"Connecting to CDP page target: {ws_url}", flush=True)
        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)
            await cdp_call(ws, "Network.enable", msg_id=msg_id)
            
            # Wait for readyState complete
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
                "expression": "typeof formatMessage"
            }, msg_id=msg_id)
            print("typeof formatMessage:", res.get("result", {}).get("value"), flush=True)

            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.querySelector('script[src*=\"chat.js\"]').src"
            }, msg_id=msg_id)
            print("Chat script src:", res.get("result", {}).get("value"), flush=True)

            # Test formatMessage with markdown link directly in browser JS runtime
            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "formatMessage('You can [watch the full podcast on YouTube](https://nav.ac/cmc24).')"
            }, msg_id=msg_id)
            print("Direct formatMessage() output in browser:", res.get("result", {}).get("value"), flush=True)

            # Send chat message via UI
            print("\nSimulating user typing and clicking Send in UI...", flush=True)
            await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                document.getElementById('messageInput').value = 'There is a podcast with Rhona Bradshaw. What was it about?';
                document.getElementById('sendBtn').click();
                """
            }, msg_id=msg_id)

            # Poll for assistant message in chatMessages
            print("Waiting for assistant message in DOM...", flush=True)
            for i in range(30):
                await asyncio.sleep(1)
                res = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const messages = document.querySelectorAll('.message.assistant .message-content');
                        if (messages.length > 1) { // 1 is initial welcome message
                            const latest = messages[messages.length - 1];
                            const anchors = Array.from(latest.querySelectorAll('a')).map(a => ({
                                tagName: a.tagName,
                                textContent: a.textContent,
                                href: a.href,
                                target: a.target,
                                rel: a.rel,
                                outerHTML: a.outerHTML,
                                pointerEvents: window.getComputedStyle(a).pointerEvents,
                                display: window.getComputedStyle(a).display,
                                color: window.getComputedStyle(a).color,
                                textDecoration: window.getComputedStyle(a).textDecorationLine
                            }));
                            return {
                                rawHtml: latest.innerHTML,
                                textContent: latest.textContent,
                                anchors: anchors
                            };
                        }
                        return null;
                    })()
                    """,
                    "returnByValue": True
                }, msg_id=msg_id)
                val = res.get("result", {}).get("value")
                if val:
                    print("Found assistant message in DOM!", flush=True)
                    print(json.dumps(val, indent=2), flush=True)
                    break
            else:
                print("Timed out waiting for assistant message.", flush=True)

    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

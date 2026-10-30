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
        # Wait for debugging port
        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    data = json.loads(r.read())
                    if data:
                        ws_url = data[0]["webSocketDebuggerUrl"]
                        break
            except Exception:
                time.sleep(0.5)
        
        if not ws_url:
            print("Failed to get CDP WebSocket URL")
            return

        print(f"Connecting to CDP: {ws_url}")
        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)
            
            # Navigate to http://localhost:8001/
            print("Navigating to http://localhost:8001/...")
            nav_res = await cdp_call(ws, "Page.navigate", {"url": "http://localhost:8001/"}, msg_id=msg_id)
            time.sleep(2)
            
            # Check script src and cache in document
            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.querySelector('script[src*=\"chat.js\"]').src"
            }, msg_id=msg_id)
            print("Chat script src:", res.get("result", {}).get("value"))
            
            # Check if formatMessage exists
            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "typeof formatMessage"
            }, msg_id=msg_id)
            print("typeof formatMessage:", res.get("result", {}).get("value"))
            
            # Check formatMessage output for markdown link
            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "formatMessage('You can [watch the full podcast on YouTube](https://nav.ac/cmc24).')"
            }, msg_id=msg_id)
            print("formatMessage result in browser context:", res.get("result", {}).get("value"))

            # Type Rhona Bradshaw query into #messageInput and click #sendBtn
            print("Sending message in chat UI...")
            await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                document.getElementById('messageInput').value = 'There is a podcast with Rhona Bradshaw. What was it about?';
                document.getElementById('sendBtn').click();
                """
            }, msg_id=msg_id)
            
            # Wait for assistant response to arrive (up to 25s)
            print("Waiting for response in DOM...")
            for i in range(25):
                time.sleep(1)
                res = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const messages = document.querySelectorAll('.message.assistant .message-content');
                        if (messages.length > 1) { // 1 is initial welcome message
                            const latest = messages[messages.length - 1];
                            const links = Array.from(latest.querySelectorAll('a')).map(a => ({
                                text: a.textContent,
                                href: a.href,
                                target: a.target,
                                rel: a.rel,
                                html: a.outerHTML,
                                pointerEvents: window.getComputedStyle(a).pointerEvents,
                                display: window.getComputedStyle(a).display
                            }));
                            return {
                                rawHtml: latest.innerHTML,
                                textContent: latest.textContent,
                                links: links
                            };
                        }
                        return null;
                    })()
                    """,
                    "returnByValue": True
                }, msg_id=msg_id)
                val = res.get("result", {}).get("value")
                if val:
                    print("Found assistant message in DOM!")
                    print(json.dumps(val, indent=2))
                    break
            else:
                print("Timed out waiting for assistant response.")
                
    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

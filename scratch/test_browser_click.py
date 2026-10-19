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
        
        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)
            await cdp_call(ws, "Target.setAutoAttach", {
                "autoAttach": True,
                "waitForDebuggerOnStart": False,
                "flatten": True
            }, msg_id=msg_id)
            
            # Render a test message with links
            res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    addMessage('Episode link: [Rhona Bradshaw Podcast](https://nav.ac/cmc24)\\nStandalone link: https://nav.ac/cmc24\\nArticle link: [AI Personalization Article](https://www.navthethi.com/blog/2026/05/how-ai-creates-full-stack-customer-experience-from-legacy-systems-to-hyper-personalization.html)', 'assistant');
                    
                    const latest = document.querySelectorAll('.message.assistant .message-content');
                    const lastMsg = latest[latest.length - 1];
                    const anchors = Array.from(lastMsg.querySelectorAll('a'));
                    
                    return anchors.map(a => ({
                        text: a.textContent,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        html: a.outerHTML
                    }));
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            
            print("Rendered anchors:", json.dumps(res.get("result", {}).get("value"), indent=2), flush=True)

            # Test click behavior on first anchor
            click_res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    const a = document.querySelector('.message.assistant .message-content a');
                    let defaultPrevented = false;
                    let clicked = false;
                    
                    const handler = (e) => {
                        clicked = true;
                        if (e.defaultPrevented) defaultPrevented = true;
                    };
                    window.addEventListener('click', handler, true);
                    
                    // Dispatch real click
                    const clickEvent = new MouseEvent('click', {
                        bubbles: true,
                        cancelable: true,
                        view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    
                    window.removeEventListener('click', handler, true);
                    return {
                        clicked: clicked,
                        dispatchResult: dispatchResult,
                        defaultPrevented: !dispatchResult,
                        href: a.href,
                        target: a.target,
                        rel: a.rel
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            print("Click evaluation result:", json.dumps(click_res.get("result", {}).get("value"), indent=2), flush=True)

    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

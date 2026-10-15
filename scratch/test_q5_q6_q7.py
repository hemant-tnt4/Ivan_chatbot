import asyncio
import json
import subprocess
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
        if "method" in resp and resp["method"] == "Runtime.consoleAPICalled":
            args = [a.get("value", a) for a in resp["params"].get("args", [])]
            print(f"[CONSOLE] {resp['params'].get('type')}: {args}", flush=True)
        if resp.get("id") == mid:
            return resp.get("result")

async def send_and_wait(ws, msg_id, question, timeout=45):
    print(f"\n>>> SENDING: {question}", flush=True)
    # Wait until UI is idle and input ready
    for _ in range(30):
        res = await cdp_call(ws, "Runtime.evaluate", {
            "expression": "typeof isRequestPending !== 'undefined' && !isRequestPending && !document.getElementById('sendBtn').disabled"
        }, msg_id=msg_id)
        if res.get("result", {}).get("value") is True:
            break
        await asyncio.sleep(0.5)

    # Get count of assistant messages before sending
    res = await cdp_call(ws, "Runtime.evaluate", {
        "expression": "document.querySelectorAll('.message.assistant .message-content').length"
    }, msg_id=msg_id)
    before_count = res.get("result", {}).get("value", 0)

    # Set message and click send
    escaped = question.replace("'", "\\'")
    await cdp_call(ws, "Runtime.evaluate", {
        "expression": f"""
        (() => {{
            const input = document.getElementById('messageInput');
            input.value = '{escaped}';
            document.getElementById('sendBtn').click();
        }})()
        """
    }, msg_id=msg_id)

    # Wait for response
    for sec in range(timeout):
        await asyncio.sleep(1)
        res = await cdp_call(ws, "Runtime.evaluate", {
            "expression": f"""
            (() => {{
                const msgs = document.querySelectorAll('.message.assistant .message-content');
                if (msgs.length > {before_count}) {{
                    const latest = msgs[msgs.length - 1];
                    const anchors = Array.from(latest.querySelectorAll('a')).map(a => ({{
                        text: a.textContent,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        outerHTML: a.outerHTML
                    }}));
                    return {{
                        text: latest.textContent.trim(),
                        html: latest.innerHTML.trim(),
                        anchors: anchors
                    }};
                }}
                return null;
            }})()
            """,
            "returnByValue": True
        }, msg_id=msg_id)
        val = res.get("result", {}).get("value")
        if val:
            print("Response:", val["text"], flush=True)
            for a in val["anchors"]:
                print(f"Anchor: {a['text']} -> {a['href']}", flush=True)
            return val

    print("TIMEOUT!", flush=True)
    return None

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
            await asyncio.sleep(1)

            # Test Q5
            await cdp_call(ws, "Runtime.evaluate", {"expression": "startNewConversation()"}, msg_id=msg_id)
            await asyncio.sleep(0.5)
            await send_and_wait(ws, msg_id, "What was the Rhona Bradshaw podcast about?")

            # Test Q6 (Followup!)
            await send_and_wait(ws, msg_id, "Where can I watch that episode?")

            # Test Q7
            await cdp_call(ws, "Runtime.evaluate", {"expression": "startNewConversation()"}, msg_id=msg_id)
            await asyncio.sleep(0.5)
            await send_and_wait(ws, msg_id, "Tell me something about Nav that is not available in the knowledge base.")

    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

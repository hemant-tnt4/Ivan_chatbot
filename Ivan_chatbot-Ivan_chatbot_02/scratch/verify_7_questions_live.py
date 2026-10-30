import asyncio
import json
import subprocess
import time
import tempfile
import urllib.request
import websockets
import os
import sys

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

async def test_question(ws, msg_id, question, is_followup=False):
    print(f"\n=======================================================", flush=True)
    print(f"TESTING QUESTION: {question}", flush=True)
    print(f"=======================================================", flush=True)
    
    # If not follow-up, reset session using UI new conversation button
    if not is_followup:
        await cdp_call(ws, "Runtime.evaluate", {
            "expression": "startNewConversation()"
        }, msg_id=msg_id)
        await asyncio.sleep(0.5)

    # Wait until UI is ready to accept input
    for _ in range(30):
        res = await cdp_call(ws, "Runtime.evaluate", {
            "expression": "typeof isRequestPending !== 'undefined' && !isRequestPending && !document.getElementById('sendBtn').disabled"
        }, msg_id=msg_id)
        if res.get("result", {}).get("value") is True:
            break
        await asyncio.sleep(0.5)

    # Count existing assistant messages
    res = await cdp_call(ws, "Runtime.evaluate", {
        "expression": "document.querySelectorAll('.message.assistant .message-content').length"
    }, msg_id=msg_id)
    initial_assistant_count = res.get("result", {}).get("value", 1)

    # Type and click Send
    escaped_q = question.replace("'", "\\'")
    await cdp_call(ws, "Runtime.evaluate", {
        "expression": f"""
        (() => {{
            const input = document.getElementById('messageInput');
            input.value = '{escaped_q}';
            document.getElementById('sendBtn').click();
        }})()
        """
    }, msg_id=msg_id)

    # Wait for assistant response to appear
    print("Waiting for response...", flush=True)
    response_data = None
    for sec in range(45):
        await asyncio.sleep(1)
        res = await cdp_call(ws, "Runtime.evaluate", {
            "expression": f"""
            (() => {{
                const msgs = document.querySelectorAll('.message.assistant .message-content');
                if (msgs.length > {initial_assistant_count}) {{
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
        data = res.get("result", {}).get("value")
        if data:
            response_data = data
            break

    if not response_data:
        print("ERROR: Timed out waiting for response!", flush=True)
        return None

    print(f"\n--- Live Response ---")
    print(response_data["text"])
    print(f"\n--- Rendered Anchors ({len(response_data['anchors'])}) ---")
    for a in response_data["anchors"]:
        print(f"Text: {a['text']} | Href: {a['href']} | Target: {a['target']} | Rel: {a['rel']}")
        print(f"HTML: {a['outerHTML']}")

    # If anchors exist, test click dispatch on first anchor
    if response_data["anchors"]:
        click_res = await cdp_call(ws, "Runtime.evaluate", {
            "expression": """
            (() => {
                const latest = Array.from(document.querySelectorAll('.message.assistant .message-content')).pop();
                const a = latest.querySelector('a');
                if (!a) return { error: 'No anchor found' };
                let defaultPrevented = false;
                let clicked = false;
                const handler = (e) => {
                    clicked = true;
                    if (e.defaultPrevented) defaultPrevented = true;
                };
                window.addEventListener('click', handler, true);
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
        click_val = click_res.get("result", {}).get("value")
        print(f"\n--- Click Event Verification ---")
        print(f"Clicked: {click_val.get('clicked')} | Dispatched: {click_val.get('dispatchResult')} | Prevented: {click_val.get('defaultPrevented')}")

    # Wait for request to fully settle before next turn
    await asyncio.sleep(1)
    return response_data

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

    results = {}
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
            print("Failed to get CDP WebSocket URL", flush=True)
            return

        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)
            await cdp_call(ws, "Target.setAutoAttach", {
                "autoAttach": True,
                "waitForDebuggerOnStart": False,
                "flatten": True
            }, msg_id=msg_id)
            await asyncio.sleep(1)

            questions = [
                ("What is Nav's YouTube channel?", False),
                ("Give me Nav's website.", False),
                ("Where can I find Nav on LinkedIn?", False),
                ("Give me all Nav's social links.", False),
                ("What was the Rhona Bradshaw podcast about?", False),
                ("Where can I watch that episode?", True),  # Multi-turn follow-up
                ("Tell me something about Nav that is not available in the knowledge base.", False),
            ]

            for q, is_followup in questions:
                res = await test_question(ws, msg_id, q, is_followup=is_followup)
                results[q] = res

        print("\n\n================ SUMMARY OF ALL 7 QUESTIONS ================", flush=True)
        with open("scratch/live_7_questions_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print("Results saved to scratch/live_7_questions_results.json", flush=True)

    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

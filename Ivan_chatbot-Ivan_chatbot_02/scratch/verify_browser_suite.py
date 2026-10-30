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

async def run_suite():
    temp_dir = tempfile.mkdtemp(prefix="chrome_verify_")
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
            raise RuntimeError("Could not connect to Chrome CDP")

        print(f"Connected to Chrome CDP: {ws_url}", flush=True)
        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, "Page.enable", msg_id=msg_id)
            await cdp_call(ws, "Runtime.enable", msg_id=msg_id)

            # Wait for DOM ready
            for _ in range(20):
                await asyncio.sleep(0.5)
                res = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": "document.readyState"
                }, msg_id=msg_id)
                if res.get("result", {}).get("value") == "complete":
                    break

            # 1. Verify assets loaded
            script_src = await cdp_call(ws, "Runtime.evaluate", {
                "expression": "document.querySelector('script[src*=\"chat.js\"]').src"
            }, msg_id=msg_id)
            results["script_src"] = script_src.get("result", {}).get("value")
            print(f"Loaded script: {results['script_src']}", flush=True)

            # 2. Test Live Chat with Rhona Bradshaw query
            print("\n--- TEST 1: Live Chat with Rhona Bradshaw query ---", flush=True)
            await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                document.getElementById('messageInput').value = 'There is a podcast with Rhona Bradshaw. What was it about?';
                document.getElementById('sendBtn').click();
                """
            }, msg_id=msg_id)

            # Wait for assistant response to render
            test1_dom = None
            for _ in range(30):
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
                                cursor: window.getComputedStyle(a).cursor,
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
                    test1_dom = val
                    break

            results["test1_rhona_bradshaw"] = test1_dom
            print("Test 1 DOM result:", json.dumps(test1_dom, indent=2), flush=True)

            # Verify clicking the Rhona Bradshaw link
            click_test1 = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    if (!a) return { error: 'No anchor found' };

                    let interceptedUrl = null;
                    let interceptedTarget = null;
                    // Intercept window.open
                    const origOpen = window.open;
                    window.open = (url, target) => {
                        interceptedUrl = url;
                        interceptedTarget = target;
                        return null;
                    };

                    let clickDispatched = false;
                    let defaultPrevented = false;
                    const handler = (e) => {
                        clickDispatched = true;
                        defaultPrevented = e.defaultPrevented;
                    };
                    a.addEventListener('click', handler);

                    // Real MouseEvent click
                    const clickEvent = new MouseEvent('click', {
                        bubbles: true,
                        cancelable: true,
                        view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    a.removeEventListener('click', handler);
                    window.open = origOpen;

                    return {
                        clickDispatched,
                        dispatchResult,
                        defaultPrevented,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        isAnchor: a.tagName === 'A'
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            results["test1_click"] = click_test1.get("result", {}).get("value")
            print("Test 1 Click verification:", json.dumps(results["test1_click"], indent=2), flush=True)

            # 3. Test Standalone URL in Live Chat Interface
            print("\n--- TEST 2: Standalone URL rendering & click ---", flush=True)
            test2_res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    // Inject assistant message containing standalone URL and trailing punctuation
                    addMessage('You can find more podcast episodes at https://nav.ac/cmc24. Check it out!', 'assistant');
                    
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    
                    let clickDispatched = false;
                    const clickEvent = new MouseEvent('click', {
                        bubbles: true,
                        cancelable: true,
                        view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    
                    return {
                        rawHtml: latest.innerHTML,
                        textContent: latest.textContent,
                        anchor: {
                            tagName: a.tagName,
                            textContent: a.textContent,
                            href: a.href,
                            target: a.target,
                            rel: a.rel,
                            outerHTML: a.outerHTML
                        },
                        clickSuccess: dispatchResult
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            results["test2_standalone_url"] = test2_res.get("result", {}).get("value")
            print("Test 2 result:", json.dumps(results["test2_standalone_url"], indent=2), flush=True)

            # 4. Test Ordinary Article Link
            print("\n--- TEST 3: Ordinary Article Link rendering & click ---", flush=True)
            test3_res = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    // Inject assistant message containing ordinary article link
                    addMessage('Read the full article: [How AI Creates Full-Stack Customer Experience](https://www.navthethi.com/blog/2026/05/how-ai-creates-full-stack-customer-experience-from-legacy-systems-to-hyper-personalization.html).', 'assistant');
                    
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    
                    const clickEvent = new MouseEvent('click', {
                        bubbles: true,
                        cancelable: true,
                        view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    
                    return {
                        rawHtml: latest.innerHTML,
                        textContent: latest.textContent,
                        anchor: {
                            tagName: a.tagName,
                            textContent: a.textContent,
                            href: a.href,
                            target: a.target,
                            rel: a.rel,
                            outerHTML: a.outerHTML
                        },
                        clickSuccess: dispatchResult
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            results["test3_article_link"] = test3_res.get("result", {}).get("value")
            print("Test 3 result:", json.dumps(results["test3_article_link"], indent=2), flush=True)

    finally:
        proc.kill()

    return results

if __name__ == "__main__":
    asyncio.run(run_suite())

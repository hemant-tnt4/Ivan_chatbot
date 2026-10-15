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

async def run_browser_verification():
    temp_dir = tempfile.mkdtemp(prefix="chrome_targeted_")
    chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    port = 9223
    proc = subprocess.Popen([
        chrome_path,
        "--headless=new",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={temp_dir}",
        "--disable-gpu",
        "--no-first-run",
        "http://127.0.0.1:8000/"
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

            print("DOM ready on http://127.0.0.1:8000/", flush=True)

            # 1. LIVE QUERY: "What is the latest episode of The Nav Thethi Show?"
            print("\n=== Browser Live Query: Latest Episode ===", flush=True)
            await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                document.getElementById('messageInput').value = 'What is the latest episode of The Nav Thethi Show?';
                document.getElementById('sendBtn').click();
                """
            }, msg_id=msg_id)

            ep_res = None
            for _ in range(35):
                await asyncio.sleep(1)
                check = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const messages = document.querySelectorAll('.message.assistant .message-content');
                        if (messages.length > 1) {
                            const latest = messages[messages.length - 1];
                            const anchors = Array.from(latest.querySelectorAll('a')).map(a => ({
                                text: a.textContent,
                                href: a.href,
                                target: a.target,
                                rel: a.rel,
                                outerHTML: a.outerHTML
                            }));
                            return {
                                text: latest.textContent,
                                anchors: anchors
                            };
                        }
                        return null;
                    })()
                    """,
                    "returnByValue": True
                }, msg_id=msg_id)
                val = check.get("result", {}).get("value")
                if val:
                    ep_res = val
                    break

            print("Latest Episode Query Result:", json.dumps(ep_res, indent=2), flush=True)
            results["live_episode_query"] = ep_res

            # 2. Test Anchor Click for Episode 27 link
            print("\n=== Testing Click on Episode 27 Anchor ===", flush=True)
            click_ep = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    if (!a) return { error: 'No anchor found' };

                    let clickDispatched = false;
                    const handler = (e) => { clickDispatched = true; };
                    a.addEventListener('click', handler);

                    const clickEvent = new MouseEvent('click', {
                        bubbles: true, cancelable: true, view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    a.removeEventListener('click', handler);

                    return {
                        isAnchor: a.tagName === 'A',
                        text: a.textContent,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        clickDispatched,
                        dispatchResult,
                        pointsToEpisode27: a.href.includes('FrhkVtVsGK0')
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            print("Episode Click Result:", json.dumps(click_ep.get("result", {}).get("value"), indent=2), flush=True)
            results["click_episode_27"] = click_ep.get("result", {}).get("value")

            # 3. LIVE QUERY: "What is Nav's latest blog post?"
            print("\n=== Browser Live Query: Latest Blog Post ===", flush=True)
            await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                document.getElementById('messageInput').value = "What is Nav's latest blog post?";
                document.getElementById('sendBtn').click();
                """
            }, msg_id=msg_id)

            blog_res = None
            for _ in range(35):
                await asyncio.sleep(1)
                check = await cdp_call(ws, "Runtime.evaluate", {
                    "expression": """
                    (() => {
                        const messages = document.querySelectorAll('.message.assistant .message-content');
                        if (messages.length > 2) {
                            const latest = messages[messages.length - 1];
                            const anchors = Array.from(latest.querySelectorAll('a')).map(a => ({
                                text: a.textContent,
                                href: a.href,
                                target: a.target,
                                rel: a.rel,
                                outerHTML: a.outerHTML
                            }));
                            return {
                                text: latest.textContent,
                                anchors: anchors
                            };
                        }
                        return null;
                    })()
                    """,
                    "returnByValue": True
                }, msg_id=msg_id)
                val = check.get("result", {}).get("value")
                if val:
                    blog_res = val
                    break

            print("Latest Blog Query Result:", json.dumps(blog_res, indent=2), flush=True)
            results["live_blog_query"] = blog_res

            # 4. Test Anchor Click for Blog link
            print("\n=== Testing Click on Blog Anchor ===", flush=True)
            click_blog = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    if (!a) return { error: 'No anchor found' };

                    let clickDispatched = false;
                    const handler = (e) => { clickDispatched = true; };
                    a.addEventListener('click', handler);

                    const clickEvent = new MouseEvent('click', {
                        bubbles: true, cancelable: true, view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);
                    a.removeEventListener('click', handler);

                    return {
                        isAnchor: a.tagName === 'A',
                        text: a.textContent,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        clickDispatched,
                        dispatchResult,
                        pointsToLatestBlog: a.href.includes('beyond-transformation-theater')
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            print("Blog Click Result:", json.dumps(click_blog.get("result", {}).get("value"), indent=2), flush=True)
            results["click_blog"] = click_blog.get("result", {}).get("value")

            # 5. Direct rendering test of Episode 16 markdown link
            print("\n=== Testing Render & Click for Episode 16 ===", flush=True)
            ep16_test = await cdp_call(ws, "Runtime.evaluate", {
                "expression": """
                (() => {
                    addMessage('You can [watch Episode 16 on YouTube](https://www.youtube.com/watch?v=bB7FG8POxJQ&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG).', 'assistant');
                    const messages = document.querySelectorAll('.message.assistant .message-content');
                    const latest = messages[messages.length - 1];
                    const a = latest.querySelector('a');
                    if (!a) return { error: 'No anchor found' };

                    const clickEvent = new MouseEvent('click', {
                        bubbles: true, cancelable: true, view: window
                    });
                    const dispatchResult = a.dispatchEvent(clickEvent);

                    return {
                        isAnchor: a.tagName === 'A',
                        text: a.textContent,
                        href: a.href,
                        target: a.target,
                        rel: a.rel,
                        dispatchResult,
                        pointsToEpisode16: a.href.includes('bB7FG8POxJQ')
                    };
                })()
                """,
                "returnByValue": True
            }, msg_id=msg_id)
            print("Episode 16 Result:", json.dumps(ep16_test.get("result", {}).get("value"), indent=2), flush=True)
            results["ep16_render_and_click"] = ep16_test.get("result", {}).get("value")

    finally:
        proc.terminate()
        proc.wait()

    with open("scratch/browser_targeted_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nBrowser targeted verification complete! Results saved to scratch/browser_targeted_results.json")

if __name__ == "__main__":
    asyncio.run(run_browser_verification())

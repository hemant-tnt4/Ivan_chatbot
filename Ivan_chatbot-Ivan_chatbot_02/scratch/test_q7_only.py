import asyncio, json, subprocess, tempfile, urllib.request, websockets

async def cdp_call(ws, method, params=None, msg_id=[1]):
    mid = msg_id[0]
    msg_id[0] += 1
    req = {'id': mid, 'method': method, 'params': params or {}}
    await ws.send(json.dumps(req))
    while True:
        raw = await ws.recv()
        resp = json.loads(raw)
        if 'method' in resp and resp['method'] == 'Runtime.consoleAPICalled':
            args = [a.get('value', a) for a in resp['params'].get('args', [])]
            print(f"[CONSOLE] {resp['params'].get('type')}: {args}", flush=True)
        if resp.get('id') == mid:
            return resp.get('result')

async def main():
    temp_dir = tempfile.mkdtemp(prefix='chrome_test_')
    chrome_path = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
    port = 9222
    proc = subprocess.Popen([
        chrome_path, '--headless=new', f'--remote-debugging-port={port}',
        f'--user-data-dir={temp_dir}', '--disable-gpu', '--no-first-run', 'http://127.0.0.1:8001/'
    ])
    try:
        ws_url = None
        for _ in range(30):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/json') as r:
                    items = json.loads(r.read())
                    for item in items:
                        if item.get('type') == 'page':
                            ws_url = item['webSocketDebuggerUrl']
                            break
                    if ws_url:
                        break
            except Exception:
                await asyncio.sleep(0.5)

        async with websockets.connect(ws_url) as ws:
            msg_id = [1]
            await cdp_call(ws, 'Page.enable', msg_id=msg_id)
            await cdp_call(ws, 'Runtime.enable', msg_id=msg_id)
            await asyncio.sleep(1)

            # Send Question 7
            q = "Tell me something about Nav that is not available in the knowledge base."
            escaped_q = q.replace("'", "\\'")
            await cdp_call(ws, 'Runtime.evaluate', {
                'expression': f"""
                (() => {{
                    document.getElementById('messageInput').value = '{escaped_q}';
                    document.getElementById('sendBtn').click();
                }})()
                """
            }, msg_id=msg_id)

            for sec in range(20):
                await asyncio.sleep(1)
                res = await cdp_call(ws, 'Runtime.evaluate', {
                    'expression': """
                    (() => {
                        const msgs = document.querySelectorAll('.message.assistant .message-content');
                        return Array.from(msgs).map(m => m.textContent.trim());
                    })()
                    """,
                    'returnByValue': True
                }, msg_id=msg_id)
                msgs = res.get('result', {}).get('value', [])
                if len(msgs) > 1:
                    print('Assistant messages:', msgs, flush=True)
                    break
    finally:
        proc.kill()

if __name__ == "__main__":
    asyncio.run(main())

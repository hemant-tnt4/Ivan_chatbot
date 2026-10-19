import os
import sys
import httpx
from bs4 import BeautifulSoup
import re
import json

async def check():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"
    }
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        r = await client.get("https://www.navthethi.com/the-nav-thethi-show")
        soup = BeautifulSoup(r.text, "html.parser")
        
        for tag in soup.find_all(re.compile(r"^h[1-6]$")):
            text = tag.get_text(strip=True)
            if re.search(r"Episode\s+\d+", text, re.IGNORECASE):
                parent = tag.parent
                links = [a["href"] for a in parent.find_all("a", href=True)] if parent else []
                print(f"Heading: {text}")
                print(f"Links: {links}")
                # Also check parent's parent if links empty
                if not links and parent and parent.parent:
                    print(f"Parent's parent links: {[a['href'] for a in parent.parent.find_all('a', href=True)]}")


import asyncio
asyncio.run(check())

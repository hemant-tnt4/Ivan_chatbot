import httpx
from bs4 import BeautifulSoup
import re
import asyncio

async def check():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        r = await client.get("https://www.navthethi.com/insights")
        soup = BeautifulSoup(r.text, "html.parser")
        
        # Search for elements containing "July 15, 2026" or "Episode 27"
        for el in soup.find_all(text=re.compile(r"July 15, 2026|Episode 27|Gary Lyng")):
            parent = el.parent
            print("--- Found match ---")
            print("Tag:", parent.name, parent.get("class"))
            print("Context:", parent.find_parent("article" or "div" or "li") or parent)
            print()

asyncio.run(check())

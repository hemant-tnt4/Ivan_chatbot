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
        # Check if the-nav-thethi-show HTML has any dates or scripts with dates
        r = await client.get("https://www.navthethi.com/the-nav-thethi-show")
        text = r.text
        for m in re.finditer(r"(?:July|June|May|August|September|October|November|December|Jan|Feb|Mar|Apr)\s+\d{1,2},?\s+202\d", text):
            print(f"Date in the-nav-thethi-show: {m.group(0)}")
            
        # Check insights page for dates
        r2 = await client.get("https://www.navthethi.com/insights")
        for m in re.finditer(r"(?:July|June|May|August|September|October|November|December|Jan|Feb|Mar|Apr)\s+\d{1,2},?\s+202\d", r2.text):
            print(f"Date in insights: {m.group(0)}")

        # Check YouTube channel page
        print("=== Fetching YouTube channel ===")
        try:
            r3 = await client.get("https://www.youtube.com/@TheNavThethiShow", headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            print(f"YouTube status: {r3.status_code}, length: {len(r3.text)}")
            # Search for video titles and publish dates in initialData
            titles = re.findall(r'"title":\{"runs":\[\{"text":"([^"]+)"\}\]', r3.text)
            print(f"YouTube titles found: {titles[:10]}")
        except Exception as e:
            print(f"YouTube error: {e}")

import asyncio
asyncio.run(check())

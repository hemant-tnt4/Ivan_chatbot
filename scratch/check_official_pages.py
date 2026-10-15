import os
import sys
import httpx
from bs4 import BeautifulSoup
import re

async def check():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"
    }
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        # 1. Fetch /the-nav-thethi-show
        print("=== Fetching /the-nav-thethi-show ===")
        r = await client.get("https://www.navthethi.com/the-nav-thethi-show")
        print(f"Status: {r.status_code}, length: {len(r.text)}")
        soup = BeautifulSoup(r.text, "html.parser")
        # Find all mentions of Episode
        text = soup.get_text()
        episodes = re.findall(r"(Episode\s+\d+[^ \n\r\t][^\n\r]{0,100})", text, re.IGNORECASE)
        print(f"Episodes found in text ({len(episodes)}):")
        for ep in episodes[:10]:
            print(f"  {ep.strip()}")

        # 2. Fetch /insights
        print("\n=== Fetching /insights ===")
        r2 = await client.get("https://www.navthethi.com/insights")
        print(f"Status: {r2.status_code}, length: {len(r2.text)}")
        soup2 = BeautifulSoup(r2.text, "html.parser")
        # Find articles or post titles
        for a in soup2.find_all("a", href=True):
            href = a["href"]
            t = a.get_text(strip=True)
            if any(k in href for k in ["/blog/", "/insights/", "/media/"]) and t:
                print(f"  Link: {t.encode('ascii', 'replace').decode()} => {href}")

        # 3. Fetch /feed
        print("\n=== Fetching /feed ===")
        try:
            r3 = await client.get("https://www.navthethi.com/feed")
            print(f"Status: {r3.status_code}, length: {len(r3.text)}")
            import xml.etree.ElementTree as ET
            root = ET.fromstring(r3.text)
            items = root.findall(".//item")
            print(f"Feed items ({len(items)}):")
            for it in items[:10]:
                t = it.find("title")
                pub = it.find("pubDate")
                link = it.find("link")
                t_str = t.text if t is not None and t.text else 'N/A'
                pub_str = pub.text if pub is not None and pub.text else 'N/A'
                link_str = link.text if link is not None and link.text else 'N/A'
                print(f"  Title: {t_str.encode('ascii', 'replace').decode()} | Date: {pub_str} | Link: {link_str}")
        except Exception as e:
            print(f"Error fetching feed: {e}")



import asyncio
asyncio.run(check())

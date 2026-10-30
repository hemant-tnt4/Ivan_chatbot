import httpx
from bs4 import BeautifulSoup
import asyncio
import json

async def check():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        r = await client.get("https://www.navthethi.com/insights")
        soup = BeautifulSoup(r.text, "html.parser")
        
        # Check all wp-block-rss
        rss_blocks = soup.find_all("ul", class_=lambda c: c and "wp-block-rss" in c)
        print(f"Found {len(rss_blocks)} wp-block-rss blocks")
        for i, block in enumerate(rss_blocks):
            print(f"\n=== Block {i+1} ===")
            for li in block.find_all("li"):
                a = li.find("a")
                t = li.find("time")
                print(f"  Title: {a.get_text(strip=True) if a else 'N/A'}")
                print(f"  Link: {a['href'] if a else 'N/A'}")
                print(f"  Date: {t.get_text(strip=True) if t else 'N/A'} (dt: {t.get('datetime') if t else 'N/A'})")

asyncio.run(check())

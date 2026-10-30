import httpx
from bs4 import BeautifulSoup
import asyncio

async def check():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        r = await client.get("https://www.navthethi.com/insights")
        soup = BeautifulSoup(r.text, "html.parser")
        
        # Check all wp-block-post-template or articles
        posts = soup.find_all("li", class_=lambda c: c and "wp-block-post" in c)
        print(f"Found {len(posts)} wp-block-post items")
        for p in posts:
            title_tag = p.find("h2") or p.find("h3") or p.find("a")
            date_tag = p.find("time")
            link_tag = p.find("a", href=True)
            print(f"Post Title: {title_tag.get_text(strip=True) if title_tag else 'N/A'}")
            print(f"Date: {date_tag.get_text(strip=True) if date_tag else 'N/A'} (dt: {date_tag.get('datetime') if date_tag else 'N/A'})")
            print(f"Link: {link_tag['href'] if link_tag else 'N/A'}\n")

asyncio.run(check())

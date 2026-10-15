import httpx
from bs4 import BeautifulSoup
import re
import asyncio
import json

async def extract_episodes():
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0 Safari/537.36"}
    async with httpx.AsyncClient(headers=headers, follow_redirects=True, verify=False, timeout=20.0) as client:
        # 1. Fetch dates from insights RSS feed
        r_ins = await client.get("https://www.navthethi.com/insights")
        soup_ins = BeautifulSoup(r_ins.text, "html.parser")
        rss_dates = {}
        rss_titles = {}
        for block in soup_ins.find_all("ul", class_=lambda c: c and "wp-block-rss" in c):
            for li in block.find_all("li"):
                a = li.find("a")
                t = li.find("time")
                if a and t:
                    text = a.get_text(strip=True)
                    m = re.search(r"\bE(\d+)\b", text, re.IGNORECASE)
                    if m:
                        ep_num = int(m.group(1))
                        rss_dates[ep_num] = {
                            "date_str": t.get_text(strip=True),
                            "datetime": t.get("datetime"),
                            "feed_title": text,
                            "url": a["href"]
                        }

        print(f"Extracted {len(rss_dates)} dates from insights RSS block:")
        for num, d in rss_dates.items():
            print(f"  E{num}: {d['date_str']} | {d['datetime']}")

        # 2. Fetch the-nav-thethi-show page
        r_show = await client.get("https://www.navthethi.com/the-nav-thethi-show")
        soup_show = BeautifulSoup(r_show.text, "html.parser")
        
        episodes = []
        for h in soup_show.find_all(re.compile(r"^h[1-6]$")):
            h_text = h.get_text(" ", strip=True)
            m = re.search(r"Episode\s+(\d+)\s*:\s*(.+)", h_text, re.IGNORECASE)
            if not m:
                continue
            ep_num = int(m.group(1))
            ep_title = m.group(2).strip()

            # Find following elements until next heading
            guest_name = None
            guest_role = None
            summary = None
            watch_url = None

            curr = h.find_next_sibling()
            desc_parts = []
            while curr and not re.match(r"^h[1-6]$", curr.name, re.IGNORECASE):
                text = curr.get_text(" ", strip=True)
                if not text:
                    curr = curr.find_next_sibling()
                    continue

                # Check for Guest
                g_match = re.search(r"Guest:\s*([^,\n]+)(?:,\s*(.+))?", text, re.IGNORECASE)
                if g_match and not guest_name:
                    guest_name = g_match.group(1).strip()
                    if g_match.group(2):
                        guest_role = g_match.group(2).strip()
                elif "WATCH ON YOUTUBE" in text.upper():
                    a_tag = curr.find("a", href=True)
                    if a_tag:
                        watch_url = a_tag["href"].strip()
                elif text.startswith("This conversation") or text.startswith("The conversation") or len(text) > 30:
                    desc_parts.append(text)

                # Check for any link inside curr
                if not watch_url:
                    a_tag = curr.find("a", href=re.compile(r"youtube\.com/watch", re.IGNORECASE))
                    if a_tag:
                        watch_url = a_tag["href"].strip()

                curr = curr.find_next_sibling()

            # If watch url is missing from siblings, check parent container
            if not watch_url and h.parent:
                a_tag = h.parent.find("a", href=re.compile(r"youtube\.com/watch", re.IGNORECASE))
                if a_tag:
                    watch_url = a_tag["href"].strip()

            summary = " ".join(desc_parts).strip() if desc_parts else None
            
            # Cross-reference date
            pub_date = None
            pub_date_raw = None
            if ep_num in rss_dates:
                pub_date = rss_dates[ep_num]["datetime"]
                pub_date_raw = rss_dates[ep_num]["date_str"]
                if not watch_url and rss_dates[ep_num].get("url"):
                    watch_url = rss_dates[ep_num]["url"]

            episodes.append({
                "episode_number": ep_num,
                "episode_title": ep_title,
                "guest_name": guest_name,
                "guest_role": guest_role,
                "summary": summary,
                "watch_url": watch_url,
                "publication_date": pub_date,
                "publication_date_raw": pub_date_raw
            })

        print(f"\nExtracted {len(episodes)} episodes from show page:")
        for ep in episodes:
            print(f"E{ep['episode_number']}: {ep['episode_title']}")
            print(f"   Guest: {ep['guest_name']} | Role: {ep['guest_role']}")
            print(f"   Date: {ep['publication_date_raw']} ({ep['publication_date']})")
            print(f"   Watch: {ep['watch_url']}")
            print(f"   Summary: {ep['summary'][:80] if ep['summary'] else 'None'}\n")

asyncio.run(extract_episodes())

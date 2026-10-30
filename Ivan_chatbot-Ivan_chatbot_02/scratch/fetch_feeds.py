import urllib.request
import xml.etree.ElementTree as ET

urls = [
    "https://www.navthethi.com/blog/feed",
    "https://www.navthethi.com/feed",
]

req_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

for u in urls:
    print("=" * 60)
    print("Fetching:", u)
    try:
        req = urllib.request.Request(u, headers=req_headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read()
            root = ET.fromstring(content)
            items = root.findall(".//item")
            print(f"Total items in feed: {len(items)}")
            for item in items[:5]:
                title = item.findtext("title")
                pubDate = item.findtext("pubDate")
                link = item.findtext("link")
                categories = [c.text for c in item.findall("category")]
                print(f"Title: {title}\nPubDate: {pubDate}\nLink: {link}\nCategories: {categories}\n")
    except Exception as e:
        print("Error:", e)

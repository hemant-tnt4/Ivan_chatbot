import httpx
import re
import xml.etree.ElementTree as ET

def check_2026_blogs():
    r = httpx.get("https://www.navthethi.com/post-sitemap.xml", headers={"User-Agent": "Mozilla/5.0"}, follow_redirects=True, timeout=15.0)
    root = ET.fromstring(r.text)
    # namespace
    ns = {"ns": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = root.findall("ns:url", ns)
    print(f"Total URLs in post-sitemap: {len(urls)}")
    blogs_2026 = []
    for u in urls:
        loc = u.find("ns:loc", ns)
        lastmod = u.find("ns:lastmod", ns)
        loc_text = loc.text if loc is not None else ""
        mod_text = lastmod.text if lastmod is not None else ""
        if "/blog/2026/" in loc_text:
            blogs_2026.append((mod_text, loc_text))

    blogs_2026.sort(reverse=True)
    print(f"2026 Blog posts ({len(blogs_2026)}):")
    for mod, loc in blogs_2026:
        print(f"  Lastmod: {mod} | URL: {loc}")

if __name__ == "__main__":
    check_2026_blogs()

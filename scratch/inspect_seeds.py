import httpx
import re
from bs4 import BeautifulSoup

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
}

def inspect_yt():
    r = httpx.get('https://www.youtube.com/@TheNavThethiShow', headers=headers, follow_redirects=True, timeout=10.0)
    print("YT Status:", r.status_code)
    soup = BeautifulSoup(r.text, 'html.parser')
    print("YT Title:", soup.title.string if soup.title else 'No title')
    desc = soup.find('meta', {'name': 'description'})
    print("YT Desc:", desc.get('content') if desc else 'No description')
    canon = soup.find('link', {'rel': 'canonical'})
    print("YT Canonical:", canon.get('href') if canon else 'No canonical')
    
    # Check for links in ytInitialData
    links = re.findall(r'https?://[^\s\"\'<>]+', r.text)
    socials = set(l for l in links if any(s in l for s in ('navthethi', 'linkedin', 'instagram', 'facebook', 'twitter', 'x.com')))
    for s in sorted(socials):
        print("  YT Social/Ext link:", s)

def inspect_hub():
    r = httpx.get('https://go.navthethi.com', headers=headers, follow_redirects=True, timeout=10.0)
    print("\nHub Status:", r.status_code)
    soup = BeautifulSoup(r.text, 'html.parser')
    print("Hub Title:", soup.title.string if soup.title else 'No title')
    desc = soup.find('meta', {'name': 'description'})
    print("Hub Desc:", desc.get('content') if desc else 'No description')
    for a in soup.find_all('a', href=True):
        print("  Hub Link:", a.get_text(strip=True), "->", a['href'])

if __name__ == '__main__':
    inspect_yt()
    inspect_hub()

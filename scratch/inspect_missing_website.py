import csv
import re
from urllib.parse import urlparse

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    yo_rows = list(csv.DictReader(f))

def is_video(r):
    u = r['url'].lower()
    t = r['title'].lower()
    k = r['keyword'].lower()
    if any(x in u for x in ['youtube.com', 'youtu.be', 'vimeo.com', 'riverside.fm', 'riverside.com']):
        return True
    if any(x in u for x in ['podcasts.apple.com', 'spotify.com']):
        return True
    if 'podcast' in t or 'podcast' in k:
        return True
    if k.startswith('tnt') and any(c.isdigit() for c in k):
        return True
    if k.startswith('cmc') and any(c.isdigit() for c in k):
        return True
    if k.startswith('ytb') or k.startswith('app') or k.startswith('spt'):
        return True
    return False

non_vid = [r for r in yo_rows if not is_video(r)]

with open('knowledge_base/Website.md', encoding='utf-8', errors='replace') as f:
    text = f.read()

pattern = r'(### Website Entry (\d+):([^\n]+)\nSource URL: ([^\n]+)\n)(Topic Link: [^\n]+\n)?'
matches = list(re.finditer(pattern, text))
missing = [m for m in matches if not m.group(5)]

print(f'Total missing in Website.md: {len(missing)}')
for m in missing:
    num = m.group(2)
    title = m.group(3).strip()
    url = m.group(4).strip()
    
    # search non_vid
    found = []
    for r in non_vid:
        u = r['url'].strip()
        kw = r['keyword'].strip()
        short = f"https://nav.ac/{kw}"
        if url.rstrip('/') == u.rstrip('/'):
            found.append((short, u, 'exact'))
        else:
            p1 = re.search(r'\d{4}/\d{2}/[^/?#]+', url)
            p2 = re.search(r'\d{4}/\d{2}/[^/?#]+', u)
            if p1 and p2 and p1.group(0) == p2.group(0):
                found.append((short, u, 'slug'))
    if found:
        print(f"Entry {num} MATCH: {url} -> {found[0][0]} (matched {found[0][1]})")
    else:
        # Check general mappings
        # e.g., if blog article -> blog shortlink https://nav.ac/zkqht or home page https://nav.ac/hmred
        pass

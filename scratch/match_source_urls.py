import os
import re
import csv
from urllib.parse import urlparse

# Load non-video catalog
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

url_map = {}
slug_map = {}
for r in non_vid:
    u = r['url'].strip()
    kw = r['keyword'].strip()
    short = f"https://nav.ac/{kw}"
    url_map[u] = short
    url_map[u.rstrip('/')] = short
    
    p = urlparse(u)
    clean_u = f"{p.scheme}://{p.netloc}{p.path}"
    url_map[clean_u] = short
    url_map[clean_u.rstrip('/')] = short
    
    m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', u)
    if m:
        slug = m.group(1)
        slug_map[slug] = short
        # Also filename without html
        fname = os.path.basename(slug).replace('.html', '')
        slug_map[fname] = short

print(f"Total non-video shortlinks: {len(non_vid)}")
print(f"Indexed URL map entries: {len(url_map)}, Slug map entries: {len(slug_map)}")

kb_dir = 'knowledge_base'
files = sorted([f for f in os.listdir(kb_dir) if f.endswith('.md')])

matches_found = []

for fname in files:
    fpath = os.path.join(kb_dir, fname)
    with open(fpath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        
    for idx, line in enumerate(lines):
        m = re.match(r'^(Source URL:\s*)(https?://[^\s]+)', line)
        if m:
            s_url = m.group(2).strip()
            # check if next line is Topic Link
            next_line = lines[idx+1] if idx+1 < len(lines) else ''
            if 'Topic Link:' in next_line:
                continue
                
            # Skip youtube
            if 'youtube.com' in s_url.lower() or 'youtu.be' in s_url.lower():
                continue
                
            matched_short = (
                url_map.get(s_url) or 
                url_map.get(s_url.rstrip('/'))
            )
            
            if not matched_short:
                p = urlparse(s_url)
                clean_s = f"{p.scheme}://{p.netloc}{p.path}"
                matched_short = url_map.get(clean_s) or url_map.get(clean_s.rstrip('/'))
                
            if not matched_short:
                m_slug = re.search(r'(\d{4}/\d{2}/[^/?#]+)', s_url)
                if m_slug:
                    matched_short = slug_map.get(m_slug.group(1))
                    if not matched_short:
                        fname_slug = os.path.basename(m_slug.group(1)).replace('.html', '')
                        matched_short = slug_map.get(fname_slug)
                        
            if matched_short:
                matches_found.append({
                    'file': fname,
                    'line': idx + 1,
                    'actual_link': s_url,
                    'short_link': matched_short
                })
            else:
                # print unmatched
                # print(f"Unmatched: {fname}:{idx+1}: {s_url}")
                pass

print(f"\nTotal Source URL matches found that need Topic Link: {len(matches_found)}")
for m in matches_found:
    print(f"{m['file']}:L{m['line']}: {m['actual_link']} -> {m['short_link']}")

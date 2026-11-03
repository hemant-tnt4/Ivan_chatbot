import re, csv

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    rows = list(csv.DictReader(f))

url_map = {}
for r in rows:
    url = r['url'].strip()
    kw = r['keyword'].strip()
    short = f"https://nav.ac/{kw}"
    url_map[url] = short
    url_map[url.rstrip('/')] = short
    m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', url)
    if m:
        path = m.group(1)
        url_map[path] = short

with open('knowledge_base/Digital Transformation.md', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

entries = re.split(r'(## Website Entry \d+:? [^\n]+)', content)
print(f"Total Digital Transformation entries splits: {len(entries)}")

found_entries = []
for i in range(1, len(entries), 2):
    header = entries[i]
    body = entries[i+1] if i+1 < len(entries) else ""
    source_url_m = re.search(r'Source URL:\s*([^\s\n]+)', body)
    has_topic_link = 'Topic Link:' in body
    source_url = source_url_m.group(1) if source_url_m else None
    
    matched = None
    if source_url and ('youtube.com' not in source_url and 'youtu.be' not in source_url):
        matched = url_map.get(source_url) or url_map.get(source_url.rstrip('/'))
        if not matched:
            m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', source_url)
            if m and m.group(1) in url_map:
                matched = url_map[m.group(1)]
    found_entries.append((header, source_url, has_topic_link, matched))

for h, s, has_tl, matched in found_entries:
    print(f"{h.strip()} | has_TL: {has_tl} | Source: {s} | Short: {matched}")

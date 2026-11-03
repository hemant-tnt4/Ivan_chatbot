import csv, re

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    rows = list(csv.DictReader(f))

# Map normalized URL to short link
# Notice in yo_url.csv, URLs might be blog.navthethi.com or blog.navth.com or navthethi.com/blog
url_map = {}
for r in rows:
    url = r['url'].strip()
    kw = r['keyword'].strip()
    short = f"https://nav.ac/{kw}"
    url_map[url] = short
    url_map[url.rstrip('/')] = short
    
    # Path without domain
    # e.g., /2023/05/what-is-martech.html
    m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', url)
    if m:
        path = m.group(1)
        url_map[path] = short

print(f"URL map count: {len(url_map)}")

with open('knowledge_base/Website.md', 'r', encoding='utf-8', errors='replace') as f:
    content = f.read()

entries = re.split(r'(### Website Entry \d+:? [^\n]+)', content)
print(f"Total splits: {len(entries)}")

found_entries = []
for i in range(1, len(entries), 2):
    header = entries[i]
    body = entries[i+1] if i+1 < len(entries) else ""
    
    # Check Source URL
    source_url_m = re.search(r'Source URL:\s*([^\s\n]+)', body)
    has_topic_link = 'Topic Link:' in body
    
    source_url = source_url_m.group(1) if source_url_m else None
    found_entries.append((header, source_url, has_topic_link))

print(f"Total Website entries found: {len(found_entries)}")
with_tl = [e for e in found_entries if e[2]]
without_tl = [e for e in found_entries if not e[2]]
print(f"Entries WITH Topic Link: {len(with_tl)}")
print(f"Entries WITHOUT Topic Link: {len(without_tl)}")

# Check how many without Topic Link match url_map
can_match = 0
for h, s, _ in without_tl:
    if s:
        # Check direct or path
        matched = url_map.get(s) or url_map.get(s.rstrip('/'))
        if not matched:
            m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', s)
            if m and m.group(1) in url_map:
                matched = url_map[m.group(1)]
        if matched:
            can_match += 1
            print(f"Match: {h.strip()} | {s} --> {matched}")

print(f"Can add Topic Link to {can_match} out of {len(without_tl)} entries!")

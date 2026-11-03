import csv

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    rows = list(csv.DictReader(f))

results = []
for r in rows:
    u = r['url'].lower()
    t = r['title'].lower()
    k = r['keyword'].lower()
    if 'youtube' in u or 'youtu.be' in u or 'podcast' in t or 'podcast' in k or 'riverside' in u:
        continue
    for tgt in ['navthethi.com', 'go.navthethi', 'blog.nav', 'tnt4']:
        if tgt in u:
            results.append((r['keyword'], r['title'], r['url']))
            break

print(f"Total matching non-video rows: {len(results)}")
for kw, title, url in results:
    print(f"https://nav.ac/{kw} | {title} | {url}")

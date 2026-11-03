import glob, re
from urllib.parse import urlparse
from collections import Counter

kb_files = glob.glob('knowledge_base/*.md')
urls_by_domain = {}
all_non_yt = set()

for f in kb_files:
    content = open(f, encoding='utf-8', errors='replace').read()
    found = re.findall(r'https?://[^\s\)\]\"\'\`]+', content)
    for u in found:
        u_clean = u.rstrip('.,;:)"\'')
        if 'youtube.com' not in u_clean and 'youtu.be' not in u_clean:
            domain = urlparse(u_clean).netloc
            urls_by_domain.setdefault(domain, set()).add((f, u_clean))

for domain, items in sorted(urls_by_domain.items(), key=lambda x: len(x[1]), reverse=True):
    print(f"\nDomain: {domain} ({len(items)} unique URLs)")
    for f, u in sorted(items)[:10]:
        print(f"  [{f}] {u}")

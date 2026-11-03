import os
import re

kb_dir = 'knowledge_base'
files = sorted([f for f in os.listdir(kb_dir) if f.endswith('.md')])

for fname in files:
    fpath = os.path.join(kb_dir, fname)
    with open(fpath, encoding='utf-8', errors='replace') as f:
        text = f.read()
    
    entries = re.findall(r'(### Website Entry [^\n]+\n(?:[^\n]+\n){1,5})', text)
    source_urls = re.findall(r'Source URL: ([^\n]+)', text)
    topic_links = re.findall(r'Topic Link: ([^\n]+)', text)
    
    # Check any Source URL without Topic Link following within 3 lines
    pattern = r'(Source URL: ([^\n]+)\n)((?:[^\n]+\n){1,3})'
    missing = []
    for m in re.finditer(pattern, text):
        s_url = m.group(2).strip()
        following = m.group(3)
        if 'Topic Link:' not in following:
            missing.append(s_url)
            
    print(f"=== {fname} ===")
    print(f"  Source URLs: {len(source_urls)}, Topic Links: {len(topic_links)}, Source URLs missing Topic Link: {len(missing)}")
    if missing:
        for u in missing[:5]:
            print(f"    Missing: {u}")

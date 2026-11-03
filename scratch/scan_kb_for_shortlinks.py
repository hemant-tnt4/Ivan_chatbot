import csv
import os
import re
from urllib.parse import urlparse

catalog_path = r'C:\Users\Anish\.gemini\antigravity-ide\brain\e78f6976-4cb8-472a-81d0-681db284770d\short_links_filtered_catalog.csv'
with open(catalog_path, encoding='utf-8') as f:
    catalog = list(csv.DictReader(f))

print(f'Total non-video short links in catalog: {len(catalog)}')

# Build lookup index from catalog
url_to_short = {}
path_to_short = {}

for r in catalog:
    orig = r['Original Link'].strip()
    short = r['Short Link'].strip()
    
    # Strictly exclude any youtube or video
    if any(x in orig.lower() for x in ['youtube.com', 'youtu.be', 'vimeo.com']):
        continue
        
    url_to_short[orig] = short
    url_to_short[orig.rstrip('/')] = short
    
    p = urlparse(orig)
    clean_url = f'{p.scheme}://{p.netloc}{p.path}'
    if clean_url not in url_to_short:
        url_to_short[clean_url] = short
        url_to_short[clean_url.rstrip('/')] = short
        
    if p.path and len(p.path) > 5 and p.path != '/':
        path_to_short[p.path] = short
        path_to_short[p.path.rstrip('/')] = short
        base = os.path.basename(p.path)
        if len(base) > 10:
            path_to_short[base] = short

print(f'Indexed {len(url_to_short)} URL variants, {len(path_to_short)} path variants')

kb_dir = r'c:\Users\Anish\Desktop\New folder (2)\Ivan_chatbot\Ivan_chatbot\knowledge_base'
for fname in sorted(os.listdir(kb_dir)):
    if not fname.endswith('.md'):
        continue
    fpath = os.path.join(kb_dir, fname)
    with open(fpath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        
    print(f'=== {fname} ({len(lines)} lines) ===')
    matched = 0
    already_short = 0
    for idx, line in enumerate(lines):
        if 'nav.ac' in line:
            already_short += 1
            continue
        # Extract URLs in line
        urls = re.findall(r'https?://[^\s)\]\"\'><]+', line)
        for u in urls:
            u_clean = u.rstrip('.,;:')
            # Skip youtube
            if 'youtube.com' in u_clean.lower() or 'youtu.be' in u_clean.lower():
                continue
            p = urlparse(u_clean)
            clean_u = f'{p.scheme}://{p.netloc}{p.path}'
            base = os.path.basename(p.path)
            
            s = (url_to_short.get(u_clean) or 
                 url_to_short.get(u_clean.rstrip('/')) or 
                 url_to_short.get(clean_u) or 
                 url_to_short.get(clean_u.rstrip('/')) or 
                 path_to_short.get(p.path) or 
                 path_to_short.get(p.path.rstrip('/')) or 
                 path_to_short.get(base))
            if s:
                matched += 1
                if matched <= 10:
                    print(f'  L{idx+1}: {u_clean} -> {s}')
    print(f'  Matched un-shortened: {matched}, Already short: {already_short}')

import os
import re
import csv
from urllib.parse import urlparse

# Load filtered catalog
catalog_path = r'C:\Users\Anish\.gemini\antigravity-ide\brain\e78f6976-4cb8-472a-81d0-681db284770d\short_links_filtered_catalog.csv'
with open(catalog_path, encoding='utf-8') as f:
    catalog = list(csv.DictReader(f))

# Direct URL map
url_map = {}
slug_map = {}
title_map = {}

for r in catalog:
    orig = r['Original Link'].strip()
    short = r['Short Link'].strip()
    name = r['Name'].strip().lower()
    
    # Strictly exclude youtube/video
    if any(x in orig.lower() for x in ['youtube.com', 'youtu.be', 'vimeo.com']):
        continue
        
    url_map[orig] = short
    url_map[orig.rstrip('/')] = short
    
    p = urlparse(orig)
    clean_u = f"{p.scheme}://{p.netloc}{p.path}"
    url_map[clean_u] = short
    url_map[clean_u.rstrip('/')] = short
    
    m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', orig)
    if m:
        slug = m.group(1)
        slug_map[slug] = short
        base = os.path.basename(slug).replace('.html', '')
        slug_map[base] = short
        
    if len(name) > 10:
        title_map[name] = short

print(f"Loaded {len(catalog)} short links. Indexed {len(url_map)} URL keys, {len(slug_map)} slug keys.")

# Fallback canonical shortlinks for Nav Thethi assets
domain_fallbacks = [
    # E-books & Tools
    (re.compile(r'navthethi\.com/e-book/digital-transformation-with-our-digital-maturity-model', re.I), 'https://nav.ac/0kjrf'),
    (re.compile(r'navthethi\.com/e-book/?$', re.I), 'https://nav.ac/0kjrf'),
    (re.compile(r'go\.navthethi\.com/digital-maturity-assessment', re.I), 'https://nav.ac/dma7t'),
    (re.compile(r'dma\.navthethi\.com/?$', re.I), 'https://nav.ac/dma7t'),
    (re.compile(r'dma\.navthethi\.com/results/?', re.I), 'https://nav.ac/dmars'),
    (re.compile(r'digital-maturity-assessment-report-2026v1-SAMPLE\.pdf', re.I), 'https://nav.ac/dmars'),
    (re.compile(r'go\.navthethi\.com/survey-digital-maturity-benchmarking-2026', re.I), 'https://nav.ac/dmbs6'),
    (re.compile(r'smaf\.navthethi\.com/?$', re.I), 'https://nav.ac/sm94t'),
    (re.compile(r'automating-enterprise-diagnostics-dual-layer-genai-framework.*\.pdf', re.I), 'https://nav.ac/wpmaw'),
    (re.compile(r'forbes\.com/councils/forbescoachescouncil/2026/04/14/the-383-billion-ai-yield-crisis', re.I), 'https://nav.ac/nbu1i'),
    (re.compile(r'navthethi\.com/about-nav/?', re.I), 'https://nav.ac/about'),
    (re.compile(r'navthethi\.com/the-nav-thethi-show/?$', re.I), 'https://nav.ac/nsh0w'),
    (re.compile(r'linkedin\.com/in/navthethi/?', re.I), 'https://nav.ac/1nkdn'),
    (re.compile(r'linkedin\.com/company/TheNavThethi/?', re.I), 'https://nav.ac/nxtwt'),
    (re.compile(r'x\.com/TheNavThethi/?', re.I), 'https://nav.ac/nxtwt'),
    (re.compile(r'instagram\.com/TheNavThethi/?', re.I), 'https://nav.ac/nxtwt'),
    (re.compile(r'facebook\.com/TheNavThethi/?', re.I), 'https://nav.ac/nxtwt'),
    # General Blog / Articles portal fallback for blog.navthethi.com or navthethi.com/blog / columns
    (re.compile(r'navthethi\.com/(?:blog|columns|insights)/\d{4}/\d{2}/[^/?#]+', re.I), 'https://nav.ac/zkqht'),
    (re.compile(r'blog\.nav(?:thethi)?\.com/\d{4}/\d{2}/[^/?#]+', re.I), 'https://nav.ac/zkqht'),
]

kb_dir = 'knowledge_base'
files = sorted([f for f in os.listdir(kb_dir) if f.endswith('.md')])

all_targets = []

for fname in files:
    fpath = os.path.join(kb_dir, fname)
    with open(fpath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        
    for idx, line in enumerate(lines):
        line_num = idx + 1
        
        # Check if line already has nav.ac
        # If it's a Source URL line and the immediate next line is Topic Link: with nav.ac, skip!
        if idx + 1 < len(lines) and 'Topic Link:' in lines[idx+1] and 'nav.ac' in lines[idx+1]:
            continue
            
        urls = re.findall(r'https?://[^\s)\]\"\'><]+', line)
        for u in urls:
            u_clean = u.rstrip('.,;:)')
            
            # STRICT EXCLUSION: YouTube videos or channels or podcast audio platforms
            if any(yt in u_clean.lower() for yt in ['youtube.com', 'youtu.be', 'vimeo.com', 'spotify.com', 'podcasts.apple.com']):
                continue
            if 'nav.ac' in u_clean.lower():
                continue
                
            matched_short = (
                url_map.get(u_clean) or 
                url_map.get(u_clean.rstrip('/'))
            )
            
            if not matched_short:
                p = urlparse(u_clean)
                clean_u = f"{p.scheme}://{p.netloc}{p.path}"
                matched_short = url_map.get(clean_u) or url_map.get(clean_u.rstrip('/'))
                
            if not matched_short:
                m_slug = re.search(r'(\d{4}/\d{2}/[^/?#]+)', u_clean)
                if m_slug:
                    matched_short = slug_map.get(m_slug.group(1))
                    if not matched_short:
                        base = os.path.basename(m_slug.group(1)).replace('.html', '')
                        matched_short = slug_map.get(base)
                        
            if not matched_short:
                for pattern, short_fb in domain_fallbacks:
                    if pattern.search(u_clean):
                        matched_short = short_fb
                        break
                        
            if matched_short:
                all_targets.append({
                    'file': fname,
                    'line_num': line_num,
                    'line_text': line.strip(),
                    'actual_link': u_clean,
                    'short_link': matched_short
                })

print(f"\nTotal potential links across KB to update/enrich: {len(all_targets)}")
for t in all_targets[:30]:
    print(f"[{t['file']}:L{t['line_num']}] {t['actual_link']} -> {t['short_link']}")
if len(all_targets) > 30:
    print(f"... and {len(all_targets)-30} more.")

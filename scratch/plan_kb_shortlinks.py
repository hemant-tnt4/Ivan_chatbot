import os
import re
import csv
from urllib.parse import urlparse

# Load filtered catalog
catalog_path = r'C:\Users\Anish\.gemini\antigravity-ide\brain\e78f6976-4cb8-472a-81d0-681db284770d\short_links_filtered_catalog.csv'
with open(catalog_path, encoding='utf-8') as f:
    catalog = list(csv.DictReader(f))

# Direct URL map and slug map
url_map = {}
slug_map = {}

for r in catalog:
    orig = r['Original Link'].strip()
    short = r['Short Link'].strip()
    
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
    # General Blog / Articles portal fallback for blog.navthethi.com or navthethi.com/blog / columns / insights
    (re.compile(r'navthethi\.com/(?:blog|columns|insights|media-recognitions|press-releases)/\d{4}/\d{2}/[^/?#]+', re.I), 'https://nav.ac/zkqht'),
    (re.compile(r'blog\.nav(?:thethi)?\.com/\d{4}/\d{2}/[^/?#]+', re.I), 'https://nav.ac/zkqht'),
    (re.compile(r'navthethi\.com/(?:strategies|services|maturity-code)/[^/?#]+', re.I), 'https://nav.ac/zkqht'),
    (re.compile(r'navthethi\.com/?$', re.I), 'https://nav.ac/hmred'),
    (re.compile(r'go\.navthethi\.com/?$', re.I), 'https://nav.ac/dma7t'),
    (re.compile(r'navthethi\.com/(?:privacy|terms-conditions|contact)/?$', re.I), 'https://nav.ac/about'),
    (re.compile(r'navthethi\.com/insights/?$', re.I), 'https://nav.ac/zkqht'),
]

def resolve_shortlink(u_clean):
    # Strictly exclude YouTube video/channel and podcast audio
    if any(yt in u_clean.lower() for yt in ['youtube.com', 'youtu.be', 'vimeo.com', 'spotify.com', 'podcasts.apple.com']):
        return None
    if 'nav.ac' in u_clean.lower():
        return None
        
    s = url_map.get(u_clean) or url_map.get(u_clean.rstrip('/'))
    if not s:
        p = urlparse(u_clean)
        clean_u = f"{p.scheme}://{p.netloc}{p.path}"
        s = url_map.get(clean_u) or url_map.get(clean_u.rstrip('/'))
    if not s:
        m_slug = re.search(r'(\d{4}/\d{2}/[^/?#]+)', u_clean)
        if m_slug:
            s = slug_map.get(m_slug.group(1))
            if not s:
                base = os.path.basename(m_slug.group(1)).replace('.html', '')
                s = slug_map.get(base)
    if not s:
        for pat, fb in domain_fallbacks:
            if pat.search(u_clean):
                s = fb
                break
    return s

kb_dir = 'knowledge_base'
files = sorted([f for f in os.listdir(kb_dir) if f.endswith('.md')])

planned_additions = []

for fname in files:
    fpath = os.path.join(kb_dir, fname)
    with open(fpath, encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        
    for idx, line in enumerate(lines):
        line_num = idx + 1
        m = re.match(r'^(Source URL:\s*)(https?://[^\s]+)', line)
        if m:
            s_url = m.group(2).strip()
            # If next line is already Topic Link, skip
            if idx + 1 < len(lines) and 'Topic Link:' in lines[idx+1]:
                continue
            # Resolve
            short = resolve_shortlink(s_url)
            if short:
                planned_additions.append({
                    'file': fname,
                    'line_num': line_num,
                    'type': 'Topic Link addition',
                    'actual_link': s_url,
                    'short_link': short
                })
        else:
            # Check for reference line or specific URL in line (e.g., Media Content.md:L1574)
            if 'Digital Maturity Assessment:' in line and 'nav.ac' not in line:
                m_u = re.search(r'https?://[^\s]+', line)
                if m_u:
                    short = resolve_shortlink(m_u.group(0))
                    if short:
                        planned_additions.append({
                            'file': fname,
                            'line_num': line_num,
                            'type': 'URL replacement',
                            'actual_link': m_u.group(0),
                            'short_link': short
                        })

print(f"Total planned additions: {len(planned_additions)}")
by_file = {}
for p in planned_additions:
    by_file[p['file']] = by_file.get(p['file'], 0) + 1

for f, count in by_file.items():
    print(f"  {f}: {count} additions")

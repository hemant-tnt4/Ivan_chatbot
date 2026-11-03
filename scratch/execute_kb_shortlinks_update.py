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

def process_file(rel_path):
    if not os.path.exists(rel_path):
        return []
    with open(rel_path, 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        
    new_lines = []
    added_records = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        new_lines.append(line)
        
        m = re.match(r'^(Source URL:\s*)(https?://[^\s]+)', line)
        if m:
            s_url = m.group(2).strip()
            # Check if next line already has Topic Link
            has_topic_next = (i + 1 < len(lines) and 'Topic Link:' in lines[i+1])
            if not has_topic_next:
                short = resolve_shortlink(s_url)
                if short:
                    topic_line = f"Topic Link: [{short}]({short})\n"
                    new_lines.append(topic_line)
                    # Line number of newly inserted line
                    new_line_num = len(new_lines)
                    added_records.append({
                        'file': os.path.basename(rel_path),
                        'line_num': new_line_num,
                        'actual_link': s_url,
                        'short_link': short
                    })
        elif 'Digital Maturity Assessment:' in line and 'nav.ac' not in line:
            m_u = re.search(r'https?://[^\s]+', line)
            if m_u:
                orig_url = m_u.group(0)
                short = resolve_shortlink(orig_url)
                if short:
                    replaced_line = line.replace(orig_url, short)
                    new_lines[-1] = replaced_line
                    added_records.append({
                        'file': os.path.basename(rel_path),
                        'line_num': len(new_lines),
                        'actual_link': orig_url,
                        'short_link': short
                    })
        i += 1
        
    with open(rel_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
        
    return added_records

target_files = [
    'knowledge_base/Website.md',
    'knowledge_base/Media Content.md',
    'knowledge_base/Podcasts.md',
    'knowledge_base/Maturity Code & AI Strategy Governance.md',
    'knowledge_base/SMAF 5x5 With Piller.md',
    'knowledge_base/Nav Thethi Profile.md',
    'knowledge_base/TNT4 Company.md',
    'knowledge_base/Digital Transformation.md',
]

all_records = []
for tf in target_files:
    recs = process_file(tf)
    all_records.extend(recs)
    # Also process in duplicate repo Ivan_chatbot-Ivan_chatbot_02
    dup_path = os.path.join('Ivan_chatbot-Ivan_chatbot_02', tf)
    if os.path.exists(dup_path):
        process_file(dup_path)

print(f"Total shortlinks successfully added to knowledge base: {len(all_records)}")

# Save records to CSV
out_csv = 'scratch/added_shortlinks_report.csv'
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['file', 'line_num', 'actual_link', 'short_link'])
    writer.writeheader()
    writer.writerows(all_records)

print(f"Saved report to {out_csv}")

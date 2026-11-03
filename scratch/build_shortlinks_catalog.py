import csv
import glob
import re
import os
import pprint

def is_video_url(url: str) -> bool:
    u = url.lower()
    return "watch?v=" in u or "youtu.be/" in u or "vimeo.com" in u or "/embed/" in u or "/v/" in u

canonical_to_short = {}
short_to_canonical = {}

# 1. Start with KB files
for p in sorted(glob.glob('knowledge_base/*.md')):
    with open(p, encoding='utf-8') as f:
        content = f.read()
    sections = re.split(r'\n(?=#{1,4}\s+|\d+\.\s+)', content)
    for sec in sections:
        source_m = re.search(r'Source URL:\s*([^\s\n]+)', sec)
        topic_m = re.search(r'Topic Link:\s*\[?(https?://nav\.ac/[^\s\]\)]+)', sec)
        if source_m and topic_m:
            src = source_m.group(1).strip()
            top = topic_m.group(1).strip().rstrip(')')
            if not is_video_url(src):
                canonical_to_short[src] = top
                short_to_canonical[top] = src

# 2. Key resources & official channels/website
known = {
    # Website
    'https://www.navthethi.com': 'https://nav.ac/hmred',
    'https://www.navthethi.com/': 'https://nav.ac/hmred',
    'https://navthethi.com': 'https://nav.ac/hmred',
    'https://navthethi.com/': 'https://nav.ac/hmred',
    'https://blog.navthethi.com': 'https://nav.ac/zkqht',
    'https://blog.navthethi.com/': 'https://nav.ac/zkqht',
    'https://www.navthethi.com/about-nav': 'https://nav.ac/about',
    'https://www.navthethi.com/about-nav/': 'https://nav.ac/about',
    'https://www.navthethi.com/the-nav-thethi-show': 'https://nav.ac/nsh0w',
    'https://www.navthethi.com/the-nav-thethi-show/': 'https://nav.ac/nsh0w',
    'https://www.navthethi.com/e-book/digital-transformation-with-our-digital-maturity-model/': 'https://nav.ac/0kjrf',
    'https://www.navthethi.com/e-book/digital-transformation-with-our-digital-maturity-model': 'https://nav.ac/0kjrf',

    # YouTube Channels
    'https://www.youtube.com/@TheNavThethiShow': 'https://nav.ac/ytbch',
    'https://www.youtube.com/@TheNavThethiShow/': 'https://nav.ac/ytbch',
    'https://youtube.com/@TheNavThethiShow': 'https://nav.ac/ytbch',
    'https://youtube.com/@TheNavThethiShow/': 'https://nav.ac/ytbch',
    'https://www.youtube.com/@TheNavThethi': 'https://nav.ac/ny0tb',
    'https://www.youtube.com/@TheNavThethi/': 'https://nav.ac/ny0tb',
    'https://youtube.com/@TheNavThethi': 'https://nav.ac/ny0tb',
    'https://youtube.com/@TheNavThethi/': 'https://nav.ac/ny0tb',
    'https://www.youtube.com/@MaturityCode': 'https://nav.ac/mtrcd',
    'https://www.youtube.com/@MaturityCode/': 'https://nav.ac/mtrcd',
    'https://youtube.com/@MaturityCode': 'https://nav.ac/mtrcd',
    'https://youtube.com/@MaturityCode/': 'https://nav.ac/mtrcd',
    'https://www.youtube.com/@maturitycode': 'https://nav.ac/mtrcd',
    'https://www.youtube.com/@maturitycode/': 'https://nav.ac/mtrcd',
    'https://youtube.com/@maturitycode': 'https://nav.ac/mtrcd',
    'https://youtube.com/@maturitycode/': 'https://nav.ac/mtrcd',

    # Social & Professional
    'https://www.linkedin.com/in/navthethi': 'https://nav.ac/1nkdn',
    'https://www.linkedin.com/in/navthethi/': 'https://nav.ac/1nkdn',
    'https://linkedin.com/in/navthethi': 'https://nav.ac/1nkdn',
    'https://linkedin.com/in/navthethi/': 'https://nav.ac/1nkdn',

    # Tools, Assessments & Reports
    'https://go.navthethi.com/digital-maturity-assessment': 'https://nav.ac/dma7t',
    'https://go.navthethi.com/digital-maturity-assessment/': 'https://nav.ac/dma7t',
    'https://go.navthethi.com/survey-digital-maturity-benchmarking-2026': 'https://nav.ac/dmbs6',
    'https://go.navthethi.com/survey-digital-maturity-benchmarking-2026/': 'https://nav.ac/dmbs6',
    'https://assets.navthethi.com/reports/digital-maturity-assessment-report-2026v1-SAMPLE.pdf': 'https://nav.ac/dmars',
    'https://www.navthethi.com/blog/2026/02/the-5-universal-blockers-to-digital-growth.html': 'https://nav.ac/5rimr',
    'https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html': 'https://nav.ac/zkqht',
    'https://www.forbes.com/councils/forbescoachescouncil/2026/04/14/the-383-billion-ai-yield-crisis-how-strategic-maturity-can-help-address-the-alignment-gap/': 'https://nav.ac/nbu1i',
    'https://assets.navthethi.com/whitepaper/automating-enterprise-diagnostics-dual-layer-genai-framework-and-the-microeconomic-reality-of-the-ai-yield-crisis.pdf': 'https://nav.ac/wpmaw',
}

for c, s in known.items():
    canonical_to_short[c] = s
    if s not in short_to_canonical:
        short_to_canonical[s] = c

# 3. Add yo_url.csv (skip only video watch links, keep channels and articles)
yo_path = r'scratch/yo_url.csv'
if os.path.exists(yo_path):
    with open(yo_path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            kw = r.get('keyword', '').strip()
            u = r.get('url', '').strip()
            if not kw or not u or is_video_url(u):
                continue
            short = f'https://nav.ac/{kw}'
            if short not in short_to_canonical:
                short_to_canonical[short] = u
            if u not in canonical_to_short:
                canonical_to_short[u] = short

file_content = f'''"""
Canonical Shortlinks Catalog for Nav Thethi Knowledge Base and Resources.

Maps canonical / original long URLs to verified shortlinks (https://nav.ac/...)
and provides reverse lookups and slug-based resolution.
"""

import re
from typing import Dict, Optional
from urllib.parse import urlparse

CANONICAL_TO_SHORTLINK: Dict[str, str] = {pprint.pformat(canonical_to_short, width=120)}

SHORTLINK_TO_CANONICAL: Dict[str, str] = {pprint.pformat(short_to_canonical, width=120)}


def get_shortlink_for_url(
    url: str,
    dynamic_map: Optional[Dict[str, str]] = None
) -> Optional[str]:
    """
    Lookup verified shortlink (https://nav.ac/...) for a given URL.
    Checks dynamic map (e.g. from retrieved evidence), exact URL,
    URL without trailing slash, and path/slug matches.
    Excludes YouTube video episode watch URLs (which use video titles).
    """
    if not url:
        return None

    # Exclude YouTube video episodes (e.g. watch?v= or youtu.be/)
    u_lower = url.lower()
    if "watch?v=" in u_lower or "youtu.be/" in u_lower or "/embed/" in u_lower or "/v/" in u_lower:
        return None

    norm = url.rstrip("/")

    if dynamic_map:
        if url in dynamic_map:
            return dynamic_map[url]
        if norm in dynamic_map:
            return dynamic_map[norm]

    if url in CANONICAL_TO_SHORTLINK:
        return CANONICAL_TO_SHORTLINK[url]
    if norm in CANONICAL_TO_SHORTLINK:
        return CANONICAL_TO_SHORTLINK[norm]

    # Match by path/slug for blog posts or articles
    p = urlparse(url)
    slug_match = re.search(r"(\\d{{4}}/\\d{{2}}/[^/?#]+)", p.path)
    if slug_match:
        slug = slug_match.group(1)
        for canon, short in CANONICAL_TO_SHORTLINK.items():
            if slug in canon:
                return short

    return None


def get_canonical_for_shortlink(
    short_url: str,
    dynamic_rev: Optional[Dict[str, str]] = None
) -> Optional[str]:
    """
    Lookup original canonical long URL for a verified shortlink.
    Checks dynamic map, exact short URL, and short URL without trailing slash.
    """
    if not short_url:
        return None

    norm = short_url.rstrip("/")

    if dynamic_rev:
        if short_url in dynamic_rev:
            return dynamic_rev[short_url]
        if norm in dynamic_rev:
            return dynamic_rev[norm]

    if short_url in SHORTLINK_TO_CANONICAL:
        return SHORTLINK_TO_CANONICAL[short_url]
    if norm in SHORTLINK_TO_CANONICAL:
        return SHORTLINK_TO_CANONICAL[norm]

    return None
'''

targets = [
    'app/orchestration/shortlinks_catalog.py',
    '../Ivan_chatbot-Ivan_chatbot_02/app/orchestration/shortlinks_catalog.py',
    'Ivan_chatbot-Ivan_chatbot_02/app/orchestration/shortlinks_catalog.py',
]

for t in targets:
    try:
        os.makedirs(os.path.dirname(t), exist_ok=True)
        with open(t, 'w', encoding='utf-8') as f:
            f.write(file_content)
        print(f'Wrote {t} successfully!')
    except Exception as e:
        print(f'Could not write to {t}: {e}')

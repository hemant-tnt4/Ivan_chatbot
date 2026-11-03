import csv, re

# Load yo_url.csv
with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    rows = list(csv.DictReader(f))

def is_video_or_podcast(r):
    url = r['url'].lower()
    title = r['title'].lower()
    kw = r['keyword'].lower()
    if any(x in url for x in ['youtube.com', 'youtu.be', 'vimeo.com', 'riverside.fm', 'riverside.com']):
        return True
    if any(x in url for x in ['podcasts.apple.com', 'spotify.com', 'podcast']):
        return True
    if 'podcast' in title or 'podcast' in kw:
        return True
    if kw.startswith('tnt') and any(c.isdigit() for c in kw):
        return True
    if kw.startswith('cmc') and any(c.isdigit() for c in kw):
        return True
    if kw.startswith('ytb') or kw.startswith('app') or kw.startswith('spt'):
        return True
    return False

filtered = [r for r in rows if not is_video_or_podcast(r)]

url_map = {}
for r in filtered:
    url = r['url'].strip()
    kw = r['keyword'].strip()
    short = f"https://nav.ac/{kw}"
    url_map[url] = short
    url_map[url.rstrip('/')] = short
    # Date path
    m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', url)
    if m:
        path = m.group(1)
        url_map[path] = short

def update_website_file(filepath):
    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()

    # Pattern for Website entries:
    # (### Website Entry \d+:? [^\n]+\nSource URL: ([^\n]+)\n)(?!Topic Link:)
    def add_topic_link(match):
        full_match = match.group(0)
        entry_header = match.group(1)
        source_url = match.group(2).strip()
        
        # Strictly skip YouTube!
        if 'youtube.com' in source_url.lower() or 'youtu.be' in source_url.lower():
            return full_match
        
        # Check if matched in url_map
        matched_short = url_map.get(source_url) or url_map.get(source_url.rstrip('/'))
        if not matched_short:
            m = re.search(r'(\d{4}/\d{2}/[^/?#]+)', source_url)
            if m and m.group(1) in url_map:
                matched_short = url_map[m.group(1)]
        
        if matched_short:
            return f"{entry_header}Source URL: {source_url}\nTopic Link: [{matched_short}]({matched_short})\n"
        return full_match

    # Apply replacement
    pattern = re.compile(r'(### Website Entry \d+:? [^\n]+\n)Source URL: ([^\n]+)\n(?!Topic Link:)', re.MULTILINE)
    new_content, count = pattern.subn(add_topic_link, content)
    print(f"{filepath}: Added Topic Link to {count} entries.")
    
    # Also replace direct links in text
    replacements = [
        # Sample Report
        ("https://assets.navthethi.com/reports/digital-maturity-assessment-report-2026v1-SAMPLE.pdf", "https://nav.ac/dmars"),
        # Forbes article
        ("https://www.forbes.com/councils/forbescoachescouncil/2026/04/14/the-383-billion-ai-yield-crisis-how-strategic-maturity-can-help-address-the-alignment-gap/", "https://nav.ac/nbu1i"),
        # DMA assessment
        ("https://go.navthethi.com/digital-maturity-assessment", "https://nav.ac/dma7t"),
    ]
    for old_url, new_url in replacements:
        if old_url in new_content:
            new_content = new_content.replace(old_url, new_url)
            print(f"{filepath}: Replaced {old_url} with {new_url}")

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(new_content)

update_website_file('knowledge_base/Website.md')
update_website_file('Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Website.md')

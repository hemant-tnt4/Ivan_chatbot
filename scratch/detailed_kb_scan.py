import glob, re, csv
from urllib.parse import urlparse, parse_qs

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

# Only non-video / non-podcast
filtered = [r for r in rows if not is_video_or_podcast(r)]

# Create mapping dictionary
# Map url -> short_link
# Also handle variations (trailing slashes, http vs https)
url_map = {}
for r in filtered:
    orig = r['url'].strip()
    short = f"https://nav.ac/{r['keyword'].strip()}"
    url_map[orig] = short
    url_map[orig.rstrip('/')] = short
    if orig.startswith('https://'):
        url_map[orig.replace('https://', 'http://')] = short
        url_map[orig.replace('https://', 'http://').rstrip('/')] = short
    elif orig.startswith('http://'):
        url_map[orig.replace('http://', 'https://')] = short
        url_map[orig.replace('http://', 'https://').rstrip('/')] = short

print(f"Total URL map keys: {len(url_map)}")

kb_dirs = [
    'knowledge_base',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base'
]

total_replacements = 0
for kb_dir in kb_dirs:
    print(f"\n--- Scanning {kb_dir} ---")
    files = glob.glob(f"{kb_dir}/*.md")
    for filepath in files:
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()
        
        # Find all URLs in content
        # Note: Do not match YouTube URLs!
        found = re.findall(r'https?://[^\s\)\]\"\'\`]+', content)
        file_matches = 0
        for u in found:
            u_clean = u.rstrip('.,;:')
            # Skip youtube
            if 'youtube.com' in u_clean.lower() or 'youtu.be' in u_clean.lower():
                continue
            if u_clean in url_map or u_clean.rstrip('/') in url_map:
                file_matches += 1
        if file_matches > 0:
            print(f"  {filepath}: {file_matches} URLs match")
            total_replacements += file_matches

print(f"\nTotal potential replacements across all files: {total_replacements}")

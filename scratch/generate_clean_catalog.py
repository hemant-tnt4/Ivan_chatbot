import csv, re
from collections import defaultdict

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    rows = list(csv.DictReader(f))

def is_excluded(r):
    url = r['url'].lower()
    title = r['title'].lower()
    kw = r['keyword'].lower()
    if any(x in url for x in ['youtube.com', 'youtu.be', 'vimeo.com', 'riverside.fm', 'riverside.com']):
        return True
    if any(x in url for x in ['podcasts.apple.com', 'spotify.com', 'podcast']):
        return True
    if any(k in text for text in [url, title, kw] for k in ['webinar', 'podcast']):
        return True
    if kw.startswith('tnt') and any(c.isdigit() for c in kw):
        return True
    if kw.startswith('cmc') and any(c.isdigit() for c in kw):
        return True
    if kw.startswith('ytb') or kw.startswith('app') or kw.startswith('spt'):
        return True
    return False

valid_rows = [r for r in rows if not is_excluded(r)]

def get_clean_category(r):
    url = r['url'].lower()
    title = r['title'].lower()
    kw = r['keyword'].lower()

    # 1. Assessments & E-Books
    if any(k in kw for k in ['dma7t', 'dmars', '0kjrf', 'dmbs6', 'dmbol']) or 'dma.navthethi.com' in url or 'smaf.navthethi.com' in url or 'survey' in url or 'e-book' in url:
        return "1. Strategic Assessments, Maturity Tools & E-Books"
    
    # 2. Whitepapers & Research Reports
    if 'whitepaper' in url or 'reports' in url or 'pdf' in url or 'docs.google.com' in url:
        return "2. Whitepapers, Executive Reports & Research"

    # 3. External Press & Major Publications (Forbes, CMSWire, CMO Council, CXM, etc.)
    if any(d in url for d in ['forbes.com', 'cmswire.com', 'cmocouncil.org', 'cxm.co.uk', 'siliconindia.com', 'apnews.com', 'marketingmagnified.com', 'digitalmarketing-conference.com', 'cmoalliance.com', 'mattsenkumar.com', 'sas.com', 'msn.com', 'leadersexcellence.com', 'digitalconfex.com', 'badges.education', 'adplist.org']):
        return "3. External Press & Industry Media Features"

    # 4. LinkedIn
    if 'linkedin.com' in url:
        return "4. LinkedIn Articles & Professional Presence"

    # 5. AI & Tech
    if any(k in title for k in ['ai', 'artificial intelligence', 'generative ai', 'gpt', 'llm', 'machine learning', 'talk to ads']):
        return "5. Thought Leadership: AI Strategy & Generative AI"

    # 6. CX & HX
    if any(k in title for k in ['customer experience', 'cx', 'human experience', 'omnichannel', 'brand loyalty', 'customer engagement', 'silence of the customer', 'dopamine', 'journey', 'experience']):
        return "6. Thought Leadership: Customer Experience (CX) & Human Experience"

    # 7. EX & Leadership
    if any(k in title for k in ['employee experience', 'ex', 'employee engagement', 'leadership', 'team', 'perception', 'boss', 'caring']):
        return "7. Thought Leadership: Leadership & Employee Experience (EX)"

    # 8. MarTech & B2B
    if any(k in title for k in ['martech', 'marketing technology', 'marketing', 'b2b', 'vuca']):
        return "8. Thought Leadership: Marketing Technology (MarTech) & B2B Strategy"

    # 9. SEO & Taxonomy
    if any(k in title for k in ['seo', 'taxonomy', 'metadata', 'information architecture', 'web strategy', 'analytics', 'content']):
        return "9. Thought Leadership: SEO, Content Architecture & Web Strategy"

    # 10. Transformation & General
    if any(k in title for k in ['digital transformation', 'transformation', 'disruption', 'operating model', 'growth', 'transportation']):
        return "10. Thought Leadership: Digital Transformation & Strategy"

    return "11. Corporate Portals, Tools & Profiles"

cat_groups = defaultdict(list)
for r in valid_rows:
    cat_groups[get_clean_category(r)].append(r)

output_md = r"C:\Users\Anish\.gemini\antigravity-ide\brain\e78f6976-4cb8-472a-81d0-681db284770d\short_links_filtered_catalog.md"
with open(output_md, 'w', encoding='utf-8') as f:
    f.write("# Nav Thethi Short Links Directory (Excluding YouTube, Podcasts & Webinars)\n\n")
    f.write(f"Total Filtered Links: **{len(valid_rows)}**\n\n")
    f.write("All video links (YouTube videos, channels, podcast episodes, and webinars) have been strictly excluded. Below are the verified short links (`https://nav.ac/{keyword}`) for assessments, whitepapers, press articles, blogs, and corporate tools.\n\n")
    
    for cat in sorted(cat_groups.keys()):
        items = cat_groups[cat]
        f.write(f"## {cat} ({len(items)} Links)\n\n")
        f.write("| # | Name | Original Link | Short Link | Clicks |\n")
        f.write("|---|---|---|---|---|\n")
        for idx, r in enumerate(items, 1):
            name = r['title'].replace('|', '-').replace('\n', ' ').strip()
            url = r['url'].strip()
            short = f"https://nav.ac/{r['keyword'].strip()}"
            f.write(f"| {idx} | {name} | [{url}]({url}) | [{short}]({short}) | {r['clicks']} |\n")
        f.write("\n")

print(f"Generated clean catalog at {output_md}")
for cat in sorted(cat_groups.keys()):
    print(f"  {cat}: {len(cat_groups[cat])}")

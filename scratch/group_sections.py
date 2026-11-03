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
print(f"Total valid non-video/podcast/webinar links: {len(valid_rows)}")

# Write a script to group them into clean presentation sections
def get_section(r):
    url = r['url'].lower()
    title = r['title'].lower()
    kw = r['keyword'].lower()
    
    if any(k in kw for k in ['dma', 'sm94t', '0kjrf', 'fo11w', 'hmred', 'matur']) or 'dma.navthethi.com' in url or 'smaf.navthethi.com' in url:
        return "1. Strategic Assessments & Frameworks"
    if 'assets.navthethi.com' in url or 'whitepaper' in url or 'report' in url or 'docs.google.com' in url or 'survey' in url:
        return "2. Whitepapers, Research & Executive Reports"
    if any(d in url for d in ['forbes.com', 'cmswire.com', 'cmocouncil.org', 'cxm.co.uk', 'siliconindia.com', 'apnews.com', 'marketingmagnified.com', 'digitalmarketing-conference.com', 'cmoalliance.com', 'mattsenkumar.com', 'sas.com', 'msn.com', 'leadersexcellence.com', 'digitalconfex.com', 'badges.education', 'adplist.org']):
        return "3. External Press & Major Publications"
    if 'linkedin.com' in url:
        return "4. LinkedIn Articles & Professional Thought Leadership"
    if any(k in title for k in ['ai', 'artificial intelligence', 'generative ai', 'gpt', 'llm', 'machine learning', 'talk to ads']):
        return "5. Thought Leadership: AI Strategy, Generative AI & Technology"
    if any(k in title for k in ['customer experience', 'cx', 'human experience', 'omnichannel', 'brand loyalty', 'customer engagement', 'silence of the customer', 'dopamine']):
        return "6. Thought Leadership: Customer Experience (CX) & Human Experience"
    if any(k in title for k in ['digital transformation', 'transformation', 'disruption', 'operating model', 'growth', 'transportation']):
        return "7. Thought Leadership: Digital Transformation & Strategy"
    if any(k in title for k in ['employee experience', 'ex', 'employee engagement', 'leadership', 'team', 'perception']):
        return "8. Thought Leadership: Leadership, Talent & Employee Experience (EX)"
    if any(k in title for k in ['martech', 'marketing technology', 'marketing', 'b2b', 'vuca']):
        return "9. Thought Leadership: Marketing Technology (MarTech) & B2B Strategy"
    if any(k in title for k in ['seo', 'taxonomy', 'metadata', 'information architecture', 'web strategy', 'analytics', 'content']):
        return "10. Thought Leadership: SEO, Content Architecture, Taxonomy & Web Strategy"
    return "11. Corporate Portals, Biographies & Tools"

sections = defaultdict(list)
for r in valid_rows:
    sections[get_section(r)].append(r)

for sec in sorted(sections.keys()):
    print(f"\n{sec}: {len(sections[sec])} links")

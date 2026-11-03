import glob, re
from detailed_kb_scan import url_map

for fpath in ['knowledge_base/Maturity Code & AI Strategy Governance.md', 'knowledge_base/Media Content.md', 'knowledge_base/Nav Thethi Profile.md']:
    content = open(fpath, encoding='utf-8', errors='replace').read()
    found = re.findall(r'https?://[^\s\)\]\"\'\`]+', content)
    print(f"\n--- {fpath} ---")
    for u in found:
        u_clean = u.rstrip('.,;:')
        if u_clean in url_map or u_clean.rstrip('/') in url_map:
            short = url_map.get(u_clean) or url_map.get(u_clean.rstrip('/'))
            print(f"  {u_clean}  -->  {short}")

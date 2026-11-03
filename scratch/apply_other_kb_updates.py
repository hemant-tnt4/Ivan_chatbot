import os

files_to_update = [
    'knowledge_base/Media Content.md',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Media Content.md',
    'knowledge_base/Maturity Code & AI Strategy Governance.md',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Maturity Code & AI Strategy Governance.md',
    'knowledge_base/Nav Thethi Profile.md',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Nav Thethi Profile.md',
    'knowledge_base/SMAF 5x5 With Piller.md',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base/SMAF 5x5 With Piller.md',
    'knowledge_base/Digital Transformation.md',
    'Ivan_chatbot-Ivan_chatbot_02/knowledge_base/Digital Transformation.md',
]

replacements = [
    ("https://www.forbes.com/councils/forbescoachescouncil/2026/04/14/the-383-billion-ai-yield-crisis-how-strategic-maturity-can-help-address-the-alignment-gap/", "https://nav.ac/nbu1i"),
    ("https://assets.navthethi.com/reports/digital-maturity-assessment-report-2026v1-SAMPLE.pdf", "https://nav.ac/dmars"),
    ("https://assets.navthethi.com/whitepaper/automating-enterprise-diagnostics-dual-layer-genai-framework-and-the-microeconomic-reality-of-the-ai-yield-crisis.pdf", "https://nav.ac/wpmaw"),
    ("https://go.navthethi.com/survey-digital-maturity-benchmarking-2026", "https://nav.ac/dmbs6"),
    ("https://dma.navthethi.com/results/", "https://nav.ac/dmars"),
    ("https://dma.navthethi.com/", "https://nav.ac/dma7t"),
    ("https://dma.navthethi.com", "https://nav.ac/dma7t"),
    ("https://smaf.navthethi.com/", "https://nav.ac/sm94t"),
    ("https://smaf.navthethi.com", "https://nav.ac/sm94t"),
]

for fpath in files_to_update:
    if not os.path.exists(fpath):
        continue
    with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    
    modified = False
    for old_url, new_url in replacements:
        if old_url in content:
            content = content.replace(old_url, new_url)
            modified = True
            print(f"{fpath}: Replaced {old_url} -> {new_url}")
            
    if modified:
        with open(fpath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Successfully updated {fpath}")

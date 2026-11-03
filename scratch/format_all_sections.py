from group_sections import sections

def print_section(sec_name):
    items = sections[sec_name]
    print(f"\n### {sec_name} ({len(items)} Links)")
    print("| # | Name | Link | Short Link |")
    print("|---|---|---|---|")
    for idx, r in enumerate(items, 1):
        name = r['title'].replace('|', '-').replace('\n', ' ').strip()
        url = r['url'].strip()
        short = f"https://nav.ac/{r['keyword'].strip()}"
        print(f"| {idx} | {name} | [{url}]({url}) | [{short}]({short}) |")

for sec in sorted(sections.keys()):
    print_section(sec)

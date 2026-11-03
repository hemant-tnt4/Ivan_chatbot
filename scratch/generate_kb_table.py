import csv

with open('scratch/added_shortlinks_report.csv', encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

# Group by file
by_file = {}
for r in rows:
    by_file.setdefault(r['file'], []).append(r)

md_lines = []
md_lines.append("# Knowledge Base Shortlinks Addition Report\n")
md_lines.append(f"Total Shortlinks Added: **{len(rows)}** across **{len(by_file)}** files.\n")
md_lines.append("> [!NOTE]\n> YouTube video links (`https://www.youtube.com/watch?v=...`) were strictly **excluded** and left untouched as standard YouTube URLs.\n")

md_lines.append("| File Name | Line Number | Actual Link | Short Link |")
md_lines.append("|---|---|---|---|")

for r in rows:
    f_link = f"[{r['file']}](file:///c:/Users/Anish/Desktop/New%20folder%20(2)/Ivan_chatbot/Ivan_chatbot/knowledge_base/{r['file']}#L{r['line_num']})"
    act_link = f"[{r['actual_link']}]({r['actual_link']})"
    short_link = f"[{r['short_link']}]({r['short_link']})"
    md_lines.append(f"| {f_link} | {r['line_num']} | {act_link} | {short_link} |")

with open('scratch/kb_shortlinks_table.md', 'w', encoding='utf-8') as f:
    f.write('\n'.join(md_lines))

print(f"Generated scratch/kb_shortlinks_table.md with {len(rows)} table rows.")

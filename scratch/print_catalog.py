import csv

catalog_path = r'C:\Users\Anish\.gemini\antigravity-ide\brain\e78f6976-4cb8-472a-81d0-681db284770d\short_links_filtered_catalog.csv'
with open(catalog_path, encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

print(f"Total rows: {len(rows)}")
for idx, r in enumerate(rows):
    print(f"{idx+1}. [{r['Category']}] {r['Name'][:50]} | {r['Original Link'][:60]} | {r['Short Link']}")

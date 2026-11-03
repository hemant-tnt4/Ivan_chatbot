import csv

with open(r'c:\Users\Anish\Desktop\knowledge base\yo_url.csv', encoding='utf-8', errors='replace') as f:
    for idx, r in enumerate(csv.DictReader(f), 1):
        if 'blog' in r['url'] and ('2026' in r['url'] or '2025' in r['url'] or '2024' in r['url']):
            print(f"{idx}: {r['keyword']} | {r['title']} | {r['url']}")

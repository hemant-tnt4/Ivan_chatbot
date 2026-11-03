import csv

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

webinars = []
for r in rows:
    text = (r['title'] + ' ' + r['url'] + ' ' + r['keyword']).lower()
    if 'webinar' in text:
        webinars.append(r)

print(f"Total entries with 'webinar': {len(webinars)}")
for r in webinars:
    print(r['keyword'], "|", r['title'], "|", r['url'])

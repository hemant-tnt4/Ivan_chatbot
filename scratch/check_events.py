import csv

with open('scratch/yo_url.csv', encoding='utf-8', errors='replace') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

events = []
for r in rows:
    text = (r['title'] + ' ' + r['url'] + ' ' + r['keyword']).lower()
    if any(k in text for k in ['webinar', 'zoom', 'eventbrite', 'session', 'livestorm', 'workshop', 'masterclass']):
        events.append(r)

print(f"Total matching event/webinar keywords: {len(events)}")
for r in events:
    print(r['keyword'], "|", r['title'], "|", r['url'])

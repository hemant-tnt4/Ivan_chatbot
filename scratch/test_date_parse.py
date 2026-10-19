from email.utils import parsedate_to_datetime
from datetime import datetime
import re

def parse_any_date(d: str):
    if not d:
        return None
    d = d.strip()
    try:
        return parsedate_to_datetime(d).strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        return datetime.fromisoformat(d).strftime("%Y-%m-%d")
    except Exception:
        pass
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d %B %Y", "%B %d %Y"):
        try:
            return datetime.strptime(d, fmt).strftime("%Y-%m-%d")
        except Exception:
            pass
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", d)
    if m:
        return m.group(0)
    return None

test_dates = [
    'July 15, 2026',
    '2026-07-15T06:44:46-08:00',
    'Mon, 08 Jun 2026 13:26:18 +0000',
    'Sun, 01 Mar 2026 00:41:11 +0000'
]
for td in test_dates:
    print(td, "=>", parse_any_date(td))

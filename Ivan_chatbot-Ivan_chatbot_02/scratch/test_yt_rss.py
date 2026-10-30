import httpx
import re

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'}
r = httpx.get("https://www.youtube.com/watch?v=kGb3LBlXa04", headers=headers, follow_redirects=True, timeout=15.0)

m_desc = re.findall(r'"shortDescription":"(.*?)"', r.text)
if m_desc:
    print("Full description of kGb3LBlXa04:\n", m_desc[0].replace('\\n', '\n'))

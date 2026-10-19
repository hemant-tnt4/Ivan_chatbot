import httpx
import re
import xml.etree.ElementTree as ET

video_id = "FrhkVtVsGK0"
url = f"https://www.youtube.com/watch?v={video_id}"
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'}

r = httpx.get(url, headers=headers, follow_redirects=True, timeout=15.0)

m_caption = re.findall(r'\"captionTracks\":\[(.*?)\]', r.text)
if m_caption:
    urls = re.findall(r'\"baseUrl\":\"(https:[^\"]+)\"', m_caption[0])
    if urls:
        caption_url = urls[0].replace('\\u0026', '&')
        rc = httpx.get(caption_url, headers=headers, timeout=10.0)
        print("Caption length:", len(rc.text))
        root = ET.fromstring(rc.content)
        lines = [elem.text for elem in root.findall('text') if elem.text]
        full_text = " ".join(lines[:20])
        print("Transcript snippet:", full_text)

import os
import re

content_file = r"C:\Users\admin\.gemini\antigravity-ide\brain\f0e3eead-4119-449f-83ef-bd85ab43b18e\.system_generated\steps\2632\content.md"
with open(content_file, "r", encoding="utf-8") as f:
    text = f.read()

print("File size:", len(text))
urls = set(re.findall(r'https?://[^\s"\'<>]+', text))
print("Found URLs:", len(urls))
blog_urls = sorted([u for u in urls if "/blog/" in u or "/columns/" in u])
for u in blog_urls:
    print(u)

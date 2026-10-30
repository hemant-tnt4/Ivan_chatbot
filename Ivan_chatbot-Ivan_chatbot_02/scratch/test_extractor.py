import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ingestion.crawler import HTMLContentExtractor
from bs4 import BeautifulSoup

html = '''
<div>
  <h2>Episode 27</h2>
  <p>Guest: Gary Lyng</p>
  <div class="wp-block-button">
    <a class="wp-block-button__link" href="https://www.youtube.com/watch?v=123">WATCH ON YOUTUBE NOW</a>
  </div>
</div>
'''

soup = BeautifulSoup(html, 'html.parser')
md = HTMLContentExtractor._dom_to_markdown(soup, 'https://example.com')
print('Rendered markdown:\n' + repr(md))

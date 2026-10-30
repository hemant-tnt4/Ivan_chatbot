import sys, os
sys.path.insert(0, os.path.abspath("."))
import re

q = "What is Nav's most recent column?"
pat_ep = r'\b(?:latest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:episode|episodes|podcast|podcasts|show|interview)\b|\b(?:who\s+(?:is|was)\s+(?:the\s+)?(?:latest|last|most\s+recent|recent)\s+guest)\b|\b(?:last\s+guest|recent\s+guest)\b|\b(?:and\s+the\s+recent\s+one\??)\b'
pat_col = r'\b(?:latest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:column|columns)\b|\b(?:give\s+me\s+the\s+(?:direct\s+)?link\s+to\s+the\s+latest\s+column)\b|\b(?:summarize\s+that\s+column|summarize\s+the\s+latest\s+column)\b'
pat_blog = r'\b(?:latest|most\s+recent|newest|recent|last)\b[^\.\?\!]*\b(?:blog|blogs|blog\s+posts?|articles?|posts?)\b|\b(?:give\s+me\s+the\s+(?:direct\s+)?link\s+to\s+the\s+latest\s+(?:blog|article|post))\b|\b(?:summarize\s+that\s+blog|summarize\s+the\s+latest\s+blog)\b'

print("Match ep:", bool(re.search(pat_ep, q, re.IGNORECASE)))
print("Match col:", bool(re.search(pat_col, q, re.IGNORECASE)))
print("Match blog:", bool(re.search(pat_blog, q, re.IGNORECASE)))

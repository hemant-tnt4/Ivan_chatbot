import sys
sys.path.insert(0, ".")
import re
from typing import Dict, Optional, List, Any
from app.orchestration.shortlinks_catalog import (
    CANONICAL_TO_SHORTLINK,
    SHORTLINK_TO_CANONICAL,
    get_canonical_for_shortlink,
    get_shortlink_for_url,
)

class MockEvidence:
    def __init__(self, canonical_url=None, topic_link=None, content=""):
        self.metadata = {"canonical_url": canonical_url, "topic_link": topic_link}
        self.content = content

def _enrich_shortlinks(
    text: str,
    question: Optional[str] = None,
    evidence: Optional[List[Any]] = None
) -> str:
    if not text:
        return text

    # Start with static mapping from shortlinks catalog
    url_map: Dict[str, str] = dict(CANONICAL_TO_SHORTLINK)
    rev_map: Dict[str, str] = dict(SHORTLINK_TO_CANONICAL)

    # Dynamically extract canonical -> topic_link from retrieved evidence
    evidence_long_to_short: Dict[str, str] = {}
    evidence_short_to_long: Dict[str, str] = {}
    if evidence:
        for ev in evidence:
            meta = getattr(ev, "metadata", {}) or {}
            canonical = meta.get("canonical_url") or meta.get("source_url")
            content = getattr(ev, "content", "") or ""
            if not canonical:
                m_src = re.search(r"Source URL:\s*([^\s\n]+)", content)
                if m_src:
                    canonical = m_src.group(1).strip()
            t_link = meta.get("topic_link")
            if not t_link:
                m_top = re.search(r"Topic Link:\s*\[?(https?://nav\.ac/[^\s\]\)]+)", content)
                if m_top:
                    t_link = m_top.group(1).rstrip(")")
            if canonical and t_link and "youtube.com" not in canonical.lower() and "youtu.be" not in canonical.lower():
                url_map[canonical] = t_link
                url_map[canonical.rstrip("/")] = t_link
                rev_map[t_link] = canonical
                rev_map[t_link.rstrip("/")] = canonical
                evidence_long_to_short[canonical] = t_link
                evidence_long_to_short[canonical.rstrip("/")] = t_link
                evidence_short_to_long[t_link] = canonical
                evidence_short_to_long[t_link.rstrip("/")] = canonical

    # Clean up any redundant (https://nav.ac/...) right after markdown links
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)\s*\(\s*https://nav\.ac/[^\s)]+\s*\)', r'[\1](\2)', text)

    # 1. Transform existing Markdown links: [Anchor](URL)
    def _replace_markdown_hyperlink(match: re.Match) -> str:
        anchor = match.group(1).strip()
        url = match.group(2).strip()

        # YouTube links must not be converted to short links
        if "youtube.com" in url.lower() or "youtu.be" in url.lower():
            return match.group(0)

        norm_url = url.rstrip("/")

        # If target URL is already a nav.ac short link
        if "nav.ac" in url:
            long_url = rev_map.get(url) or rev_map.get(norm_url)
            if not long_url:
                long_url = get_canonical_for_shortlink(url, dynamic_rev=evidence_short_to_long)
            if long_url:
                return f"[{url}]({long_url})"
            return f"[{url}]({url})"

        # If target URL is a canonical long URL
        short_url = url_map.get(url) or url_map.get(norm_url)
        if not short_url:
            short_url = get_shortlink_for_url(url, dynamic_map=evidence_long_to_short)

        if short_url:
            return f"[{short_url}]({url})"

        return match.group(0)

    text = re.sub(r'\[([^\]]+)\]\((https?://[^)\s]+)\)', _replace_markdown_hyperlink, text)

    # 2. Transform raw URLs (not inside markdown links or angle brackets)
    sorted_long_urls = sorted(url_map.keys(), key=len, reverse=True)
    for long_u in sorted_long_urls:
        if "youtube.com" in long_u.lower() or "youtu.be" in long_u.lower():
            continue
        short_u = url_map[long_u]
        pattern = r'(?<![\(\[<])' + re.escape(long_u) + r'/?(?![\]\)>])'
        text = re.sub(pattern, f'[{short_u}]({long_u})', text)

    sorted_short_urls = sorted(rev_map.keys(), key=len, reverse=True)
    for short_u in sorted_short_urls:
        long_u = rev_map[short_u]
        pattern = r'(?<![\(\[<])' + re.escape(short_u) + r'/?(?![\]\)>])'
        text = re.sub(pattern, f'[{short_u}]({long_u})', text)

    return text

# Test cases
test_cases = [
    (
        "Take the [Strategic Maturity Assessment](https://go.navthethi.com/digital-maturity-assessment).",
        "Take the [https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)."
    ),
    (
        "Take the [Strategic Maturity Assessment](https://nav.ac/dma7t).",
        "Take the [https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)."
    ),
    (
        "Take the assessment at https://go.navthethi.com/digital-maturity-assessment.",
        "Take the assessment at [https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)."
    ),
    (
        "Take the assessment at https://nav.ac/dma7t.",
        "Take the assessment at [https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment)."
    ),
    (
        "Read [Beyond Transformation Theater](https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html).",
        "Read [https://nav.ac/zkqht](https://www.navthethi.com/blog/2026/06/beyond-transformation-theater-exposing-the-silent-profit-and-loss-value-leaks-in-the-post-ai-enterprise.html)."
    ),
    (
        "Here is the video: [The Hard Cuts Needed for Real Bottom Line Impact](https://www.youtube.com/watch?v=oTXYsN1w9Oc).",
        "Here is the video: [The Hard Cuts Needed for Real Bottom Line Impact](https://www.youtube.com/watch?v=oTXYsN1w9Oc)."
    ),
]

for inp, expected in test_cases:
    out = _enrich_shortlinks(inp)
    assert out == expected, f"Failed!\nIn: {inp}\nExpected: {expected}\nGot: {out}"

# Test with dynamic evidence
dyn_ev = [
    MockEvidence(
        canonical_url="https://custom-site.com/special-article",
        topic_link="https://nav.ac/custom123"
    )
]
out_dyn = _enrich_shortlinks("Read [Special Article](https://custom-site.com/special-article).", evidence=dyn_ev)
assert out_dyn == "Read [https://nav.ac/custom123](https://custom-site.com/special-article)."

out_dyn2 = _enrich_shortlinks("Read [Special Article](https://nav.ac/custom123).", evidence=dyn_ev)
assert out_dyn2 == "Read [https://nav.ac/custom123](https://custom-site.com/special-article)."

print("ALL 8 VERIFICATION TESTS PASSED SUCCESSFULLY!")

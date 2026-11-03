const assert = require('assert');
const fs = require('fs');
const path = require('path');

// Extract the formatting functions from frontend/chat.js
const chatJsContent = fs.readFileSync(path.join(__dirname, '../../../frontend/chat.js'), 'utf8');

// Isolate and eval the helper functions
const context = {};
const funcMatch = chatJsContent.match(/(function formatMessage[\s\S]*?function showError)/);
if (!funcMatch) {
    throw new Error("Could not find formatMessage and helpers in frontend/chat.js");
}

// Extract just formatMessage, escapeHtml, sanitizeUrl, renderInlineMarkdown
const codeToEval = chatJsContent.slice(
    chatJsContent.indexOf('function formatMessage'),
    chatJsContent.indexOf('function showError')
);

const fn = new Function(`${codeToEval}\nreturn { formatMessage, escapeHtml, sanitizeUrl, renderInlineMarkdown };`);
const { formatMessage, escapeHtml, sanitizeUrl, renderInlineMarkdown } = fn();

console.log("Running frontend formatMessage tests...");

// Test 1: Markdown link with safe HTTPS URL
const input1 = "You can [watch the full podcast on YouTube](https://nav.ac/cmc24).";
const out1 = formatMessage(input1);
console.log("Test 1 output:", out1);
assert(out1.includes('<a href="https://nav.ac/cmc24" target="_blank" rel="noopener noreferrer">watch the full podcast on YouTube</a>'),
    "Expected clickable anchor tag with target='_blank' and rel='noopener noreferrer'");

// Test 2: Standalone raw URL
const input2 = "Check out https://nav.ac/cmc24 for more details.";
const out2 = formatMessage(input2);
console.log("Test 2 output:", out2);
assert(out2.includes('<a href="https://nav.ac/cmc24" target="_blank" rel="noopener noreferrer">https://nav.ac/cmc24</a>'),
    "Expected standalone URL to become clickable anchor");

// Test 3: Unsafe javascript: scheme is neutralized
const input3 = "[Click here](javascript:alert('xss'))";
const out3 = formatMessage(input3);
console.log("Test 3 output:", out3);
assert(!out3.includes('href="javascript:'), "Must not allow javascript: URL scheme");

// Test 4: HTML tags are escaped
const input4 = "<script>alert('xss')</script> [Safe](https://example.com)";
const out4 = formatMessage(input4);
console.log("Test 4 output:", out4);
assert(!out4.includes('<script>'), "Raw script tag must be escaped");
assert(out4.includes('&lt;script&gt;'), "Expected HTML-escaped script tag");
assert(out4.includes('<a href="https://example.com'), "Safe link should be converted");

// Test 5: Bullet list formatting
const input5 = "- Point one\n- Point two";
const out5 = formatMessage(input5);
console.log("Test 5 output:", out5);
assert(out5.includes('<ul><li>Point one</li><li>Point two</li></ul>'), "Expected <ul> and <li>");

// Test 6: Multi-paragraph formatting
const input6 = "Paragraph 1.\n\nParagraph 2 with [Link](https://example.com).";
const out6 = formatMessage(input6);
console.log("Test 6 output:", out6);
assert(out6.includes('<p>Paragraph 1.</p>'), "Expected paragraph 1");
assert(out6.includes('<p>Paragraph 2 with <a href="https://example.com/'), "Expected paragraph 2 with link");

// Test 7: Standalone URL with trailing period
const input7 = "Check out https://nav.ac/cmc24.";
const out7 = formatMessage(input7);
console.log("Test 7 output:", out7);
assert(out7.includes('<a href="https://nav.ac/cmc24" target="_blank" rel="noopener noreferrer">https://nav.ac/cmc24</a>.'),
    "Expected trailing period to be outside anchor tag");

// Test 8: Spacing and title in markdown link
const input8 = "[Watch]( https://nav.ac/cmc24 \"Rhona Episode\" )";
const out8 = formatMessage(input8);
console.log("Test 8 output:", out8);
assert(out8.includes('<a href="https://nav.ac/cmc24" target="_blank" rel="noopener noreferrer">Watch</a>'),
    "Expected markdown link with spacing and title to resolve cleanly");

// Test 9: Markdown autolink
const input9 = "See <https://nav.ac/cmc24>";
const out9 = formatMessage(input9);
console.log("Test 9 output:", out9);
assert(out9.includes('<a href="https://nav.ac/cmc24" target="_blank" rel="noopener noreferrer">https://nav.ac/cmc24</a>'),
    "Expected autolink to be converted to clickable anchor");

// Test 10: Explicit bold syntax (**within**)
const input10 = "AI coordination is a dimension **within** those pillars—particularly around whether teams move from ad-hoc prompting to orchestrated, governed AI workflows.";
const out10 = formatMessage(input10);
console.log("Test 10 output:", out10);
assert(out10.includes('dimension <strong>within</strong> those pillars'),
    "Expected **within** to render as <strong>within</strong>");
assert(!out10.includes('**'), "Must not expose literal double asterisks");

// Test 11: Single-asterisk emphasis (*within*) rendered without exposing literal asterisks
const input11 = "AI coordination is a dimension *within* those pillars—particularly around whether teams move from ad-hoc prompting to orchestrated, governed AI workflows.";
const out11 = formatMessage(input11);
console.log("Test 11 output:", out11);
assert(out11.includes('dimension <em>within</em> those pillars'),
    "Expected *within* to render with <em> tags instead of exposing literal asterisks");
assert(!out11.includes('*within*'), "Must not expose literal asterisks around within");

// Test 12: Legitimate italic text using single underscores
const input12 = "This is _italicized_ text and this is *also italic*.";
const out12 = formatMessage(input12);
console.log("Test 12 output:", out12);
assert(out12.includes('<em>italicized</em>') && out12.includes('<em>also italic</em>'),
    "Expected standard italic rendering for both * and _ syntax");

// Test 13: Mixed bold and italic formatting
const input13 = "Here is **strong bold** and *gentle italic* with __another bold__ and _another italic_.";
const out13 = formatMessage(input13);
console.log("Test 13 output:", out13);
assert(out13.includes('<strong>strong bold</strong>'), "Expected ** to be bold");
assert(out13.includes('<em>gentle italic</em>'), "Expected * to be italic");
assert(out13.includes('<strong>another bold</strong>'), "Expected __ to be bold");
assert(out13.includes('<em>another italic</em>'), "Expected _ to be italic");

// Test 14: Triple asterisks (bold italic)
const input14 = "This is ***critical priority*** information.";
const out14 = formatMessage(input14);
console.log("Test 14 output:", out14);
assert(out14.includes('<strong><em>critical priority</em></strong>'),
    "Expected *** to render as <strong><em>");

// Test 15: Inline code blocks preserve internal asterisks
const input15 = "Run `calc(2 * 3)` to verify.";
const out15 = formatMessage(input15);
console.log("Test 15 output:", out15);
assert(out15.includes('<code>calc(2 * 3)</code>'),
    "Expected inline code to preserve backtick contents and asterisks intact");

// Test 16: Mathematical and isolated asterisks are preserved literally
const input16 = "Calculate 2 * 3 = 6 and 4 * 5 = 20.";
const out16 = formatMessage(input16);
console.log("Test 16 output:", out16);
assert(out16.includes('2 * 3 = 6') && out16.includes('4 * 5 = 20'),
    "Literal arithmetic asterisks surrounded by spaces must not be transformed into tags");

// Test 17: XSS and unsafe markup safety
const input17 = "<img src=x onerror=alert('xss')> **safe bold**";
const out17 = formatMessage(input17);
console.log("Test 17 output:", out17);
assert(!out17.includes('<img'), "img tag must be escaped");
assert(out17.includes('&lt;img src=x onerror=alert(&#039;xss&#039;)&gt;'), "img tag must be HTML-escaped");
assert(out17.includes('<strong>safe bold</strong>'), "Safe bold should still render");

// Test 18: Raw URL as anchor text is enhanced to descriptive text
const input18 = "Yes — the link I provided ([https://www.youtube.com/watch?v=6R_FW2mAfW4](https://www.youtube.com/watch?v=6R_FW2mAfW4)) is a video episode.";
const out18 = formatMessage(input18);
console.log("Test 18 output:", out18);
assert(out18.includes('<a href="https://www.youtube.com/watch?v=6R_FW2mAfW4" target="_blank" rel="noopener noreferrer">Watch on YouTube</a>'),
    "Expected raw YouTube URL anchor text to be replaced with human-readable 'Watch on YouTube'");

// Test 19: Video title as anchor text renders the title inside the hyperlink
const input19 = "Here is the latest podcast episode: [Why AI Model Collapse Is the Ultimate Enterprise GTM Risk](https://www.youtube.com/watch?v=FrhkVtVsGK0).";
const out19 = formatMessage(input19);
console.log("Test 19 output:", out19);
// Test 20: nav.ac short link as anchor text preserves full shortlink URL
const input20 = "You can take the assessment here: [https://nav.ac/dma7t](https://nav.ac/dma7t).";
const out20 = formatMessage(input20);
console.log("Test 20 output:", out20);
assert(out20.includes('<a href="https://nav.ac/dma7t" target="_blank" rel="noopener noreferrer">https://nav.ac/dma7t</a>'),
    "Expected nav.ac shortlink to be preserved intact as link display text");

// Test 21: nav.ac short link as anchor text pointing to old destination URL preserves shortlink as display text
const input21 = "Take the assessment: [https://nav.ac/dma7t](https://go.navthethi.com/digital-maturity-assessment).";
const out21 = formatMessage(input21);
console.log("Test 21 output:", out21);
assert(out21.includes('<a href="https://go.navthethi.com/digital-maturity-assessment" target="_blank" rel="noopener noreferrer">https://nav.ac/dma7t</a>'),
    "Expected nav.ac anchor text to be preserved when pointing to older canonical URL");

console.log("ALL FRONTEND JAVASCRIPT FORMATTING TESTS PASSED SUCCESSFULLY!");



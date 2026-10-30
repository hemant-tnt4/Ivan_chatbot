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

// Test 19: ATX headings render semantically at levels one through three
const headingInput = "# **Main heading**\n\n## Section heading\n### Subsection heading";
const headingOutput = formatMessage(headingInput);
assert(headingOutput.includes('<h1><strong>Main heading</strong></h1>'), "Expected level-one heading and inline bold");
assert(headingOutput.includes('<h2>Section heading</h2>'), "Expected level-two heading");
assert(headingOutput.includes('<h3>Subsection heading</h3>'), "Expected level-three heading");

// Test 20: Heading syntax is only recognized at the start of a valid line
const hashTextInput = "Contact #1 for details.\nhttps://example.com/#section\n#No space is not a heading\n#### Too many hashes";
const hashTextOutput = formatMessage(hashTextInput);
assert(!/<h[1-3]>/.test(hashTextOutput), "Inline hashes, URL fragments, invalid spacing, and four hashes must not become headings");
assert(hashTextOutput.includes("Contact #1 for details."), "Inline hash text must remain unchanged");
assert(hashTextOutput.includes("#No space is not a heading"), "Invalid heading syntax must remain text");
assert(hashTextOutput.includes("#### Too many hashes"), "Heading levels above three must remain text");

// Test 21: Paragraph line breaks remain readable without empty paragraphs
const lineBreakOutput = formatMessage("First line\ncontinues here.\n\nA separate paragraph.");
assert(lineBreakOutput.includes('<p>First line<br>continues here.</p>'), "Expected intentional single line break to be preserved");
assert(lineBreakOutput.includes('<p>A separate paragraph.</p>'), "Expected blank line to separate paragraphs");
assert(!lineBreakOutput.includes('<p></p>'), "Blank lines must not create empty paragraphs");

// Test 22: Both unordered list markers and ordered lists use semantic list markup
const listInput = "- Dash item\n* Asterisk item\n\n1. First step\n2. **Second step**";
const listOutput = formatMessage(listInput);
assert(listOutput.includes('<ul><li>Dash item</li><li>Asterisk item</li></ul>'), "Expected both unordered markers in one semantic list");
assert(listOutput.includes('<ol><li>First step</li><li><strong>Second step</strong></li></ol>'), "Expected numbered items in one semantic ordered list");

// Test 23: Mixed response content renders headings, paragraphs, both list types, emphasis, and links
const mixedInput = [
    "## Recommended approach",
    "Start with **one high-impact CX use case**.",
    "1. Identify repetitive customer queries.",
    "2. Estimate the potential cost savings.",
    "- Measure the current response time.",
    "- Define a success metric.",
    "[Strategic Maturity Assessment](https://nav.ac/dma7t)"
].join("\n\n");
const mixedOutput = formatMessage(mixedInput);
assert(mixedOutput.includes('<h2>Recommended approach</h2>'), "Expected mixed-content heading");
assert(mixedOutput.includes('<p>Start with <strong>one high-impact CX use case</strong>.</p>'), "Expected bold phrase in paragraph");
assert(mixedOutput.includes('<ol><li>Identify repetitive customer queries.</li><li>Estimate the potential cost savings.</li></ol>'), "Expected ordered list in mixed content");
assert(mixedOutput.includes('<ul><li>Measure the current response time.</li><li>Define a success metric.</li></ul>'), "Expected unordered list in mixed content");
assert(mixedOutput.includes('<a href="https://nav.ac/dma7t" target="_blank" rel="noopener noreferrer">Strategic Maturity Assessment</a>'), "Expected clickable assessment link with original URL");

// Test 24: Empty input and malformed Markdown remain safe and readable
assert.strictEqual(formatMessage(""), "", "Empty input should render as empty output");
assert.strictEqual(formatMessage(null), "", "Null input should render as empty output");
const malformedOutput = formatMessage("### **Unclosed heading\n- **Unclosed list item\n1. ");
assert(malformedOutput.includes('<h3>**Unclosed heading</h3>'), "Malformed emphasis should stay literal inside a valid heading");
assert(malformedOutput.includes('<ul><li>**Unclosed list item</li></ul>'), "Malformed emphasis should stay literal inside a list item");
assert(malformedOutput.includes('<p>1.</p>'), "An empty ordered-list item should remain readable text");

// Test 25: Headings and list items escape raw HTML, and unsafe schemes never become links
const unsafeMarkdownInput = "# <img src=x onerror=alert('xss')>\n- <script>alert('xss')</script>\n[Run](javascript:alert('xss'))";
const unsafeMarkdownOutput = formatMessage(unsafeMarkdownInput);
assert(!unsafeMarkdownOutput.includes('<img'), "Raw HTML in headings must not execute");
assert(!unsafeMarkdownOutput.includes('<script>'), "Raw HTML in list items must not execute");
assert(unsafeMarkdownOutput.includes('&lt;img src=x onerror=alert(&#039;xss&#039;)&gt;'), "Heading HTML must be escaped");
assert(unsafeMarkdownOutput.includes('&lt;script&gt;alert(&#039;xss&#039;)&lt;/script&gt;'), "List HTML must be escaped");
assert(!unsafeMarkdownOutput.includes('href="javascript:'), "Unsafe URL schemes must not become links");

// Test 26: Re-rendering partial stream chunks and then the complete answer is idempotent
const streamChunks = ["## Reco", "mmended approach\n\nStart with **one high-", "impact CX use case**.\n\n1. Identify", " repetitive customer queries.\n- Measure the current response time.\n[Guide](https://example.com/guide)"];
let streamedAnswer = "";
let lastPartialRender = "";
for (const chunk of streamChunks) {
    streamedAnswer += chunk;
    lastPartialRender = formatMessage(streamedAnswer);
}
const completedRender = formatMessage(streamedAnswer);
assert.strictEqual(lastPartialRender, completedRender, "Final render must match the last partial render without duplication");
assert(completedRender.includes('<h2>Recommended approach</h2>'), "Completed stream should contain the rendered heading");
assert(completedRender.includes('<strong>one high-impact CX use case</strong>'), "Completed stream should contain the rendered emphasis");
assert.strictEqual((completedRender.match(/<h2>/g) || []).length, 1, "Completed stream should not duplicate rendered elements");

console.log("ALL FRONTEND JAVASCRIPT FORMATTING TESTS PASSED SUCCESSFULLY!");


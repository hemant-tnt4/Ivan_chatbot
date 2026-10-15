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

console.log("ALL FRONTEND JAVASCRIPT FORMATTING TESTS PASSED SUCCESSFULLY!");

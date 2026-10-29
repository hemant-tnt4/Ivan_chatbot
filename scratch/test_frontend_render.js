const fs = require('fs');
const chatJs = fs.readFileSync('frontend/chat.js', 'utf8');

// Extract the formatting functions from chat.js
const startIdx = chatJs.indexOf('function formatMessage');
const endIdx = chatJs.indexOf('// Theme toggling') !== -1 ? chatJs.indexOf('// Theme toggling') : chatJs.length;
const funcs = chatJs.substring(startIdx, endIdx);

eval(funcs);

const sampleText = `Nav Thethi is a Digital Economist, Chief Maturity Architect, and Strategic Architect. He is the founder of TNT4 Inc. and the creator of The MATURITY Code™ and SMAF 5×5 (Strategic Maturity Assessment Framework).

His distinctive focus is on diagnosing why enterprise AI and digital spend often fail to convert into measurable P&L yield.

You can explore his work and official online presence through the following verified platforms:

* **Website:** [navthethi.com](https://www.navthethi.com/)
* **YouTube:** [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow)
* **Executive Link Hub:** [go.navthethi.com](https://go.navthethi.com/)
* **Personal LinkedIn:** [Nav Thethi on LinkedIn](https://www.linkedin.com/in/navthethi/)
* **Company LinkedIn:** [Nav Thethi company page on LinkedIn](https://www.linkedin.com/company/TheNavThethi)`;

console.log("=== RENDERED HTML ===");
console.log(formatMessage(sampleText));

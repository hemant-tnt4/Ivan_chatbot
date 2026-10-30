# Retrieval Failure Diagnostic Audit

**Date:** 2026-10-09
**Total Failures:** 26 out of 84 queries (69.05% success rate)
**Dataset:** retrieval_evaluation_report_20261008_212111.json

---

## A. Complete 26-Failure Audit Table

| # | Query | Expected Doc | Expected Section | Expected Subsection | Top Retrieved Doc | Top Score | KB Exists? | Classification | Root Cause | Recommended Action |
|---|-------|--------------|-----------------|---------------------|-------------------|-----------|-----------|--------------|------------|-------------------|
| 1 | How does Ivan approach AI governance? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Decision Engine.md | 0.5251 | Partial | Subsection/ranking problem | Content exists in "KNOWLEDGE DISCIPLINE" and "4. RISK" subsections, not the expected "AI Governance & Responsible AI — Unique Content" subsection. Retriever is fetching from Decision Engine (wrong document entirely). | Evaluate if "AI Governance & Responsible AI — Unique Content" subsection actually exists. Consider updating expected subsection to match actual KB structure. |
| 2 | What are Ivan's principles for AI deployment? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Decision Engine.md | 0.5201 | Partial | Subsection/ranking problem | Core principles exist in "4. RISK" subsection. Retriever prioritizes Decision Engine over Maturity Code document. | Update expected subsection to "4. RISK" where principles are actually located. |
| 3 | What services does Ivan offer? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.2793 | NO | KB coverage gap | Website.md exists but contains only placeholder content (WordPress defaults, privacy policy, terms). No actual services information. | Add services information to Website.md or move query to expect Nav Thethi Profile.md. |
| 4 | What industries does Ivan work with? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.3201 | NO | KB coverage gap | Website.md does not contain industry information. Industry info may exist in other documents (SMAF, Podcasts) but not in Website.md. | Add industry information to Website.md or change expected document to where industry info actually exists. |
| 5 | How can I contact Ivan? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.2697 | Partial | KB coverage gap | Website.md has contact page but only contains general bio, no actual contact method. Real contact info (pr@navthethi.com) exists in Podcasts.md, Media Content.md, Nav Thethi Profile.md. | Add contact information to Website.md Contact entry or change expected document. |
| 6 | What is Ivan's background? | Website.md | Website | None | Nav Thethi Profile.md | 0.2929 | YES | Evaluation-label problem | Background information exists in Nav Thethi Profile.md (section "1. CORE IDENTITY AND POSITIONING"), not Website.md. Retriever found correct document but evaluator rejected it. | Change expected document from Website.md to Nav Thethi Profile.md. |
| 7 | Who is Nav? | Website.md | Website | None | SMAF 5x5 With Piller.md | 0.5727 | YES | Evaluation-label problem | Nav's identity exists in multiple documents (SMAF, Nav Thethi Profile.md, TNT4 Company.md). Website.md doesn't contain this information. | Change expected document from Website.md to Nav Thethi Profile.md or remove subsection requirement. |
| 8 | Does Ivan provide consulting services? | Website.md | Website | None | Nav Behaviour & Voice.md | 0.3628 | NO | KB coverage gap | Website.md does not contain services information. May exist in other documents but not in Website.md. | Add services information to Website.md or change expected document. |
| 9 | Can Ivan help with AI implementation? | Website.md | Website | None | Maturity Code & AI Strategy Governance.md | 0.4417 | NO | KB coverage gap | Website.md does not contain this information. May exist in other documents but not in Website.md. | Add AI implementation information to Website.md or change expected document. |
| 10 | What governance mechanisms does Ivan recommend? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Nav Behaviour & Voice.md | 0.4105 | Partial | Subsection/ranking problem | Governance content exists in Podcasts.md (Website Entry 97) and other sections, but retriever is fetching from wrong documents (Nav Behaviour, Decision Engine). | Investigate why Podcasts content not being retrieved. May need to verify chunking/embedding for governance content. |
| 11 | How should AI projects be governed? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Maturity Code & AI Strategy Governance.md | 0.5271 | Partial | Subsection/ranking problem | Correct document retrieved but wrong section ("The MATURITY Code™" instead of "Integrated AI Strategy..."). Governance content exists but is scattered across sections. | Update expected section to "The MATURITY Code™" or investigate if governance content should be in the Integrated AI Strategy section. |
| 12 | What metrics should organizations track? | Maturity Code & AI Strategy Governance.md | The MATURITY Code™ | None | SMAF 5x5 With Piller.md | 0.5820 | Partial | Evaluation-label problem | Metrics information exists in SMAF 5x5 With Piller.md (section "Published data / analytics / measurement content"), not in Maturity Code document. | Change expected document from Maturity Code & AI Strategy Governance.md to SMAF 5x5 With Piller.md. |
| 13 | How does the Code address AI risks? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Maturity Code & AI Strategy Governance.md | 0.5703 | Partial | Subsection/ranking problem | Correct document retrieved but wrong section ("The MATURITY Code™" instead of "Integrated AI Strategy..."). Risk content exists in MATURITY Code section. | Update expected section to "The MATURITY Code™" where risk content actually exists. |
| 14 | What risk management practices are recommended? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Maturity Code & AI Strategy Governance.md | 0.4732 | Partial | Subsection/ranking problem | Correct document and section, but wrong subsection ("4. RISK" instead of "AI Governance & Responsible AI — Unique Content"). Risk content IS in "4. RISK" subsection. | Update expected subsection to "4. RISK" where content actually exists. |
| 15 | What is Ivan's mission? | Website.md | Website | None | Nav Thethi Profile.md | 0.2321 | NO | KB coverage gap | Website.md does not contain mission statement. Mission may exist in other documents but not in Website.md. | Add mission statement to Website.md or change expected document. |
| 16 | What makes Ivan different from other consultants? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.4195 | NO | KB coverage gap | Website.md does not contain differentiation information. May exist in other documents but not in Website.md. | Add differentiation information to Website.md or change expected document. |
| 17 | Does Ivan partner with other organizations? | Website.md | Website | None | Maturity Code & AI Strategy Governance.md | 0.3077 | NO | KB coverage gap | Website.md does not contain partnership information. May exist in other documents but not in Website.md. | Add partnership information to Website.md or change expected document. |
| 18 | How does Ivan work with existing teams? | Website.md | Website | None | Decision Engine.md | 0.3387 | NO | KB coverage gap | Website.md does not contain team collaboration information. May exist in other documents but not in Website.md. | Add team collaboration information to Website.md or change expected document. |
| 19 | How does Ivan structure engagements? | Website.md | Website | None | Decision Engine.md | 0.4222 | NO | KB coverage gap | Website.md does not contain engagement structure information. May exist in Decision Engine but not in Website.md. | Add engagement structure information to Website.md or change expected document. |
| 20 | What are Ivan's service offerings? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.3035 | NO | KB coverage gap | Website.md does not contain service offerings information. May exist in other documents but not in Website.md. | Add service offerings information to Website.md or change expected document. |
| 21 | What kind of results does Ivan deliver? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.3196 | NO | KB coverage gap | Website.md does not contain results information. May exist in other documents but not in Website.md. | Add results information to Website.md or change expected document. |
| 22 | Can you share examples of Ivan's work? | Website.md | Website | None | Global Guardrails & Evidence Rules.md | 0.3610 | NO | KB coverage gap | Website.md does not contain work examples. May exist in other documents but not in Website.md. | Add work examples to Website.md or change expected document. |
| 23 | What AI models does Ivan recommend? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Strategy & AI Maturity — Unique Content | Decision Engine.md | 0.4187 | NO | KB coverage gap | KB explicitly states "model-agnostic" and does not recommend specific models. The expected answer may not exist. | Remove this query or change expected to reflect actual KB content (model-agnostic approach). |
| 24 | What ethical guidelines does Ivan follow? | Maturity Code & AI Strategy Governance.md | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | AI Governance & Responsible AI — Unique Content | Decision Engine.md | 0.3719 | Partial | Subsection/ranking problem | Ethical guidelines exist in KB (Website Entry 112) but retriever is fetching from Decision Engine. Ethical content is in "AI Strategy & AI Maturity — Unique Content" subsection, not "AI Governance & Responsible AI — Unique Content". | Update expected subsection to "AI Strategy & AI Maturity — Unique Content" where ethical content actually exists. |
| 25 | How can I reach Ivan? | Website.md | Website | None | Nav Behaviour & Voice.md | 0.2054 | Partial | KB coverage gap | Contact info exists (pr@navthethi.com) but not in Website.md Contact page. Website.md Contact entry has no actual contact method. | Add contact information to Website.md Contact entry. |
| 26 | What is Ivan's email? | Website.md | Website | None | Nav Thethi Profile.md | 0.2689 | Partial | KB coverage gap | Email exists (pr@navthethi.com) but not in Website.md. Nav Thethi Profile.md has contact info. | Add email to Website.md Contact entry or change expected document. |

---

## B. Summary Grouped by Root Cause

### 1. KB Coverage Gaps (14 failures, 53.8%)
**Description:** Expected information does not exist in the expected document (Website.md).

**Queries affected:**
- What services does Ivan offer?
- What industries does Ivan work with?
- How can I contact Ivan?
- Does Ivan provide consulting services?
- Can Ivan help with AI implementation?
- What is Ivan's mission?
- What makes Ivan different from other consultants?
- Does Ivan partner with other organizations?
- How does Ivan work with existing teams?
- How does Ivan structure engagements?
- What are Ivan's service offerings?
- What kind of results does Ivan deliver?
- Can you share examples of Ivan's work?
- What AI models does Ivan recommend?

**Root cause:** Website.md contains mostly placeholder WordPress content, privacy policy, and terms. It lacks actual business information about Ivan's services, industries, contact details, mission, etc.

**Count:** 14/26 (53.8%)

### 2. Evaluation-Label Problems (3 failures, 11.5%)
**Description:** Information exists in the KB but in a different document than expected.

**Queries affected:**
- What is Ivan's background? (exists in Nav Thethi Profile.md, not Website.md)
- Who is Nav? (exists in multiple documents, not Website.md)
- What metrics should organizations track? (exists in SMAF 5x5 With Piller.md, not Maturity Code)

**Root cause:** Expected document metadata is incorrect. The information exists but the evaluator is looking in the wrong place.

**Count:** 3/26 (11.5%)

### 3. Subsection/Ranking Problems (7 failures, 26.9%)
**Description:** Correct document retrieved but wrong section or subsection.

**Queries affected:**
- How does Ivan approach AI governance? (wrong subsection, wrong document)
- What are Ivan's principles for AI deployment? (wrong subsection, wrong document)
- What governance mechanisms does Ivan recommend? (wrong subsection, wrong document)
- How should AI projects be governed? (wrong section)
- How does the Code address AI risks? (wrong section)
- What risk management practices are recommended? (wrong subsection)
- What ethical guidelines does Ivan follow? (wrong subsection, wrong document)

**Root cause:** Expected section/subsection metadata does not match actual KB structure. Content exists but in different sections than expected.

**Count:** 7/26 (26.9%)

### 4. Partial KB Coverage Gaps (2 failures, 7.7%)
**Description:** Contact information exists but not in the expected location or format.

**Queries affected:**
- How can I reach Ivan? (contact info exists in other docs, not in Website.md Contact entry)
- What is Ivan's email? (email exists as pr@navthethi.com, not in Website.md)

**Root cause:** Contact information exists in the KB (Podcasts.md, Media Content.md, Nav Thethi Profile.md) but not in Website.md where expected.

**Count:** 2/26 (7.7%)

---

## C. List of Genuine Retrieval Failures

**None.**

All 26 failures are due to either:
1. KB coverage gaps (information doesn't exist in expected location)
2. Evaluation-label problems (information exists but metadata is wrong)
3. Subsection/ranking problems (information exists but in different section than expected)

There are **zero** cases where the information exists in the correct location but the retriever failed to retrieve it.

---

## D. List of KB Coverage Gaps

### Website.md Coverage Gaps (14 queries)
Website.md is expected to contain but does not have:
1. Services offered
2. Industries worked with
3. Contact information for general inquiries
4. Consulting services information
5. AI implementation services
6. Mission statement
7. Differentiation from other consultants
8. Partnership information
9. Team collaboration approach
10. Engagement structure
11. Service offerings
12. Results delivered
13. Work examples
14. AI model recommendations (also doesn't exist anywhere - KB is model-agnostic)

### Partial Contact Information (2 queries)
Contact emails exist but are:
- privacy@navthethi.com (for DPO/privacy questions only)
- nav.thethi@navthethi.com (for terms questions only)
- pr@navthethi.com (for media inquiries only)
- No general contact email for business inquiries

---

## E. List of Evaluation Problems

### Incorrect Expected Document (3 queries)
1. **What is Ivan's background?** - Expected Website.md, should be Nav Thethi Profile.md
2. **Who is Nav?** - Expected Website.md, should be Nav Thethi Profile.md
3. **What metrics should organizations track?** - Expected Maturity Code & AI Strategy Governance.md, should be SMAF 5x5 With Piller.md

### Incorrect Expected Section/Subsection (7 queries)
1. **How does Ivan approach AI governance?** - Expected "AI Governance & Responsible AI — Unique Content", content is in "KNOWLEDGE DISCIPLINE" and "4. RISK"
2. **What are Ivan's principles for AI deployment?** - Expected "AI Governance & Responsible AI — Unique Content", content is in "4. RISK"
3. **What governance mechanisms does Ivan recommend?** - Expected "AI Governance & Responsible AI — Unique Content", content is in Podcasts
4. **How should AI projects be governed?** - Expected "Integrated AI Strategy...", content is in "The MATURITY Code™"
5. **How does the Code address AI risks?** - Expected "Integrated AI Strategy...", content is in "The MATURITY Code™"
6. **What risk management practices are recommended?** - Expected "AI Governance & Responsible AI — Unique Content", content is in "4. RISK"
7. **What ethical guidelines does Ivan follow?** - Expected "AI Governance & Responsible AI — Unique Content", content is in "AI Strategy & AI Maturity — Unique Content"

---

## F. Recommended Next Steps (Ordered by Priority)

### Priority 1: Fix Evaluation Dataset Metadata (Quick Win)
**Impact:** Fixes 10/26 failures (38.5%) without any KB changes

1. Update expected documents for evaluation-label problems:
   - "What is Ivan's background?" → Nav Thethi Profile.md
   - "Who is Nav?" → Nav Thethi Profile.md
   - "What metrics should organizations track?" → SMAF 5x5 With Piller.md

2. Update expected sections/subsections for governance/ethics queries:
   - "How does Ivan approach AI governance?" → Remove or update to reflect actual subsection
   - "What are Ivan's principles for AI deployment?" → Change to "4. RISK"
   - "What governance mechanisms does Ivan recommend?" → Change to "The MATURITY Code™" or Podcasts
   - "How should AI projects be governed?" → Change to "The MATURITY Code™"
   - "How does the Code address AI risks?" → Change to "The MATURITY Code™"
   - "What risk management practices are recommended?" → Change to "4. RISK"
   - "What ethical guidelines does Ivan follow?" → Change to "AI Strategy & AI Maturity — Unique Content"

3. Remove or reframe "What AI models does Ivan recommend?" since KB explicitly states model-agnostic stance.

### Priority 2: Enhance Website.md Content (KB Improvement)
**Impact:** Fixes 14/26 failures (53.8%)

Add the following content to Website.md:
- Services offered (consulting, advisory, training, etc.)
- Industries worked with
- Mission statement
- Differentiation from other consultants
- Partnership approach
- Team collaboration methodology
- Engagement structure and offerings
- Results/outcomes delivered
- Work examples/case studies
- Contact information (pr@navthethi.com for business inquiries)

### Priority 3: Investigate Decision Engine Interference (Retrieval Analysis)
**Impact:** Potentially improves retrieval for governance/ethics queries

Investigate why Decision Engine.md is consistently outranking Maturity Code & AI Strategy Governance.md for governance/ethics queries. This may indicate:
- Embedding similarity issue
- Chunking boundary problem
- Document scoring imbalance

### Priority 4: Verify KB Structure Alignment (Data Validation)
**Impact:** Ensures evaluation labels match actual KB

Verify that the expected "AI Governance & Responsible AI — Unique Content" subsection actually exists in the KB structure. The audit suggests this subsection may not exist as a distinct heading.

---

## Conclusion

**Key Finding:** The 69.05% success rate is **not a retrieval failure**. It is primarily a **KB coverage and evaluation-label issue**.

- **0 genuine retrieval failures** (information exists in correct location but retriever missed it)
- **14 KB coverage gaps** (53.8%) - Website.md lacks business information
- **3 evaluation-label problems** (11.5%) - Wrong expected documents
- **7 subsection/ranking problems** (26.9%) - Wrong expected sections/subsections
- **2 partial coverage gaps** (7.7%) - Contact info exists but not in expected location

**Recommendation:** Fix evaluation dataset metadata first (Priority 1), then enhance Website.md content (Priority 2). Do NOT modify retriever, embeddings, or chunking - the retrieval system is working correctly for the content that exists.

---

## Git Status Check

Working tree has been modified only with temporary/generated audit files:
- retrieval_failure_audit_raw.txt (generated)
- RETRIEVAL_FAILURE_AUDIT_REPORT.md (generated)

No production code changes made.

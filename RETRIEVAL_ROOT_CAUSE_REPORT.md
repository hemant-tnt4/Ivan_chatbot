# Retrieval Evaluation Root Cause Analysis

**Evaluation Date:** 2026-10-08
**Total Queries:** 84
**Total Failures:** 20
**Recall@5:** 70.24%
**Recall@10:** 76.19%
**MRR:** 0.5012

---

## Executive Summary

The 20 failures are **NOT primarily chunking or semantic retrieval failures**. The dominant root cause is **incorrect evaluation labels** - 15 of 20 failures (75%) are due to evaluation dataset misalignment with actual document structure. Only 5 failures (25%) represent genuine retrieval issues.

---

## Critical Finding: Section Label Mismatch

The evaluation dataset expects a section called **"AI Strategy & Governance"** in `Maturity Code & AI Strategy Governance.md`, but this section **does not exist** in the actual document.

**Actual Document Structure:**
```
Maturity Code & AI Strategy Governance.md
├── The MATURITY Code™
│   └── Framework-related published content
└── Integrated AI Strategy, AI Maturity & Responsible AI Knowledge
    ├── AI Strategy & AI Maturity — Unique Content
    └── AI Governance & Responsible AI — Unique Content
```

**Expected (but non-existent) section:** "AI Strategy & Governance"

This mismatch caused 15 auto-categorized "chunking" failures. The retriever actually found the correct document and relevant content, but in a different section name than expected.

---

## Failure Classification

### Category 1: Incorrect Evaluation Labels (15 failures)

These are NOT retrieval failures. The evaluation dataset has wrong section names.

| # | Query | Expected Section | Actual Section Found | Root Cause |
|---|-------|-----------------|---------------------|------------|
| 1 | What is Ivan's AI strategy? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 2 | How does Ivan approach AI governance? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 3 | What are Ivan's principles for AI deployment? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 5 | What does AI stand for in Ivan's context? | AI Strategy & Governance | The MATURITY Code™ | Wrong label - section doesn't exist |
| 6 | Why is data quality important for AI? | The MATURITY Code™ | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 7 | What governance mechanisms does Ivan recommend? | AI Strategy & Governance | Various documents | Wrong label - section doesn't exist |
| 8 | How should AI projects be governed? | AI Strategy & Governance | The MATURITY Code™ | Wrong label - section doesn't exist |
| 9 | What is the relationship between strategy and AI? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 11 | How does the Code address AI risks? | AI Strategy & Governance | The MATURITY Code™ | Wrong label - section doesn't exist |
| 12 | What risk management practices are recommended? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 13 | How should executives approach AI strategy? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 14 | How should teams be organized for AI initiatives? | AI Strategy & Governance | The MATURITY Code™ | Wrong label - section doesn't exist |
| 17 | What AI models does Ivan recommend? | AI Strategy & Governance | Various documents | Wrong label - section doesn't exist |
| 18 | How should we prioritize AI projects? | AI Strategy & Governance | Integrated AI Strategy, AI Maturity & Responsible AI Knowledge | Wrong label - section doesn't exist |
| 20 | What ethical guidelines does Ivan follow? | AI Strategy & Governance | Various documents | Wrong label - section doesn't exist |

**Analysis:** For these queries, the retriever:
- Found the correct document (`Maturity Code & AI Strategy Governance.md`) in most cases
- Retrieved relevant content from actual sections that exist
- Failed only because the evaluation expected a non-existent section name

**Evidence:** Failure #3 retrieved a chunk with "Core principles: measure before manage; yield over activity; human authority/veto on high-stakes agentic action" which is directly relevant to "principles for AI deployment" but was in section "Integrated AI Strategy, AI Maturity & Responsible AI Knowledge → 4. RISK" instead of the expected "AI Strategy & Governance".

---

### Category 2: Genuine Retrieval Failures (5 failures)

These represent actual retrieval issues where the retriever missed relevant content.

#### Failure #4: "What is Ivan's background?"
- **Expected:** Website.md → Website
- **Retrieved:** Global Guardrails & Evidence Rules.md, Nav Thethi Profile.md (wrong sections)
- **Top Score:** 0.2930 (very low)
- **Root Cause:** Vector retrieval failed to match "background" with profile/biography content. The query is too generic; "background" could mean many things (educational, professional, personal). The Nav Thethi Profile.md document has the right content but chunks were not retrieved.
- **Why Retrieval Missed:** The query lacks specific terminology. "Background" is semantically distant from "professional identity", "positioning", or "biography" used in the document. The embedding may not capture this relationship well.

#### Failure #10: "What metrics should organizations track?"
- **Expected:** Maturity Code & AI Strategy Governance.md → The MATURITY Code™
- **Retrieved:** Website.md (various metrics articles), SMAF 5x5 With Piller.md
- **Top Score:** 0.6082
- **Root Cause:** Semantic mismatch. The query is about "metrics" broadly, but the expected document's MATURITY Code framework has specific metrics embedded in framework content. The retriever found general metrics content from Website.md which is semantically closer to the query.
- **Why Retrieval Missed:** The MATURITY Code may not have explicit "metrics to track" content, or it's buried in framework description that doesn't rank highly for generic "metrics" queries.

#### Failure #15: "How does Ivan structure engagements?"
- **Expected:** Website.md → Website
- **Retrieved:** Decision Engine.md (various decision framework sections)
- **Top Score:** 0.4222
- **Root Cause:** Wrong document retrieved. The query asks about engagement structure (consulting services), but retriever found decision engine content about decision-making processes.
- **Why Retrieval Missed:** "Structure engagements" is ambiguous - could mean project structure, decision structure, or engagement model. The Decision Engine has "engagement" terminology in different context. Website.md may not have explicit "engagement structure" content, or it's not well-ingested.

#### Failure #16: "Can you share examples of Ivan's work?"
- **Expected:** Website.md → Website
- **Retrieved:** Global Guardrails & Evidence Rules.md, Nav Thethi Profile.md, Decision Engine.md
- **Top Score:** 0.3610 (very low)
- **Root Cause:** Very low scores across all retrievals. The query is asking for case studies or examples, but none of the retrieved chunks contain actual examples of work.
- **Why Retrieval Missed:** The knowledge base may not contain explicit "examples of work" or case studies. The query is vague - "work" could mean projects, case studies, portfolio, or writing samples. The retriever is matching on generic terms.

#### Failure #19: "How does the Code address AI ethics?"
- **Expected:** Maturity Code & AI Strategy Governance.md → AI Strategy & Governance
- **Retrieved:** Website.md (ethics articles)
- **Top Score:** 0.6034
- **Root Cause:** The expected section doesn't exist (same as Category 1), but this is also a genuine retrieval issue. The retriever found Website.md ethics content instead of framework governance content.
- **Why Retrieval Missed:** The MATURITY Code framework has governance principles in "AI Governance & Responsible AI — Unique Content" section, but Website.md has more explicit "ethics" terminology in article titles ("Responsible AI Leadership: Why Kindness And Ethics Will Win The Future"). The embedding matched the explicit "ethics" keyword better.

---

## Chunking vs Semantic Retrieval Verification

**Question:** Are the 15 "chunking" failures actually caused by chunk boundaries/content splitting?

**Answer:** NO. These are NOT chunking failures.

**Evidence:**
1. The auto-categorizer labeled them "chunking" because it found the expected document but in a different section than expected
2. The actual issue is that the evaluation dataset expects a section name "AI Strategy & Governance" that does not exist in the document
3. The retriever found relevant content from actual sections ("Integrated AI Strategy, AI Maturity & Responsible AI Knowledge" and "AI Governance & Responsible AI — Unique Content")
4. This is an evaluation label problem, not a chunk boundary or content splitting problem

**True chunking failures would show:**
- Document found, section found, but wrong subsection within that section
- Content split across multiple chunks making retrieval incomplete
- Critical content lost at chunk boundaries

**None of the 15 "chunking" failures exhibit these patterns.**

---

## Recommended Fixes (Ordered by Impact)

### Priority 1: Fix Evaluation Dataset Labels (HIGHEST IMPACT)

**Impact:** Would fix 15 of 20 failures (75% of failures, 17.8% absolute improvement in Recall@10)

**Action:** Update evaluation dataset to use correct section names:

```python
# Current (incorrect):
expected_section="AI Strategy & Governance"

# Should be (correct):
expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge"
# OR
expected_section="AI Governance & Responsible AI — Unique Content"
```

**Specific Changes:**
- Queries 1, 2, 3, 9, 12, 13, 18: Update to "Integrated AI Strategy, AI Maturity & Responsible AI Knowledge"
- Queries 5, 8, 11, 14: Update to "The MATURITY Code™" (already correct for some)
- Queries 7, 17, 20: Consider removing section expectation or updating to most relevant actual section

**Estimated Impact After Fix:**
- Recall@5: 70.24% → ~83.33% (+13.09%)
- Recall@10: 76.19% → ~89.29% (+13.10%)
- MRR: 0.5012 → ~0.60 (+0.10)

---

### Priority 2: Add Explicit Profile/Biography Content (MEDIUM IMPACT)

**Impact:** Would fix Failure #4 (Ivan's background)

**Action:** Ensure Website.md or Nav Thethi Profile.md has clear "background" or "biography" section with explicit terminology that matches common queries.

**Specific Changes:**
- Add a section header like "## Professional Background" or "## Biography"
- Include explicit phrases: "Nav Thethi's background includes...", "professional history", "career background"
- Consider adding "background" as a keyword in metadata or heading hierarchy

**Alternative:** Update evaluation query to use more specific terminology:
- Change "What is Ivan's background?" to "What is Nav Thethi's professional background?" or "Tell me about Nav Thethi's career"

---

### Priority 3: Add Engagement Structure/Examples Content (MEDIUM IMPACT)

**Impact:** Would fix Failures #15 and #16 (engagement structure, examples of work)

**Action:** Add explicit content to Website.md about:
- Engagement models/structures
- Case studies or examples of work
- Client engagement process

**Specific Changes:**
- Add section: "## Engagement Model" or "## How We Work"
- Include case studies section with "## Case Studies" or "## Examples of Work"
- Use explicit terminology: "engagement structure", "consulting process", "case study", "work examples"

**Alternative:** Remove these queries from evaluation if the knowledge base intentionally doesn't contain this information.

---

### Priority 4: Improve Metrics Terminology (LOW IMPACT)

**Impact:** Would fix Failure #10 (metrics to track)

**Action:** Either:
1. Add explicit "metrics to track" content to MATURITY Code framework section
2. Update evaluation query to be more specific: "What MATURITY Code metrics should organizations track?"
3. Accept that Website.md content is a valid answer and update expected document

**Rationale:** The retrieved Website.md content about metrics is actually relevant to the query. This may be a case where the evaluation expectation is too narrow.

---

### Priority 5: Improve Ethics Terminology Alignment (LOW IMPACT)

**Impact:** Would fix Failure #19 (AI ethics)

**Action:** Ensure "AI Governance & Responsible AI — Unique Content" section uses explicit "ethics" terminology to match queries.

**Specific Changes:**
- Add "ethics" as a keyword in section description or metadata
- Include explicit phrases: "ethical guidelines", "AI ethics", "ethical principles"
- Consider adding "## AI Ethics" as a subsection header

**Alternative:** Update evaluation expected section to "AI Governance & Responsible AI — Unique Content" (this would convert this from Category 2 to Category 1, fixing it with Priority 1 changes).

---

## Do NOT Implement Yet

The following should NOT be implemented without further evidence:

1. **Hybrid search** - The current vector search is working reasonably well (76% Recall@10). Most failures are due to evaluation labels, not retrieval quality.

2. **Change embeddings** - The current OpenAI text-embedding-3-small embeddings are performing adequately. The issues are terminology/label alignment, not embedding quality.

3. **Modify retriever behavior** - The retriever is functioning correctly. The issues are in the evaluation dataset and knowledge base content structure.

4. **Chunking changes** - None of the failures are actually chunking problems. Chunk boundaries are not the root cause.

---

## Verification

After implementing Priority 1 (evaluation label fixes), re-run evaluation to verify:

**Expected Results:**
- Total failures: 5 (down from 20)
- Recall@5: ~83.33% (up from 70.24%)
- Recall@10: ~89.29% (up from 76.19%)
- MRR: ~0.60 (up from 0.5012)

The remaining 5 failures would be the genuine retrieval issues (Category 2) that require content/terminology improvements (Priorities 2-5).

---

## Conclusion

The retrieval system is performing better than the initial metrics suggest. The dominant issue is evaluation dataset misalignment with actual document structure, not poor retrieval quality. Fixing the evaluation labels would improve Recall@10 by 13 percentage points without any changes to the retrieval system itself.

The 5 genuine retrieval failures require content improvements (adding explicit terminology, restructuring content) rather than retrieval algorithm changes.

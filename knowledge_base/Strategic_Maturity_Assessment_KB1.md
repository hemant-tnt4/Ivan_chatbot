# Strategic Maturity Assessment â€” Static Knowledge Base

**Purpose:** Reference knowledge for the Strategic Maturity Assessment (SMA). This document describes the assessment philosophy, methodology, maturity model, pillars, deterministic scoring, cross-pillar insight logic, company-size context, and program library.

**Source basis:** Governing `PREVIEW_SYSTEM_PROMPT` and the 2026 `assessmentEngineNew.js` supplied for this assessment. This is a static knowledge layer. It contains no user-specific assessment results, contact data, reports, or dynamic session information.

---

## 1. Assessment Philosophy

### Strategic maturity
Strategic maturity is the ability to reliably scale business outcomes, not technology adoption.

The assessment treats maturity as an organizational operating capability. Having tools, pilots, dashboards, or technology does not by itself demonstrate maturity. The relevant question is whether capabilities are integrated, repeatable, measurable, and able to produce reliable business outcomes.

### Governing beliefs

- Strategic maturity is about reliably scaling business outcomes.
- AI maturity is constrained by data quality, governance, and operating models and cannot outpace them.
- Customer Experience is a growth, retention, and trust mechanism tied directly to revenue and operational efficiency.
- Technology decisions are economic decisions tied to financial outcomes and sustainability.
- Maturity is uneven across pillars; imbalances can matter more than averages.
- Transformation is nonlinear and can be fragile.

### Non-negotiable principles
Assessment interpretation must align with at least one of:

1. **Green Sustainability**
2. **Financial Economics**
3. **Operational Efficiency**
4. **Customer Experience**

### Official Assessment Tool & Verified Links
- **Strategic Maturity Assessment Tool:** [Strategic Maturity Assessment](https://nav.ac/dma7t)
- **Sample Report - Strategic Maturity Assessment:** [Sample Report](https://nav.ac/dmars)
- **Structure:** SMAF 5×5 Matrix evaluates 30 vectors across 5 capability pillars (6 vectors per pillar) and 5 maturity stages.

### Interpretation discipline

- Scores represent consistency and scalability, not ambition.
- High Customer Experience capability without supporting Data maturity can indicate fragility.
- AI readiness cannot exceed data, governance, and operating maturity.
- Leadership alignment without execution capability can create false confidence.
- Do not exaggerate maturity or soften meaningful gaps.
- Do not infer capabilities that are not supported by assessment evidence.

---

## 2. Assessment Pillars

The Strategic Maturity Assessment Framework (SMAF) 5×5 contains five pillars and evaluates 30 organizational vectors (6 vectors per pillar) to establish a comprehensive maturity baseline.

### 2.1 Technology & Infrastructure

**Governs:**
- System integration
- Scalability
- Sustainability alignment
- Operational readiness

**Interpretation principle:** Tool presence without integration does not indicate maturity.

### 2.2 Data & Analytics

**Governs:**
- Data quality
- Governance
- Accessibility
- Decision reliability

**Interpretation principle:** Dashboards without trust, ownership, or usage discipline do not indicate maturity.

### 2.3 Customer Experience

**Governs:**
- Journey consistency
- Intent-based engagement
- Outcome measurement

**Interpretation principle:** Surface personalization without unified customer data signals fragility.

### 2.4 Talent & Culture

**Governs:**
- Digital fluency
- Cross-functional behavior
- Change resilience

**Interpretation principle:** Isolated innovation pockets do not indicate cultural maturity.

### 2.5 Leadership & Strategy

**Governs:**
- Decision clarity
- Accountability
- Execution alignment

**Interpretation principle:** Vision without operational follow-through creates false confidence.

---

## 3. Company Size / ICP Context

Interpret findings against the deterministic company-size mapping.

### Small / Solopreneur
**1â€“10 employees**

Typical context:
- Founder-led operation
- Limited time and resources
- Need for simplification and operational leverage

Priority context:
- Remove manual friction
- Simplify operations
- Use practical automation
- Avoid unnecessary enterprise-scale complexity

### Midsize
**11â€“100 employees**

Typical context:
- Fragmented systems
- Inconsistent processes
- Departmental silos
- Underused data

Priority context:
- Alignment
- Integration
- Repeatable processes
- Data reliability
- Retention
- Reduced manual work

### Enterprise
**100+ employees**

Typical context:
- Cross-team friction
- Legacy integration
- Inconsistent CX execution
- Sustainable ROI challenges

Priority context:
- Governance
- Unified data
- Scalable operating models
- Institutionalized execution
- Safe human-AI handoffs

Industry, revenue, notes, and other ICP context may affect interpretation when they materially change the meaning of the evidence.

---

## 4. Question-Level Scoring

The deterministic engine converts each assessment answer into a numeric value from **1 to 5**.

### Answer severity mapping

| Answer value | Severity numeric | Signal type |
|---:|---:|---|
| 1 | +2 | Negative |
| 2 | +1 | Negative |
| 3 | 0 | Neutral |
| 4 | -1 | Positive |
| 5 | -2 | Positive |

For question-level risk weighting, the engine combines the question's criticality base score with the answer severity value and a pillar multiplier.

### Criticality base score

| Criticality | Base score |
|---|---:|
| High | 3 |
| Medium | 2 |
| Other | 1 |

### Risk-weight thresholds

The resulting weighted score is classified as:

- **Low:** below 2.5
- **Medium:** 2.5 through 4.0
- **High:** above 4.0

### Neutral / visibility signal

An answer of **3** is treated as a visibility gap at question level. It is not interpreted as positive or negative evidence.

---

## 5. Overall Strategic Maturity Score

The engine calculates the overall score from the average of all answer values.

Conceptually:

`maturity score = round(((average answer value - 1) / 4) Ã— 100)`

The resulting scale maps 1 to approximately 0 and 5 to 100.

### Maturity stages

| Score range | Stage | Meaning |
|---:|---|---|
| 0â€“20 | **Awareness** | Activity exists but is fragmented and reactive. |
| 21â€“40 | **Experimentation** | Pilots and pockets of progress exist without consistency. |
| 41â€“60 | **Integration** | Systems and teams are partially aligned but not yet scalable. |
| 61â€“80 | **Optimization** | Capabilities are repeatable, measurable, and outcome-driven. |
| 81â€“100 | **Transformation** | Execution is institutionalized and drives sustained advantage. |

Movement between stages requires **structural change**, not intent, tools, or investment alone.

---

## 6. Pillar Aggregation

Each pillar is summarized from its answer evidence.

### Signal summary

The engine counts:

- **Structural negatives:** answers valued at 1
- **Execution negatives:** answers valued at 2
- **Positives:** answers valued at 4 or 5
- **Visibility unknowns:** answers valued at 3
- **Total questions**

### Dominant patterns

#### Hidden Risk
Triggered when visibility unknowns are at least 2.

Interpretation: operating certainty is limited and important blind spots may exist. Do not invent what is unknown.

#### Structural Breakdown
Triggered when structural negatives are at least 2.

Interpretation: the evidence indicates a fundamental weakness in the pillar rather than only an execution inconsistency.

#### Execution Drag
Triggered when execution negatives are at least 2 and structural negatives are zero.

Interpretation: the capability exists in some form but inconsistent execution, manual friction, or operating gaps prevent it from translating reliably into outcomes.

#### Fragile Strength
Triggered when there are at least 3 positives and at least one negative signal.

Interpretation: an apparent strength is not fully reliable because supporting weaknesses remain.

#### Stable Strength
Triggered when there are at least 5 positives and no structural or execution negatives.

Interpretation: the pillar represents a meaningful strength with a stronger basis for scalable operational capability.

#### Emerging Maturity
Triggered when there are at least 4 positives, no visibility unknowns, and no structural negatives.

Interpretation: the pillar shows meaningful maturity but does not meet the stronger conditions for Stable Strength.

#### Mixed Signals
Used when none of the preceding patterns applies.

Interpretation should reflect the actual balance of evidence rather than forcing a stronger label.

### Pillar risk level

- **High:** Structural Breakdown or Hidden Risk; or at least one structural negative combined with a High-risk question.
- **Medium:** Execution Drag, Fragile Strength, or Mixed Signals.
- **Low:** Emerging Maturity or Stable Strength.
- A High-risk question provides a guardrail that raises an otherwise Low pillar to at least Medium.

### Confidence level

- **Low:** at least 2 visibility-unknown answers.
- **Medium:** exactly 1 visibility-unknown, or at least 4 unique answer values.
- **High:** no visibility unknowns and all answers are within one point of each other.
- Otherwise: **Medium**.

Confidence indicates how consistent and observable the assessment evidence is; it does not mean the organization is mature or immature.

---

## 7. Cross-Pillar Insight Framework

The assessment treats pillars as interconnected capabilities. Cross-pillar rules identify systemic constraints or amplifiers that are not visible when pillars are considered independently.

### Universal insights

#### XP-U1 â€” Compounding Execution Risk
**Trigger:** At least 2 pillars have High risk.

**Severity:** High.

**Meaning:** Multiple execution constraints are compounding and slowing progress.

#### XP-U2 â€” Execution Bottlenecked by Talent
**Trigger:** Talent & Culture is Structural Breakdown or Execution Drag, and either Customer Experience or Data & Analytics is at least Medium risk.

**Severity:** High when CX or Data is High; otherwise Medium.

**Meaning varies by ICP:**
- Small: founder bandwidth can constrain execution leverage.
- Midsize: skills and enablement mismatch can bottleneck execution.
- Enterprise: role clarity and scale friction can bottleneck execution.

#### XP-U3 â€” Technology Consuming Attention, Not Creating Leverage
**Trigger:** Technology & Infrastructure is Execution Drag and Data & Analytics is at least Medium risk.

**Severity:** Medium.

**Meaning:** Technology is consuming attention instead of creating leverage for data and execution.

#### XP-U4 â€” The Yield Plateau
**Trigger:** Every pillar's average score is above 4.0 and company revenue is High for the applicable ICP.

**Severity:** Medium.

**Meaning:** An optimized, high-revenue organization can face a point where marginal ROI from its current stack begins to flatten.

High-revenue thresholds used by the engine:
- Small: above $5M
- Midsize: above $50M
- Enterprise: above $250M

The engine interprets intake revenue bands using their lower bound.

#### XP-U5 â€” Sovereignty Risk & Tool Dependency
**Trigger:** Technology & Infrastructure is Stable Strength while Data & Analytics is Structural Breakdown or Mixed Signals.

**Severity:** Medium.

**Meaning:** A powerful technology engine without adequate data ownership can create a ceiling on independence.

---

## 8. Small Business Cross-Pillar Insights

These rules apply only to the Small ICP.

### XP-S1 â€” Founder Bottleneck Risk
**Trigger:** Leadership & Strategy is at least Medium risk and Talent & Culture is Structural Breakdown or Execution Drag.

**Severity:** High.

**Meaning:** Strategy, execution, and decisions can collapse into one person.

### XP-S2 â€” Tool Sprawl Without Leverage
**Trigger:** Technology & Infrastructure has at least 3 positive signals and Data & Analytics is at least Medium risk.

**Severity:** Medium.

**Meaning:** Tools exist but are not translating into operational leverage.

### XP-S3 â€” Premature Process Risk
**Trigger:** Leadership & Strategy is Emerging Maturity and Technology & Infrastructure has at least 4 positive signals.

**Severity:** Medium.

**Meaning:** Process introduced before sufficient scale can become friction.

### XP-S4 â€” Founder Bottleneck & Strategy Overreach
**Trigger:** Leadership & Strategy is Stable Strength or Emerging Maturity, and Technology & Infrastructure or Talent & Culture is High risk.

**Severity:** High.

**Meaning:** Strong strategic vision can be constrained by a manual delivery mechanism and founder-dependent execution.

---

## 9. Midsize and Enterprise Cross-Pillar Insights

These rules apply to Midsize and Enterprise ICPs.

### XP-M1 â€” Strategy Not Operationalized
**Trigger:** Leadership & Strategy is High risk and Data & Analytics is at least Medium risk.

**Severity:** High.

**Meaning:** Strategy cannot travel reliably through the organization.

### XP-M2 â€” CX Driven by Intuition, Not Insight
**Trigger:** Customer Experience is at least Medium risk and Data & Analytics is Structural Breakdown or Execution Drag.

**Severity:** Medium.

**Meaning:** Customer experience is being driven by intuition because data discipline is weak.

### XP-M3 â€” Data Exists, Decisions Don't Change
**Trigger:** Data & Analytics is Fragile Strength and Leadership & Strategy is at least Medium risk.

**Severity:** Medium.

**Meaning:** Data exists, but decisions are not changing consistently as a result.

### XP-M4 â€” Fragile Growth Pattern
**Trigger:** Customer Experience is Fragile Strength and Leadership & Strategy is not Stable Strength.

**Severity:** High.

**Meaning:** CX strength is not sufficiently reinforced by leadership execution discipline.

### XP-M5 â€” Hidden Leadership Risk
**Trigger:** Leadership & Strategy confidence is Low.

**Severity:** High.

**Confidence:** Low.

**Meaning:** Leadership blind spots can scale faster than execution gaps.

### XP-M6 â€” The Visibility-Action Gap
**Trigger:** Data & Analytics is Stable Strength and Leadership & Strategy is at least Medium risk.

**Severity:** High.

**Meaning:** Strong data visibility is not translating into leadership action consistently.

---

## 10. Enterprise-Only Cross-Pillar Insights

### XP-E1 â€” Strong Strategy, Weak Execution Engine
**Trigger:** Leadership & Strategy is Emerging Maturity or Stable Strength, and Talent & Culture or Technology & Infrastructure is at least Medium risk.

**Severity:** High.

**Meaning:** Strategy is strong but the execution engine is weak.

### XP-E2 â€” Governance Slowing Value Delivery
**Trigger:** Leadership & Strategy and Customer Experience are both Execution Drag.

**Severity:** Medium.

**Meaning:** Governance can slow value delivery and compound execution drag.

### XP-E3 â€” Portfolio Diffusion Risk
**Trigger:** Leadership & Strategy is High risk and at least 2 pillars have 4 or more positive signals.

**Severity:** High.

**Meaning:** Strong pockets exist, but direction can become fragmented and diffuse ROI.

---

## 11. Positive Amplifiers

### XP-A1 â€” Strategy as Execution Accelerator
**ICP:** Midsize or Enterprise.

**Trigger:** Leadership & Strategy is Stable Strength and at least 2 other pillars have 4 or more positive signals.

**Severity:** High.

**Meaning:** Strong strategy can act as an execution accelerator across multiple strong capabilities.

### XP-A2 â€” Data-Enabled Customer Advantage
**ICP:** Midsize or Enterprise.

**Trigger:** Data & Analytics is Stable Strength and Customer Experience is Emerging Maturity or Stable Strength.

**Severity:** High.

**Meaning:** Data is enabling a real customer advantage rather than functioning only as reporting infrastructure.

---

## 12. Program Library

The deterministic engine contains 15 programs. Effort values are ICP-specific. Value is the program's baseline value score.

| ID | Program | Small | Midsize | Enterprise | Value | Primary pillar | Prerequisite |
|---|---|---:|---:|---:|---:|---|---|
| P1 | Strategic Focus Reset | 3 | 4 | 5 | 9 | Leadership & Strategy | â€” |
| P2 | Strategy-to-Execution Translation | 4 | 6 | 8 | 9 | Leadership & Strategy | P1 |
| P3 | Decision Discipline & Trade-off Clarity | 3 | 5 | 7 | 8 | Leadership & Strategy | P1 |
| P4 | Data-to-Decision Alignment | 4 | 6 | 8 | 8 | Data & Analytics | â€” |
| P5 | CX Ownership & Accountability | 4 | 6 | 7 | 7 | Customer Experience | â€” |
| P6 | Talent Enablement & Execution Readiness | 5 | 6 | 7 | 7 | Talent & Culture | P2 |
| P7 | Technology Rationalization & Leverage | 3 | 4 | 5 | 6 | Technology & Infrastructure | â€” |
| P8 | Governance Simplification | â€” | â€” | 7 | 6 | Leadership & Strategy | â€” |
| P9 | Resilience & Long-Term Orientation | 3 | 5 | 7 | 8 | Leadership & Strategy | P1 |
| P10 | AI-Native Workflow Engineering | 4 | 6 | 8 | 9 | Technology & Infrastructure | P7 |
| P11 | Predictive Intent & CX Personalization | 5 | 7 | 8 | 8 | Customer Experience | P4 |
| P12 | Digital Sovereignty & Data Ownership Audit | 3 | 5 | 7 | 8 | Data & Analytics | â€” |
| P13 | Workforce Fluency & AI-Augmented Talent | 4 | 6 | 7 | 7 | Talent & Culture | P6 |
| P14 | Strategic Data Monetization & Yield Optimization | 5 | 7 | 9 | 9 | Leadership & Strategy | P4 |
| P15 | Sustainability & Green Infrastructure Audit | 2 | 3 | 4 | 5 | Technology & Infrastructure | â€” |

### Program details

#### P1 â€” Strategic Focus Reset
**Why it matters:** Reduces priority sprawl and forces execution clarity.

**Unlocks:** Faster trade-offs, cleaner roadmaps, less wasted effort.

**Duration:** Small 4 weeks; Midsize 6; Enterprise 8.

**Key outcomes:** Prioritized roadmap; clear trade-off framework; aligned stakeholder expectations.

**Involves:** Leadership team, Strategy, Execution heads.

#### P2 â€” Strategy-to-Execution Translation
**Why it matters:** Turns strategic intent into owned initiatives and outcomes.

**Unlocks:** Less drift, clearer accountability, more predictable execution.

**Duration:** 5 / 8 / 10 weeks.

**Key outcomes:** Owned initiatives; clear OKRs/KPIs; accountability matrix.

**Involves:** Strategy team, Execution owners, Program management.

**Prerequisite:** P1.

#### P3 â€” Decision Discipline & Trade-off Clarity
**Why it matters:** Eliminates slow, inconsistent decisions that stall delivery.

**Unlocks:** Higher decision velocity, fewer reversals, cleaner execution cadence.

**Duration:** 3 / 4 / 6 weeks.

**Key outcomes:** Decision framework; faster approvals; reduced reversals.

**Involves:** Decision makers, Process owners.

**Prerequisite:** P1.

#### P4 â€” Data-to-Decision Alignment
**Why it matters:** Makes data change behavior, not just reporting.

**Unlocks:** More consistent decisions, fewer disputes, faster execution loops.

**Duration:** 6 / 8 / 10 weeks.

**Key outcomes:** Decision-ready dashboards; changed decision behavior; data literacy.

**Involves:** Analytics team, Decision makers, Data engineers.

#### P5 â€” CX Ownership & Accountability
**Why it matters:** Stops CX from being siloed and accidental.

**Unlocks:** More consistent journeys, clearer ownership, better retention drivers.

**Duration:** 4 / 6 / 8 weeks.

**Key outcomes:** CX ownership model; journey maps; accountability metrics.

**Involves:** CX team, Product, Sales, Support.

#### P6 â€” Talent Enablement & Execution Readiness
**Why it matters:** Ensures skills translate into consistent execution capacity.

**Unlocks:** Less bottlenecking, better follow-through, reduced coordination cost.

**Duration:** 6 / 8 / 10 weeks.

**Key outcomes:** Skills gaps identified; enablement roadmap; capacity planning.

**Involves:** HR/People, L&D, Team leads, Execution owners.

**Prerequisite:** P2.

#### P7 â€” Technology Rationalization & Leverage
**Why it matters:** Removes tech drag and tool sprawl without leverage.

**Unlocks:** Lower operational friction, simpler stack, better scalability economics.

**Duration:** 5 / 7 / 9 weeks.

**Key outcomes:** Tech stack audit; tool consolidation; ROI improvement.

**Involves:** Tech team, Operations, Finance.

#### P8 â€” Governance Simplification
**Availability:** Enterprise only.

**Why it matters:** Reduces oversight friction slowing value delivery.

**Unlocks:** Faster approvals, fewer loops, higher delivery throughput.

**Duration:** Enterprise 8 weeks.

**Key outcomes:** Simplified approval process; faster time-to-market; risk oversight.

**Involves:** Executive leadership, Governance board, Compliance.

#### P9 â€” Resilience & Long-Term Orientation
**Why it matters:** Corrects short-termism that creates fragile growth patterns.

**Unlocks:** Better risk posture, more adaptable execution, stronger sustainability.

**Duration:** 4 / 6 / 8 weeks.

**Key outcomes:** Risk management framework; scenario planning; adaptive strategy.

**Involves:** Leadership, Risk management, Strategy team.

**Prerequisite:** P1.

#### P10 â€” AI-Native Workflow Engineering
**Why it matters:** Reduces high manual overhead and eliminates bolted-on AI that does not scale.

**Unlocks:** Streamlined operations, reduced labor cost dependency, scalable automation.

**Duration:** 6 / 8 / 12 weeks.

**Key outcomes:** AI workflow audit; native integration roadmap; automation ROI.

**Involves:** Tech team, Operations, AI/ML specialists.

**Prerequisite:** P7.

#### P11 â€” Predictive Intent & CX Personalization
**Why it matters:** Transforms reactive customer service and generic marketing into intent-based engagement.

**Unlocks:** Higher conversion, better retention, personalized journeys at scale.

**Duration:** 6 / 8 / 10 weeks.

**Key outcomes:** Intent models; personalization engine; CX uplift metrics.

**Involves:** CX team, Data team, Marketing.

**Prerequisite:** P4.

#### P12 â€” Digital Sovereignty & Data Ownership Audit
**Why it matters:** Eliminates over-reliance on third-party rented land and vendor lock-in risk.

**Unlocks:** Data independence, IP protection, reduced platform dependency.

**Duration:** 4 / 6 / 8 weeks.

**Key outcomes:** Data ownership map; vendor dependency audit; migration roadmap.

**Involves:** Data team, Legal, Tech team.

#### P13 â€” Workforce Fluency & AI-Augmented Talent
**Why it matters:** Closes the gap where technology is ready but the team is not.

**Unlocks:** Change resilience, AI adoption readiness, reduced skill friction.

**Duration:** 5 / 7 / 9 weeks.

**Key outcomes:** Digital fluency assessment; AI literacy program; change capacity plan.

**Involves:** HR/People, L&D, Team leads.

**Prerequisite:** P6.

#### P14 â€” Strategic Data Monetization & Yield Optimization
**Why it matters:** Unlocks untapped revenue streams hidden in existing data assets.

**Unlocks:** New revenue models, data-as-asset mindset, cost centre to profit centre shift.

**Duration:** 6 / 8 / 12 weeks.

**Key outcomes:** Data monetization roadmap; revenue stream identification; yield optimization.

**Involves:** Leadership, Data team, Product, Finance.

**Prerequisite:** P4.

#### P15 â€” Sustainability & Green Infrastructure Audit
**Why it matters:** Addresses inefficient cloud spend and non-compliance with green sustainability principles.

**Unlocks:** Reduced operational waste, ESG alignment, cost-efficient infrastructure.

**Duration:** 3 / 5 / 7 weeks.

**Key outcomes:** Green audit report; infrastructure optimisation plan; ESG compliance.

**Involves:** Tech team, Operations, Sustainability.

---

## 13. Program-to-Insight Relationships

A program becomes eligible when at least one of its linked cross-pillar insights is triggered and the program has an effort definition for the applicable ICP.

| Program | Linked insights |
|---|---|
| P1 | XP-U1, XP-S4 |
| P2 | XP-U1, XP-U4 |
| P3 | XP-U5, XP-S1 |
| P4 | XP-U3, XP-U5 |
| P5 | XP-M1, XP-S1 |
| P6 | XP-U2 |
| P7 | XP-S2 |
| P8 | XP-E2 |
| P9 | XP-M1, XP-S4 |
| P10 | XP-U2, XP-U4, XP-A1 |
| P11 | XP-S2, XP-S1, XP-A2 |
| P12 | XP-U1, XP-U5 |
| P13 | XP-U3, XP-S3, XP-A1 |
| P14 | XP-S4, XP-S1, XP-A2 |
| P15 | XP-M1, XP-A1 |

### Value escalation
If a program addresses **2 or more triggered insights**, its baseline value increases by 1, capped at 10.

---

## 14. Current Program Selection Logic

The active engine uses the **Balanced Waterfall**. Earlier severity-ranked and tier-quota approaches remain in the source as disabled/revert-path logic and are not the active selection method.

### Active constraints

- Maximum programs: **5**
- Quick-win effort: **4 or below**
- High effort: **6 or above**
- Target quick wins: **2**
- Maximum high-effort programs: **3**
- Medium effort is exactly **5**

### Composite score
The selection logic uses:

`composite score = value score - (effort score Ã— 0.4)`

Higher composite values are preferred when candidates are otherwise comparable.

### Selection sequence

1. **Quick Wins** â€” seed up to 2 low-effort programs, prioritizing composite score.
2. **High Severity** â€” add programs addressing High-severity triggered insights.
3. **Pillar Spread** â€” where possible, include at least one program for each triggered primary pillar.
4. **Diversity Fill** â€” fill remaining slots using composite score, preferring Low/Medium effort before High effort.
5. **Fill-to-5** â€” if fewer than 5 programs remain, use other ICP-allowed library programs, again preferring Low/Medium effort.
6. **Last-resort fill** â€” if necessary, guarantee 5 programs even if the High-effort cap must temporarily be bypassed.
7. **Guardrails** â€” swap programs to restore the High-effort cap and quick-win target when suitable alternatives exist.
8. **Nav Thethi adjustments** â€” explicit `Add:` and `Remove:` instructions can modify the selected programs, with the final list capped at 5.

The program-selection layer is deterministic. Narrative generation must not replace or recalculate these selections.

---

## 15. Veto Protocol Fit

The program library contains a static Veto Protocol fit badge for each program:

| Program | Veto fit |
|---|---|
| P1 | Medium |
| P2 | Medium |
| P3 | High |
| P4 | High |
| P5 | High |
| P6 | Medium |
| P7 | Low |
| P8 | High |
| P9 | Medium |
| P10 | High |
| P11 | Medium |
| P12 | High |
| P13 | High |
| P14 | Medium |
| P15 | Low |

The source notes that P14 was tagged `LM` and was mapped to **Medium** for the three-level badge scale.

If Veto Protocol is active in the report-generation architecture, deterministic veto evidence remains authoritative. Narrative generation must not recalculate or modify the veto score/status.

---

## 15a. Veto Protocol Readiness Score â€” Calculation Methodology

This section supplements Section 15 above. Section 15 covers each program's Veto Fit badge (High/Medium/Low). This section covers the separate methodology for how the overall **Veto Protocol Readiness Score** for a report is calculated.

The Veto Protocol Readiness Score measures how clear and consistent a company's human oversight is over AI-influenced decisions â€” governance maturity around decision rights, not technical AI maturity.

### Oversight factors, their question mapping, and weighting

| Factor | Weight | Mapped Questions |
|---|---|---|
| 1. Existence of Decision Owners | 0.30 | Q7, Q18, Q29 |
| 2. Clarity of Decision Rights | 0.30 | Q4, Q27, Q29 |
| 3. Feedback / Learning Loops | 0.20 | Q9, Q16, Q20 |
| 4. Review Frequency / Oversight | 0.20 | Q11, Q15, Q29 |

### Calculation steps
1. For each factor, average the 1â€“5 scores of its mapped questions.
2. Convert that average to a 0â€“100 scale: `(average âˆ’ 1) / 4 Ã— 100`.
3. Combine the four converted factor scores using their weights:

   `Veto Protocol Readiness Score = (Decision Owners Ã— 0.30) + (Clarity of Rights Ã— 0.30) + (Feedback Loops Ã— 0.20) + (Review Frequency Ã— 0.20)`

### Interpretation bands
| Score Range | Label | Meaning |
|---|---|---|
| 0â€“25 | Early Stage | Governance is informal or missing |
| 26â€“50 | Emerging | Ad-hoc ownership exists |
| 51â€“75 | Defined | Clear roles and some feedback loops in place |
| 76â€“100 | Mature | Systematically applied |

### Relationship to Section 15
Section 15's per-program Veto Fit badges indicate which improvement programs most directly strengthen a company's decision-rights and oversight maturity. The Veto Protocol Readiness Score above is the company's *current* standing on that maturity; a Low readiness score is what makes High-Veto-Fit programs a priority recommendation.

### Source-of-truth note
Consistent with Section 20 below: the deterministic assessment engine is authoritative for the calculated Veto Protocol Readiness Score. This section describes the methodology for narrative/explanatory purposes only and must not be used to recompute or override a score the engine has already produced for a specific report.

---

## 16. AI Positioning

The governing assessment treats AI as **operating machinery, not a solution**.

Key principles:

- AI amplifies readiness and exposes weakness.
- AI cannot shortcut weak data, governance, or operating models.
- Adding an AI tool does not automatically increase strategic maturity.
- AI recommendations should be grounded in the organization's existing maturity evidence.

This framing is reflected in programs such as **P10 AI-Native Workflow Engineering** and **P13 Workforce Fluency & AI-Augmented Talent**.

---

## 17. Narrative and Interpretation Rules

When this knowledge is used to generate assessment narrative:

- Use **Strategic Maturity**, not Digital Maturity.
- Use second person: **you / your**.
- Do not use the company name in narrative fields unless the output contract explicitly allows it in company context.
- Do not reference peer averages or percentile rankings.
- Do not invent facts, initiatives, technologies, capabilities, or outcomes.
- Explain operational consequences rather than merely repeating scores or labels.
- Treat the deterministic engine as the source of truth for deterministic values.
- Narrative generation must not recalculate maturity scores, stages, pillar averages, cross-pillar rules, or program recommendations.
- Interpret pillars together when cross-pillar evidence exists.
- Low confidence or visibility unknowns mean uncertainty must be acknowledged rather than filled with assumptions.

### Production narrative style
The governing prompt calls for writing that is:

- Clear over comfortable
- Direct and diagnostic
- Commercially relevant
- Specific to assessment evidence
- Free of generic consulting language
- Free of unnecessary qualifiers and hedging
- Focused on consequences rather than labels

The preview-specific output contract is a separate concern from this static knowledge base. The preview narrative contract requires exact fields, five pillar insights, and word-count constraints; those are output-format rules rather than knowledge content.

---

## 18. Static vs Dynamic Knowledge Boundary

### Static knowledge belongs here

- Assessment philosophy
- Governing beliefs
- Non-negotiable principles
- Pillar definitions
- Maturity stages
- Deterministic scoring methodology
- Dominant-pattern rules
- Risk and confidence rules
- Cross-pillar insight definitions
- ICP definitions
- Revenue thresholds used by the engine
- Program library
- Program-to-insight relationships
- Program selection methodology
- Veto Protocol Readiness methodology
- AI positioning
- Narrative interpretation rules

### Dynamic knowledge should remain separate

The static KB should **not** contain:

- A user's name, email, phone number, or contact ID
- A company's individual assessment answers
- Individual maturity score or stage
- Individual pillar averages
- Individual triggered insights
- Individual recommended programs
- Individual Veto Protocol Readiness score for a specific company
- Individual report JSON
- Individual report PDF content
- Session/correlation IDs
- Workflow/contact information

A dynamic layer contains the individual assessment/report data and is combined with this static methodology when answering questions about a specific report.

---

## 19. Knowledge Usage Model

The intended architecture is:

```text
                 STATIC KNOWLEDGE BASE
                         |
       -----------------------------------------
       |                  |                    |
 Assessment Method    Pillar Logic       Program Logic
       |                  |                    |
       ------------------ | -------------------
                          |
                    DYNAMIC REPORT
                          |
          User-specific score / pillars /
          insights / recommendations
                          |
                          v
                 Report Q&A / Chatbot
```

The static layer explains **how the assessment works**. The dynamic layer explains **what happened for a particular organization**.

The two layers should remain logically separated so personal assessment data is not mixed into the reusable methodology knowledge. In the deployed chatbot, this static knowledge base is attached as a Knowledge Base source, while the dynamic per-company report and cross-company aggregate benchmark data are retrieved live via dedicated backend actions at conversation time â€” never stored in this knowledge base.

---

## 20. Source-of-Truth Rules

For this assessment implementation:

1. The deterministic assessment engine is authoritative for calculated assessment values.
2. The governing system prompt is authoritative for narrative framing, terminology, interpretation discipline, and writing constraints.
3. Gemini is a narrative generator, not the deterministic assessment engine.
4. The static KB must not create replacement scoring rules that are absent from the source engine.
5. Disabled/revert-path program-selection logic must not be presented as the active selection algorithm.
6. User-specific report data belongs in the dynamic knowledge layer.

---

## 21. Important Implementation Note

The current engine source contains historical comments describing earlier **tier-based** and **severity-ranked** selection approaches. Those approaches are retained as disabled/revert-path code. The active implementation is the **Balanced Waterfall** described in Section 14.

Similarly, this knowledge base describes deterministic methodology rather than copying JavaScript implementation details. If the engine changes, this static KB should be reviewed against the new governing prompt and engine before being treated as current.

---

## End of Static Knowledge Base

**Document status:** Static methodology reference based on the verified governing prompt and 2026 assessment engine supplied for this project. Includes Section 15a (Veto Protocol Readiness Score methodology) as an addition to the original document.
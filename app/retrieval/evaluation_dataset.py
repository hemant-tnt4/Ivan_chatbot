"""Evaluation dataset for retrieval testing.

Contains ~50 representative Ivan questions covering canonical knowledge bases.
Each question specifies expected document, section, and chunk where applicable.
"""

from app.retrieval.schemas import EvaluationQuery

EVALUATION_DATASET = [
    # MATURITY Code Framework
    EvaluationQuery(
        query_text="What is the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        expected_subsection="Framework-related published content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="How is the MATURITY Code different from Digital Transformation?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        expected_subsection="Framework-related published content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="Can we implement the Code if our data is messy?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        expected_subsection="Framework-related published content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="How long does it take to see Yield with the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        expected_subsection="Framework-related published content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="How does the Code solve the Alignment Gap?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        expected_subsection="Framework-related published content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="What are the three pillars of the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="What is Strategic Reform in the context of MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),

    # AI Strategy & Governance
    EvaluationQuery(
        query_text="What is Ivan's AI strategy?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="ai_strategy"
    ),
    EvaluationQuery(
        query_text="How does Ivan approach AI governance?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="ai_strategy"
    ),
    EvaluationQuery(
        query_text="What are Ivan's principles for AI deployment?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="ai_strategy"
    ),

    # Website/Published Content
    EvaluationQuery(
        query_text="What services does Ivan offer?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="services"
    ),
    EvaluationQuery(
        query_text="What industries does Ivan work with?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="services"
    ),
    EvaluationQuery(
        query_text="How can I contact Ivan?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="contact"
    ),
    EvaluationQuery(
        query_text="What is Ivan's background?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="about"
    ),

    # Exact Terminology / Names
    EvaluationQuery(
        query_text="Who is Nav?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="terminology"
    ),
    EvaluationQuery(
        query_text="What is the Alignment Gap?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="terminology"
    ),
    EvaluationQuery(
        query_text="What does Yield mean in the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="terminology"
    ),

    # Numerical Information
    EvaluationQuery(
        query_text="What is the 2026 standard?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="numerical"
    ),
    EvaluationQuery(
        query_text="How many pillars does the MATURITY Code have?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="numerical"
    ),

    # Acronyms
    EvaluationQuery(
        query_text="What does AI stand for in Ivan's context?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="acronyms"
    ),

    # Implementation/Process Questions
    EvaluationQuery(
        query_text="How do we start implementing the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="implementation"
    ),
    EvaluationQuery(
        query_text="What are the first steps for Strategic Reform?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="implementation"
    ),

    # Semantic/Conceptual Questions
    EvaluationQuery(
        query_text="Why is data quality important for AI?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="semantic"
    ),
    EvaluationQuery(
        query_text="What challenges does the MATURITY Code address?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="semantic"
    ),

    # Specific Features/Capabilities
    EvaluationQuery(
        query_text="Does Ivan provide consulting services?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="services"
    ),
    EvaluationQuery(
        query_text="Can Ivan help with AI implementation?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="services"
    ),

    # Framework Components
    EvaluationQuery(
        query_text="What are the components of the MATURITY Code framework?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="How does the framework ensure alignment?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),

    # Governance Questions
    EvaluationQuery(
        query_text="What governance mechanisms does Ivan recommend?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="governance"
    ),
    EvaluationQuery(
        query_text="How should AI projects be governed?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="governance"
    ),

    # Additional Framework-Specific Questions
    EvaluationQuery(
        query_text="What is the relationship between strategy and AI?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="How does Ivan define successful AI adoption?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="framework"
    ),

    # Data-Related Questions
    EvaluationQuery(
        query_text="What data preparation is needed for the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="data"
    ),
    EvaluationQuery(
        query_text="How does data quality affect AI outcomes?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="data"
    ),

    # Business Value Questions
    EvaluationQuery(
        query_text="What business value does the MATURITY Code provide?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="business_value"
    ),
    EvaluationQuery(
        query_text="How does the Code measure success?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="business_value"
    ),

    # Change Management
    EvaluationQuery(
        query_text="How does the Code handle organizational change?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="change_management"
    ),
    EvaluationQuery(
        query_text="What cultural changes does the MATURITY Code require?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="change_management"
    ),

    # Technology-Specific Questions
    EvaluationQuery(
        query_text="What technologies does the MATURITY Code support?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="technology"
    ),
    EvaluationQuery(
        query_text="Is the MATURITY Code technology-agnostic?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="technology"
    ),

    # Measurement & Metrics
    EvaluationQuery(
        query_text="How is maturity measured in the Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="metrics"
    ),
    EvaluationQuery(
        query_text="What metrics should organizations track?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="metrics"
    ),

    # Risk Management
    EvaluationQuery(
        query_text="How does the Code address AI risks?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="risk"
    ),
    EvaluationQuery(
        query_text="What risk management practices are recommended?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="risk"
    ),

    # Leadership & Strategy
    EvaluationQuery(
        query_text="What role do leaders play in the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="leadership"
    ),
    EvaluationQuery(
        query_text="How should executives approach AI strategy?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="leadership"
    ),

    # Organizational Structure
    EvaluationQuery(
        query_text="What organizational structure supports the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="organization"
    ),
    EvaluationQuery(
        query_text="How should teams be organized for AI initiatives?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="organization"
    ),

    # Timeline & Phasing
    EvaluationQuery(
        query_text="What is the typical timeline for MATURITY Code implementation?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="timeline"
    ),
    EvaluationQuery(
        query_text="What are the phases of implementation?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="timeline"
    ),

    # Common Misconceptions
    EvaluationQuery(
        query_text="Is the MATURITY Code only for large enterprises?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="misconceptions"
    ),
    EvaluationQuery(
        query_text="Does the Code require starting from scratch?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="misconceptions"
    ),

    # Website-Specific Content
    EvaluationQuery(
        query_text="What is Ivan's mission?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="about"
    ),
    EvaluationQuery(
        query_text="What makes Ivan different from other consultants?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="about"
    ),

    # Partnership/Collaboration Questions
    EvaluationQuery(
        query_text="Does Ivan partner with other organizations?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="partnership"
    ),
    EvaluationQuery(
        query_text="How does Ivan work with existing teams?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="partnership"
    ),

    # Pricing/Engagement Model
    EvaluationQuery(
        query_text="How does Ivan structure engagements?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="engagement"
    ),
    EvaluationQuery(
        query_text="What are Ivan's service offerings?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="engagement"
    ),

    # Success Stories/Case Studies
    EvaluationQuery(
        query_text="What kind of results does Ivan deliver?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="results"
    ),
    EvaluationQuery(
        query_text="Can you share examples of Ivan's work?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="results"
    ),

    # Framework Application
    EvaluationQuery(
        query_text="When should we apply the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),
    EvaluationQuery(
        query_text="Is the MATURITY Code suitable for small organizations?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="framework"
    ),

    # AI Implementation Specifics
    EvaluationQuery(
        query_text="What AI models does Ivan recommend?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="ai_implementation"
    ),
    EvaluationQuery(
        query_text="How should we prioritize AI projects?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Strategy & AI Maturity — Unique Content",
        query_category="ai_implementation"
    ),

    # Framework Pillars Deep Dive
    EvaluationQuery(
        query_text="What is Strategic Reform in detail?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="pillars"
    ),
    EvaluationQuery(
        query_text="Explain the Alignment Gap concept",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="pillars"
    ),

    # Measurement and Outcomes
    EvaluationQuery(
        query_text="How do we measure AI maturity?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="measurement"
    ),
    EvaluationQuery(
        query_text="What KPIs should we track for AI?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="measurement"
    ),

    # Organizational Readiness
    EvaluationQuery(
        query_text="Is our organization ready for the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="readiness"
    ),
    EvaluationQuery(
        query_text="What prerequisites does the Code require?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="readiness"
    ),

    # Industry-Specific Questions
    EvaluationQuery(
        query_text="Does the MATURITY Code apply to healthcare?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="industry"
    ),
    EvaluationQuery(
        query_text="Is the framework industry-specific?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="industry"
    ),

    # Ethical Considerations
    EvaluationQuery(
        query_text="How does the Code address AI ethics?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="ethics"
    ),
    EvaluationQuery(
        query_text="What ethical guidelines does Ivan follow?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="Integrated AI Strategy, AI Maturity & Responsible AI Knowledge",
        expected_subsection="AI Governance & Responsible AI — Unique Content",
        query_category="ethics"
    ),

    # Continuous Improvement
    EvaluationQuery(
        query_text="How do we continuously improve with the Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="improvement"
    ),
    EvaluationQuery(
        query_text="What is the feedback loop in the MATURITY Code?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="improvement"
    ),

    # Scalability
    EvaluationQuery(
        query_text="Can the MATURITY Code scale with our growth?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="scalability"
    ),
    EvaluationQuery(
        query_text="How does the framework handle organizational growth?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="scalability"
    ),

    # Integration Questions
    EvaluationQuery(
        query_text="How does the Code integrate with existing processes?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="integration"
    ),
    EvaluationQuery(
        query_text="Can we use the Code with current systems?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="integration"
    ),

    # Communication and Training
    EvaluationQuery(
        query_text="How do we communicate the Code to stakeholders?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="communication"
    ),
    EvaluationQuery(
        query_text="What training does the Code require?",
        expected_document="Maturity Code & AI Strategy Governance.md",
        expected_knowledge_base="Governance Framework",
        expected_section="The MATURITY Code™",
        query_category="communication"
    ),

    # Website Contact Information
    EvaluationQuery(
        query_text="How can I reach Ivan?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="contact"
    ),
    EvaluationQuery(
        query_text="What is Ivan's email?",
        expected_document="Nav Thethi Profile.md",
        expected_knowledge_base="Nav Persona",
        expected_section=None,
        query_category="contact"
    ),
]

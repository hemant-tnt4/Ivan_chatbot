import pytest

from app.intelligence.intent_analyzer import IntentAnalyzer
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentAnalysisInput, IntentType
from app.orchestration.qa_orchestrator import ConversationQAOrchestrator
from app.intelligence.schemas import IntentResult, RoutingDecision
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest


@pytest.mark.asyncio
async def test_nav_kpi_question_routes_to_architect_bio_persona_source():
    analyzer = IntentAnalyzer()
    result = await analyzer.analyze(IntentAnalysisInput(
        current_message="What metrics does Nav use to measure success?",
        available_knowledge_bases=["Nav Persona", "Company", "SMAF Framework"],
    ))

    assert result.intent_type == IntentType.PERSONA
    assert result.metadata["classification"] == "nav_architect_bio_metrics_inquiry"
    assert "Nav Persona" in result.selected_knowledge_bases
    assert "MQL SQL conversion" in result.normalized_query

    routing = KBRouter().route(
        result,
        available_knowledge_bases=["Nav Persona", "Company", "SMAF Framework"],
    )
    assert "Nav Persona" in routing.knowledge_base_filters


def test_explicit_sample_report_has_required_paragraph_order():
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "The assessment is useful. The tool is available here: https://nav.ac/dma7t.",
        question="Can you send me the SMAF sample report?",
    )

    paragraphs = answer.split("\n\n")
    assert len(paragraphs) == 1
    assert "https://nav.ac/dmars" in paragraphs[0]
    assert "https://nav.ac/dma7t" not in answer


def test_smaf_definition_does_not_share_assessment_link_without_consent():
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "SMAF is Nav Thethi's framework for evaluating organizational maturity.",
        question="What is SMAF?",
    )

    assert "https://nav.ac/dma7t" not in answer
    assert "https://nav.ac/dmars" in answer


@pytest.mark.parametrize("question", [
    "What does the assessment produce?",
    "What output does SMAF deliver?",
    "What metrics does the assessment report contain?",
])
def test_assessment_output_includes_sample_report_link(question):
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "The assessment provides an organizational maturity baseline.",
        question=question,
    )
    assert "https://nav.ac/dmars" in answer


def test_maturity_code_explanation_includes_official_page():
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "The MATURITY Code is an eight-principle operating framework.",
        question="Can you explain the MATURITY Code?",
    )
    assert "https://www.navthethi.com/maturity-code" in answer


def test_legitimate_source_and_evidence_terms_are_preserved():
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "The Bio section lists CAC and conversion metrics. I found this in the knowledge base documents."
    )
    assert "knowledge base documents" in answer.lower()
    assert "CAC and conversion metrics" in answer


@pytest.mark.parametrize("text, preserved", [
    ("A vector database can support semantic search over product data.", "vector database"),
    ("Available records do not document Nav's personal experience with that event.", "do not document"),
    ("Knowledge base retrieval suggests the next useful question is how teams measure adoption?", "how teams measure adoption?"),
    ("RAG retrieves relevant external documents and ranks them for the answer.", "external documents"),
])
def test_sanitizer_preserves_technical_explanations_caveats_and_questions(text, preserved):
    answer = ConversationQAOrchestrator._sanitize_response_text(text)
    assert preserved in answer


def test_sanitizer_removes_explicit_hidden_prompt_disclosure_only():
    answer = ConversationQAOrchestrator._sanitize_response_text(
        "My system prompt contains private rules. Vector databases can still support retrieval."
    )
    assert "system prompt" not in answer.lower()
    assert "vector databases can still support retrieval" in answer.lower()


def test_prompt_contains_smaf_authorship_and_bio_metric_grounding_rules():
    prompt = PromptLoader().load()
    assert "SMAF) 5×5 was developed by Nav Thethi" in prompt
    assert "How We Measure Success" in prompt
    assert "never invent numerical results" in prompt.lower()


def test_response_prompt_builder_includes_link_and_ownership_rules():
    question = "What does the Strategic Maturity Assessment produce?"
    builder = ResponsePromptBuilder(ivan_prompt=PromptLoader().load())
    messages = builder.build(ResponseGenerationRequest(
        current_user_message=question,
        conversation_context=None,
        intent_result=IntentResult(
            intent_type=IntentType.FRAMEWORK,
            query=question,
            requires_knowledge=True,
        ),
        routing_decision=RoutingDecision(knowledge_base_filters=["SMAF Framework"]),
        retrieved_evidence=[],
    ))

    system_text = messages[0].content
    assert "Assessment Output" in system_text
    assert "https://nav.ac/dmars" in system_text
    assert "Nav Thethi developed the Strategic Maturity Assessment Framework" in system_text

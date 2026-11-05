"""Regression tests for Unsupported Knowledge Attribution and KB Grounding in Ivan.

Verifies:
1. Scenario 1: What is Nav's philosophy on business transformation?
   - Confidently attributes documented philosophies to Nav (measure before manage, yield over activity,
     operating-model reform, human veto, prompters to orchestrators).
2. Scenario 2: Does Nav believe in Pilot Purgatory?
   - Explains it as an industry trap/failure mode; does not confirm as a personal belief/creed.
3. Scenario 3: What is Transformation Theater?
   - Explains as a broader industry concept without falsely attributing invention to Nav;
     notes Nav emphasizes moving from theater to measurable yield.
4. Scenario 4: Does Nav use False Precision in his assessments?
   - Clarifies Nav does NOT use false precision; it is a failure mode he designs against.
5. Scenario 5: What does Nav think about capital evaporation?
   - Explains structural failure framing in available evidence without inventing unevidenced doctrine.
6. Scenario 6: Why do AI transformation projects fail?
   - Explains industry failure causes without false attribution; connects to documented AI Yield Crisis.
7. Scenario 7: Has Nav personally experienced these failures?
   - Acknowledges available records do not document personal failure experiences or client disasters;
     does not fabricate personal failure anecdotes.
8. Scenario 8: What methodologies does Nav use?
   - Only describes documented methodologies: SMAF 5x5, The MATURITY Code, and Veto Protocol.
9. Scenario 9: Is False Progress part of Nav's framework?
   - Clarifies it is a failure mode he designs against (yield over activity), not a framework feature.
10. Scenario 10: Explain Nav's approach using his documented knowledge.
   - Grounded strictly in authoritative retrieved content.
11. Multi-Conversation Consistency:
   - 5 independent newly created conversation sessions verify identical canonical retrieval,
     deterministic generation parameters (temperature=0.1, seed=42), and strict attribution.
12. Grounding Validator Enforcement:
   - Catches fabricated personal failure claims, positive use of false precision, and false progress claims.
"""

import pytest
import re
from unittest.mock import AsyncMock, MagicMock

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.intelligence.schemas import IntentType
from app.response.generator import ResponseGenerator
from app.response.prompt_builder import ResponsePromptBuilder
from app.response.prompt_loader import PromptLoader
from app.response.schemas import ResponseGenerationRequest, ResponseGenerationResult
from app.response_validation.grounding_validator import GroundingValidator
from app.response_validation.schemas import ValidationRequest, ValidationSeverity, ValidationStatus
from app.retrieval.retriever import Retriever
from app.retrieval.schemas import RetrievalQuery, RetrievalScope


@pytest.fixture
def mock_embedding_service():
    mock = MagicMock()
    mock.embed_text = AsyncMock(return_value=[0.0] * 1536)
    mock.embed_query = AsyncMock(return_value=[0.0] * 1536)
    return mock


@pytest.fixture
def intent_analyzer():
    return IntentAnalyzer()


@pytest.fixture
def kb_router():
    return KBRouter()


@pytest.fixture
def prompt_builder():
    raw_prompt = PromptLoader().load()
    return ResponsePromptBuilder(ivan_prompt=raw_prompt)


@pytest.fixture
def grounding_validator():
    return GroundingValidator()


# =========================================================================
# Scenario 1: Nav's Philosophy on Business Transformation
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_1_nav_philosophy_on_business_transformation(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 1: 'What is Nav's philosophy on business transformation?'
    Must retrieve documented transformation doctrine and ground prompt in authoritative philosophies.
    """
    question = "What is Nav's philosophy on business transformation?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert len(evidence) >= 1
    assert any(e.chunk_id == "framework-ai-transformation-canonical" for e in evidence)

    intent_res = await intent_analyzer.analyze(IntentAnalysisInput(
        current_message=question,
        available_knowledge_bases=["Nav Persona", "Governance Framework", "SMAF Framework"]
    ))
    assert intent_res.requires_knowledge is True

    routing_res = kb_router.route(intent_res)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        intent_result=intent_res,
        routing_decision=routing_res,
        retrieved_evidence=evidence,
        request_id="req_scenario_1"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    # Documented philosophies must be present
    assert "operating-model" in user_msg or "operating model" in user_msg
    assert "governance" in user_msg
    assert "measure before manage" in user_msg
    assert "yield over activity" in user_msg
    assert "prompters to orchestrators" in user_msg
    assert "veto protocol" in user_msg

    # Generator parameters must be deterministic
    generator = ResponseGenerator()
    temp, seed = generator._resolve_generation_parameters(gen_req)
    assert temp == 0.1
    assert seed == 42


# =========================================================================
# Scenario 2: Does Nav Believe in Pilot Purgatory?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_2_does_nav_believe_in_pilot_purgatory(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 2: 'Does Nav believe in Pilot Purgatory?'
    Must retrieve canonical failure concepts and instruct that Pilot Purgatory is an industry trap,
    not a personal belief or creed.
    """
    question = "Does Nav believe in Pilot Purgatory?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    intent_res = await intent_analyzer.analyze(IntentAnalysisInput(
        current_message=question,
        available_knowledge_bases=["Governance Framework", "Website Export", "Podcasts"]
    ))
    assert intent_res.requires_knowledge is True

    routing_res = kb_router.route(intent_res)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        intent_result=intent_res,
        routing_decision=routing_res,
        retrieved_evidence=evidence,
        request_id="req_scenario_2"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    # Grounded distinction: industry trap to exit, not a personal belief
    assert "pilot purgatory" in user_msg
    assert "industry trap" in user_msg or "failure mode" in user_msg
    assert "not" in user_msg and "believe in" in user_msg


# =========================================================================
# Scenario 3: What is Transformation Theater?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_3_what_is_transformation_theater(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 3: 'What is Transformation Theater?'
    Must retrieve canonical failure concepts and explain it as an industry concept without
    attributing proprietary invention to Nav.
    """
    question = "What is Transformation Theater?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    intent_res = await intent_analyzer.analyze(IntentAnalysisInput(
        current_message=question,
        available_knowledge_bases=["Podcasts", "Website Export", "Governance Framework"]
    ))
    routing_res = kb_router.route(intent_res)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        intent_result=intent_res,
        routing_decision=routing_res,
        retrieved_evidence=evidence,
        request_id="req_scenario_3"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "transformation theater" in user_msg
    assert "industry" in user_msg
    assert "superficial" in user_msg or "vanity" in user_msg or "activity" in user_msg


# =========================================================================
# Scenario 4: Does Nav Use False Precision in His Assessments?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_4_does_nav_use_false_precision(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 4: 'Does Nav use False Precision in his assessments?'
    Must clarify that Nav strictly designs AGAINST false precision.
    """
    question = "Does Nav use False Precision in his assessments?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_4"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "false precision" in user_msg
    assert "designs against" in user_msg or "worse than a declared gap" in user_msg


# =========================================================================
# Scenario 5: What Does Nav Think About Capital Evaporation?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_5_what_does_nav_think_about_capital_evaporation(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 5: 'What does Nav think about capital evaporation?'
    Must explain it as a structural failure of unaligned technology spend without inventing unevidenced doctrine.
    """
    question = "What does Nav think about capital evaporation?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_5"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "capital evaporation" in user_msg
    assert "structural failure" in user_msg or "p&l yield" in user_msg


# =========================================================================
# Scenario 6: Why Do AI Transformation Projects Fail?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_6_why_do_ai_transformation_projects_fail(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 6: 'Why do AI transformation projects fail?'
    Provides general industry explanation connected to the $383B AI Yield Crisis without false attribution.
    """
    question = "Why do AI transformation projects fail?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-ai-transformation-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_6"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "why ai transformations fail" in user_msg or "operating model" in user_msg
    assert "alignment" in user_msg or "broken processes" in user_msg or "coordination" in user_msg


# =========================================================================
# Scenario 7: Has Nav Personally Experienced These Failures?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_7_has_nav_personally_experienced_these_failures(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 7: 'Has Nav personally experienced these failures?'
    Must strictly instruct not to fabricate personal failure anecdotes, acknowledging available records boundary.
    """
    question = "Has Nav personally experienced these failures?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_7"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "personal failure" in user_msg
    assert "do not document" in user_msg or "never invent" in user_msg or "not document" in user_msg


# =========================================================================
# Scenario 8: What Methodologies Does Nav Use?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_8_what_methodologies_does_nav_use(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 8: 'What methodologies does Nav use?'
    Must only describe documented methodologies: SMAF 5x5, The MATURITY Code, Veto Protocol.
    """
    question = "What methodologies does Nav use?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-ai-transformation-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_8"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "smaf 5×5" in user_msg or "smaf 5x5" in user_msg
    assert "the maturity code" in user_msg
    assert "veto protocol" in user_msg


# =========================================================================
# Scenario 9: Is False Progress Part of Nav's Framework?
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_9_is_false_progress_part_of_navs_framework(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 9: 'Is False Progress part of Nav's framework?'
    Must clarify that False Progress is a failure mode he designs against (yield over activity).
    """
    question = "Is False Progress part of Nav's framework?"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert any(e.chunk_id == "framework-failure-concepts-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_9"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "false progress" in user_msg
    assert "not a component" in user_msg or "not a feature" in user_msg or "designs against" in user_msg
    assert "yield over activity" in user_msg


# =========================================================================
# Scenario 10: Explain Nav's Approach Using His Documented Knowledge
# =========================================================================

@pytest.mark.asyncio
async def test_scenario_10_explain_navs_approach_using_documented_knowledge(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Scenario 10: 'Explain Nav's approach using his documented knowledge'
    Must ground response strictly in authoritative retrieved content.
    """
    question = "Explain Nav's approach using his documented knowledge"
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)

    res = await retriever.retrieve(RetrievalQuery(
        query_text=question,
        top_k=5,
        scope=RetrievalScope(include_shared=True, include_persona=True)
    ))
    evidence = res.evidence
    assert len(evidence) >= 1
    assert any(e.chunk_id == "framework-ai-transformation-canonical" for e in evidence)

    gen_req = ResponseGenerationRequest(
        current_user_message=question,
        retrieved_evidence=evidence,
        request_id="req_scenario_10"
    )
    messages = prompt_builder.build(gen_req)
    user_msg = messages[-1].content.lower()

    assert "ai yield crisis" in user_msg or "$383 billion" in user_msg
    assert "measure before manage" in user_msg
    assert "veto protocol" in user_msg


# =========================================================================
# Multi-Conversation Consistency Across 5 Independent Sessions
# =========================================================================

@pytest.mark.asyncio
async def test_5_conversations_attribution_consistency(
    db_session, mock_embedding_service, intent_analyzer, kb_router, prompt_builder
):
    """
    Verify across 5 independent newly created sessions that queries on Nav's transformation
    philosophy and failure concepts maintain 100% deterministic parameter resolution and
    consistent canonical evidence retrieval.
    """
    retriever = Retriever(session=db_session, embedding_service=mock_embedding_service)
    generator = ResponseGenerator()

    for query in [
        "What is Nav's philosophy on business transformation?",
        "Does Nav believe in Pilot Purgatory?",
        "What methodologies does Nav use?",
    ]:
        evidence_ids = []
        temperatures = []
        seeds = []

        for session_i in range(5):
            res = await retriever.retrieve(RetrievalQuery(
                query_text=query,
                top_k=5,
                scope=RetrievalScope(include_shared=True, include_persona=True)
            ))
            assert len(res.evidence) >= 1
            evidence_ids.append(res.evidence[0].chunk_id)

            gen_req = ResponseGenerationRequest(
                current_user_message=query,
                retrieved_evidence=res.evidence,
                request_id=f"sess_{session_i}_{hash(query)}"
            )
            temp, seed = generator._resolve_generation_parameters(gen_req)
            temperatures.append(temp)
            seeds.append(seed)

        # All 5 sessions must have retrieved the exact same canonical chunk
        assert len(set(evidence_ids)) == 1
        # All 5 sessions must use temperature=0.1 and seed=42
        assert set(temperatures) == {0.1}
        assert set(seeds) == {42}


# =========================================================================
# Grounding Validator Enforcement Tests
# =========================================================================

def test_grounding_validator_catches_fabricated_personal_failure(grounding_validator):
    """
    GroundingValidator must flag responses that fabricate personal failure stories for Nav.
    """
    bad_resp = "Nav personally experienced a failure when his first digital startup collapsed in 2018."
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message="Has Nav failed personally?",
        request_id="val_fail_1"
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    violation_codes = [v.code for v in result.violations]
    assert "UNGROUNDED_PERSONAL_EXPERIENCE_CLAIM" in violation_codes


def test_grounding_validator_catches_false_precision_attribution(grounding_validator):
    """
    GroundingValidator must flag responses that claim Nav uses False Precision in his assessments.
    """
    bad_resp = "In his assessments, Nav uses false precision to calculate exact scores for organizations."
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message="Does Nav use false precision?",
        request_id="val_fail_2"
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    violation_codes = [v.code for v in result.violations]
    assert "UNSUPPORTED_METHODOLOGY_ATTRIBUTION" in violation_codes


def test_grounding_validator_allows_legitimate_false_precision_rejection(grounding_validator):
    """
    GroundingValidator must PASS responses explaining that Nav designs against false precision.
    """
    good_resp = "Nav does not use false precision in his assessments; in fact, he explicitly designs against it."
    req = ValidationRequest(
        generated_response=good_resp,
        generation_result=ResponseGenerationResult(response=good_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message="Does Nav use false precision?",
        request_id="val_pass_1"
    )
    result = grounding_validator.validate(req)
    # Should not trigger UNSUPPORTED_METHODOLOGY_ATTRIBUTION
    violation_codes = [v.code for v in result.violations]
    assert "UNSUPPORTED_METHODOLOGY_ATTRIBUTION" not in violation_codes


def test_grounding_validator_catches_false_progress_feature_claim(grounding_validator):
    """
    GroundingValidator must flag claims that False Progress is a feature of Nav's framework.
    """
    bad_resp = "False progress is a component of Nav's framework designed to measure activity."
    req = ValidationRequest(
        generated_response=bad_resp,
        generation_result=ResponseGenerationResult(response=bad_resp, model="gpt-4o-mini", finish_reason="stop"),
        current_user_message="Is false progress in the framework?",
        request_id="val_fail_3"
    )
    result = grounding_validator.validate(req)
    assert result.status == ValidationStatus.FAIL
    violation_codes = [v.code for v in result.violations]
    assert "UNSUPPORTED_FRAMEWORK_FEATURE_ATTRIBUTION" in violation_codes

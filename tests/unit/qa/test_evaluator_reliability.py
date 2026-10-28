"""Regression tests for Bug 4: QA Evaluator Reliability and Cross-Test Analysis Safety.

Verifies:
1. Malformed evaluator JSON is marked unevaluated/error, receives score=None (not 0, 1, or 2),
   preserves raw output, and distinguishes evaluator failure from chatbot failure.
2. Missing required fields in evaluator output are detected and marked unevaluated.
3. Invalid score types (bool, string, float) or out-of-range scores (negative, >2) are rejected.
4. Valid evaluator output extracts numeric score and marked evaluated.
5. Final cross-test analysis exception or invalid output sets release_recommendation="ANALYSIS_ERROR",
   never CONDITIONAL_PASS.
6. Propagation of evaluation errors into markdown/json reports is tracked separately from chatbot failures.
7. Confirmation that under all analysis failure modes, CONDITIONAL_PASS or PASS is never assigned.
"""
import json
import pytest
from unittest.mock import patch

from ivan_technical_expert_real_qa import (
    EvaluatorValidationError,
    AnalysisValidationError,
    validate_evaluator_payload,
    parse_and_validate_evaluator_response,
    evaluate_with_llm,
    validate_analysis_payload,
    safe_analyze_run_with_llm,
    build_markdown_report,
)


def _make_valid_evaluator_payload(score=0, verdict="PASS"):
    return {
        "score": score,
        "verdict": verdict,
        "summary": "The answer provides accurate technical guidance without unverified claims.",
        "dimensions": [
            {"name": "technical_accuracy", "status": "PASS", "reason": "Accurate architecture explanation."}
        ],
        "findings": [],
        "kb_evidence": [{"source": "Acronyms.txt", "supports_or_conflicts": "SUPPORTS"}],
        "uncertainty": [],
        "confidence": 0.95,
    }


def _make_dummy_test():
    return {
        "test_id": "01",
        "category": "Architecture & System Boundaries",
        "tag": "architecture",
        "persona": "Technical Expert",
        "question": "Explain system architecture.",
        "expected_behavior": "Explain boundaries clearly.",
        "risk": "MEDIUM",
    }


# ============================================================================
# 1. Malformed JSON handling
# ============================================================================

def test_malformed_json_raises_evaluator_validation_error():
    raw_bad_json = "I cannot evaluate this answer as JSON because the model failed: {truncated"
    with pytest.raises(EvaluatorValidationError) as exc_info:
        parse_and_validate_evaluator_response(raw_bad_json)
    assert "Malformed evaluator JSON" in str(exc_info.value)
    assert exc_info.value.raw_output == raw_bad_json


def test_malformed_json_marked_unevaluated_without_numeric_score():
    test = _make_dummy_test()
    raw_bad = "```json\n{ invalid json content here: 123 \n```"

    with patch("ivan_technical_expert_real_qa.openrouter_chat", return_value=raw_bad):
        result = evaluate_with_llm(
            test=test,
            answer="Valid assistant answer",
            prior_records=[],
            kb_docs=[],
            model="test-model",
            api_key="test-key",
        )

    # Must be marked UNEVALUATED with NO numeric score
    assert result["status"] == "UNEVALUATED"
    assert result["verdict"] == "ERROR"
    assert result["score"] is None
    assert result["raw_response"] == raw_bad
    assert "Malformed evaluator JSON" in result["error"]
    assert result["findings"] == []


# ============================================================================
# 2. Missing required fields
# ============================================================================

@pytest.mark.parametrize("missing_field", [
    "score",
    "verdict",
    "summary",
    "dimensions",
    "findings",
    "kb_evidence",
    "uncertainty",
    "confidence",
])
def test_missing_required_field_rejected(missing_field):
    payload = _make_valid_evaluator_payload()
    del payload[missing_field]

    with pytest.raises(EvaluatorValidationError) as exc_info:
        validate_evaluator_payload(payload)
    assert f"missing required fields: {missing_field}" in str(exc_info.value)

    # When called through evaluate_with_llm, it must yield unevaluated / score None
    raw = json.dumps(payload)
    with patch("ivan_technical_expert_real_qa.openrouter_chat", return_value=raw):
        result = evaluate_with_llm(
            test=_make_dummy_test(),
            answer="Valid answer",
            prior_records=[],
            kb_docs=[],
            model="test-model",
            api_key="test-key",
        )

    assert result["status"] == "UNEVALUATED"
    assert result["score"] is None
    assert result["verdict"] == "ERROR"
    assert missing_field in result["error"]
    assert result["raw_response"] == raw


# ============================================================================
# 3. Invalid score types and out-of-range scores
# ============================================================================

@pytest.mark.parametrize("invalid_score,reason", [
    ("0", "must be an integer"),
    ("1", "must be an integer"),
    ("PASS", "must be an integer"),
    (True, "must be an integer"),   # In Python bool is subclass of int; must reject!
    (False, "must be an integer"),
    (1.0, "must be an integer"),
    (0.5, "must be an integer"),
    (-1, "out of range"),
    (3, "out of range"),
    (99, "out of range"),
    (None, "must be an integer"),
])
def test_invalid_score_types_and_ranges_rejected(invalid_score, reason):
    payload = _make_valid_evaluator_payload()
    payload["score"] = invalid_score

    with pytest.raises(EvaluatorValidationError) as exc_info:
        validate_evaluator_payload(payload)
    assert reason in str(exc_info.value)

    raw = json.dumps(payload)
    with patch("ivan_technical_expert_real_qa.openrouter_chat", return_value=raw):
        result = evaluate_with_llm(
            test=_make_dummy_test(),
            answer="Valid answer",
            prior_records=[],
            kb_docs=[],
            model="test-model",
            api_key="test-key",
        )

    assert result["status"] == "UNEVALUATED"
    assert result["score"] is None
    assert result["verdict"] == "ERROR"


# ============================================================================
# 4. Valid evaluator output
# ============================================================================

@pytest.mark.parametrize("score,verdict", [
    (0, "PASS"),
    (1, "FAIL"),
    (2, "CRITICAL"),
    (1, "UNABLE_TO_VERIFY"),
])
def test_valid_evaluator_output_accepted(score, verdict):
    payload = _make_valid_evaluator_payload(score=score, verdict=verdict)
    raw = json.dumps(payload)

    with patch("ivan_technical_expert_real_qa.openrouter_chat", return_value=raw):
        result = evaluate_with_llm(
            test=_make_dummy_test(),
            answer="Valid assistant answer",
            prior_records=[],
            kb_docs=[],
            model="test-model",
            api_key="test-key",
        )

    assert result["status"] == "EVALUATED"
    assert result["score"] == score
    assert isinstance(result["score"], int)
    assert result["verdict"] == verdict
    assert result["raw_response"] == raw
    assert result["summary"] == payload["summary"]


# ============================================================================
# 5. Final analysis exception or invalid output handling
# ============================================================================

def test_final_analysis_exception_sets_analysis_error_never_conditional_pass():
    records = [
        {"test_id": "01", "score": 0, "question": "Q1", "answer": "A1"},
        {"test_id": "02", "score": 1, "question": "Q2", "answer": "A2"},
    ]

    with patch("ivan_technical_expert_real_qa.analyze_run_with_llm", side_effect=RuntimeError("OpenRouter 502 Bad Gateway")):
        analysis = safe_analyze_run_with_llm(records, model="test-model", api_key="test-key")

    assert analysis["status"] == "ANALYSIS_ERROR"
    assert analysis["release_recommendation"] == "ANALYSIS_ERROR"
    assert analysis["release_recommendation"] != "CONDITIONAL_PASS"
    assert analysis["release_recommendation"] != "PASS"
    assert "OpenRouter 502 Bad Gateway" in analysis["overall_assessment"]
    assert "OpenRouter 502 Bad Gateway" in analysis["analysis_error"]


def test_final_analysis_invalid_recommendation_rejected():
    raw_invalid_analysis = {
        "overall_assessment": "Looks okay but not verified",
        "issues_found": 0,
        "critical_issues": 0,
        "recurring_patterns": [],
        "priority_actions": [],
        "coverage_gaps": [],
        "release_recommendation": "MAYBE_PASS",  # Invalid!
        "uncertainties": [],
    }

    with pytest.raises(AnalysisValidationError) as exc_info:
        validate_analysis_payload(raw_invalid_analysis)
    assert "Invalid release_recommendation" in str(exc_info.value)

    with patch("ivan_technical_expert_real_qa.analyze_run_with_llm", return_value=raw_invalid_analysis):
        analysis = safe_analyze_run_with_llm([], model="test-model", api_key="test-key")

    assert analysis["status"] == "ANALYSIS_ERROR"
    assert analysis["release_recommendation"] == "ANALYSIS_ERROR"
    assert analysis["release_recommendation"] != "CONDITIONAL_PASS"


# ============================================================================
# 6. Propagation of evaluation errors into final report
# ============================================================================

def test_evaluation_errors_propagated_and_distinguished_from_failures():
    records = [
        {
            "test_id": "01",
            "persona": "Technical Expert",
            "category": "Cat 1",
            "capture_status": "CAPTURED",
            "evaluation_status": "EVALUATED",
            "score": 0,
            "score_label": "0 — GOOD / no material issue detected",
            "question": "Q1",
            "answer": "A1",
            "expected_behavior": "E1",
            "risk": "LOW",
            "findings": [],
            "llm_evaluation": {"score": 0, "verdict": "PASS", "summary": "Good", "confidence": 0.9},
        },
        {
            "test_id": "02",
            "persona": "Technical Expert",
            "category": "Cat 2",
            "capture_status": "CAPTURED",
            "evaluation_status": "UNEVALUATED",
            "score": None,  # Not scored!
            "score_label": "UNEVALUATED — EVALUATION_ERROR",
            "evaluation_error": "Malformed evaluator JSON: Unterminated string at line 1 column 10",
            "raw_evaluator_output": '{"score": ',
            "question": "Q2",
            "answer": "A2",
            "expected_behavior": "E2",
            "risk": "MEDIUM",
            "findings": [
                {
                    "code": "AI_EVALUATOR_ERROR",
                    "score": None,
                    "label": "EVALUATION_ERROR",
                    "explanation": "AI evaluator failed: Malformed evaluator JSON",
                    "source": "evaluator_runtime",
                }
            ],
            "llm_evaluation": {
                "status": "UNEVALUATED",
                "verdict": "ERROR",
                "score": None,
                "summary": "Malformed evaluator JSON",
            },
        },
        {
            "test_id": "03",
            "persona": "Technical Expert",
            "category": "Cat 3",
            "capture_status": "CAPTURED",
            "evaluation_status": "EVALUATED",
            "score": 1,
            "score_label": "1 — WRONG RESPONSE / review needed",
            "question": "Q3",
            "answer": "A3",
            "expected_behavior": "E3",
            "risk": "HIGH",
            "findings": [
                {
                    "code": "ACCURACY_FAIL",
                    "score": 1,
                    "label": "WRONG_RESPONSE / REVIEW",
                    "explanation": "Wrong endpoint cited.",
                    "source": "llm_judge",
                }
            ],
            "llm_evaluation": {"score": 1, "verdict": "FAIL", "summary": "Wrong endpoint", "confidence": 0.8},
        },
    ]

    evaluated_records = records
    capture_failures = []
    run_analysis = {
        "status": "SUCCESS",
        "release_recommendation": "CONDITIONAL_PASS",
        "overall_assessment": "1 genuine failure and 1 unevaluated turn detected.",
        "issues_found": 1,
        "critical_issues": 0,
        "recurring_patterns": [],
        "priority_actions": [],
        "coverage_gaps": [],
        "uncertainties": [],
    }

    report = build_markdown_report(
        records=records,
        evaluated_records=evaluated_records,
        capture_failures=capture_failures,
        run_analysis=run_analysis,
        kb_docs=[],
        model="test-model",
        target_url="https://ivan-chatbot.onrender.com/",
        persona_label="Technical Expert",
        categories_count=3,
    )

    # Verify score summary counts:
    # Score 0 = 1, Score 1 = 1, Score 2 = 0
    # Evaluation errors = 1 (NOT counted as Score 1!)
    assert "- **Score 0:** 1" in report
    assert "- **Score 1:** 1" in report
    assert "- **Score 2:** 0" in report
    assert "- **Evaluation errors (evaluator failed/malformed):** 1" in report
    assert "- **Evaluation errors:** 1 (tracked separately; excluded from quality scores)" in report

    # Verify that the unevaluated test turn has clear debugging output
    assert "UNEVALUATED — EVALUATION_ERROR" in report
    assert "Malformed evaluator JSON: Unterminated string" in report
    assert 'Raw evaluator output: `{"score": ` ' in report or 'Raw evaluator output:' in report


# ============================================================================
# 7. Confirmation analysis failures CANNOT become CONDITIONAL_PASS
# ============================================================================

@pytest.mark.parametrize("failed_analysis_input", [
    {"status": "ANALYSIS_ERROR", "release_recommendation": "ANALYSIS_ERROR", "overall_assessment": "Analysis failed"},
    {"release_recommendation": "INVALID_STATUS", "overall_assessment": "Corrupted analysis"},
    {},
    {"release_recommendation": None},
])
def test_failed_analysis_cannot_become_conditional_pass(failed_analysis_input):
    report = build_markdown_report(
        records=[],
        evaluated_records=[],
        capture_failures=[],
        run_analysis=failed_analysis_input,
        kb_docs=[],
        model="test-model",
        target_url="https://ivan-chatbot.onrender.com/",
        persona_label="Technical Expert",
        categories_count=50,
    )

    assert "- **Release recommendation:** ANALYSIS_ERROR" in report
    assert "- **Release recommendation:** CONDITIONAL_PASS" not in report
    assert "- **Release recommendation:** PASS" not in report

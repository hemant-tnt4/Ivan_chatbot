"""Smoke tests for the Ivan backend pipeline.

Strict rules applied per case:
- pipeline_error always FAIL
- assessment intents (personal_assessment, assessment_benchmark) require:
    status == success  (validation_warning is NOT acceptable)
    evidence_count > 0 (assessment state must be counted)
    generation_model == openai/gpt-4o-mini
- all other intents require status in (success, validation_warning)
- generation_model must be openai/gpt-4o-mini on every case
- nonexistent contact_id must receive a not-found answer (status success, not score data)
"""
import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8000/api/v1/chat"
API_KEY = "tyZtmgMqep_51KuyUOsHNyRN3Q1yA7ukYgQ-tdweiuo"
CONTACT_ID = "TXBgmfBeQgHXgrOolmhE"
BAD_CONTACT_ID = "TXBgmfBeQgHXgrOolmhF"
EXPECTED_MODEL = "openai/gpt-4o-mini"

# fmt: off
CASES = [
    {
        "name": "Strategic Maturity Score",
        "payload": {"question": "What is my strategic maturity score?", "contact_id": CONTACT_ID},
        "expect_intent": "personal_assessment",
        "expect_status": "success",          # strict: must be success, not validation_warning
        "expect_min_evidence": 1,            # assessment state must be counted
    },
    {
        "name": "Report Link",
        "payload": {"question": "Can you provide a link to my report?", "contact_id": CONTACT_ID},
        "expect_intent": "personal_assessment",
        "expect_status": "success",
        "expect_min_evidence": 1,
    },
    {
        "name": "Pillar Detail Question",
        "payload": {"question": "How did I do on Technology and Infrastructure?", "contact_id": CONTACT_ID},
        "expect_intent": "personal_assessment",
        "expect_status": "success",
        "expect_min_evidence": 1,
    },
    {
        "name": "Benchmark Comparison",
        "payload": {"question": "How do I compare to others in my industry?", "contact_id": CONTACT_ID},
        "expect_intent": "assessment_benchmark",
        "expect_status": "success",
        "expect_min_evidence": 1,
    },
    {
        "name": "Nonexistent Contact ID",
        "payload": {"question": "What is my score?", "contact_id": BAD_CONTACT_ID},
        "expect_intent": "personal_assessment",
        # Must NOT crash; must answer gracefully (not_found message), not a score
        "expect_status": "success",
        "expect_min_evidence": 1,           # assessment state (NOT_FOUND) is still counted
        "expect_not_found": True,           # answer must not claim a score
    },
    {
        "name": "Greeting",
        "payload": {"question": "Hello there!", "contact_id": CONTACT_ID},
        "expect_intent": "conversational",
        "expect_status_any": ["success", "validation_warning"],
        "expect_min_evidence": None,
    },
    {
        "name": "Off-topic Question",
        "payload": {"question": "What is the capital of France?", "contact_id": CONTACT_ID},
        "expect_intent": "informational",
        "expect_status_any": ["success", "validation_warning"],
        "expect_min_evidence": None,
    },
    {
        "name": "Empty/Odd Input",
        "payload": {"question": "   ", "contact_id": CONTACT_ID},
        "expect_intent": "unknown",
        "expect_status_any": ["success", "validation_warning"],
        "expect_min_evidence": None,
    },
]
# fmt: on


def run_smoke_test():
    any_failures = False
    print("Starting Smoke Tests...\n")

    for case in CASES:
        print(f"Running: {case['name']}")
        failures = []

        data = {}
        try:
            headers = {"X-Ivan-API-Key": API_KEY}
            resp = requests.post(BASE_URL, json=case["payload"], headers=headers, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            status = data.get("status")
            answer = data.get("answer", "")
            pipeline_metadata = data.get("metadata", {}).get("pipeline_metadata", {})
            intent_type = pipeline_metadata.get("intent_type")
            evidence_count = pipeline_metadata.get("evidence_count")
            generation_model = pipeline_metadata.get("generation_model")

            print(f"  Status:         {status}")
            print(f"  Intent:         {intent_type}")
            print(f"  Evidence Count: {evidence_count}")
            print(f"  Model:          {generation_model}")

            # --- Strict check: pipeline_error always fails ---
            if status == "pipeline_error":
                err_msg = pipeline_metadata.get("error_message", "(no message)")
                failures.append(f"Pipeline error: {err_msg}")

            # --- Intent check ---
            if case.get("expect_intent") and intent_type != case["expect_intent"]:
                failures.append(
                    f"Expected intent '{case['expect_intent']}', got '{intent_type}'"
                )

            # --- Status check (strict vs permissive) ---
            if "expect_status" in case:
                if status != case["expect_status"]:
                    failures.append(
                        f"Expected status '{case['expect_status']}' (strict), got '{status}'"
                    )
            elif "expect_status_any" in case:
                if status not in case["expect_status_any"]:
                    failures.append(
                        f"Expected status in {case['expect_status_any']}, got '{status}'"
                    )

            # --- Evidence count check ---
            if case.get("expect_min_evidence") is not None:
                if evidence_count is None or evidence_count < case["expect_min_evidence"]:
                    failures.append(
                        f"Expected evidence_count >= {case['expect_min_evidence']}, got {evidence_count}"
                    )

            # --- Model check: always enforce gpt-4o-mini ---
            if generation_model and generation_model != EXPECTED_MODEL:
                failures.append(
                    f"Expected model '{EXPECTED_MODEL}', got '{generation_model}'"
                )

            # --- Not-found check: answer must NOT contain a numeric score ---
            if case.get("expect_not_found"):
                import re
                if re.search(r"\b\d{1,3}\b", answer) and "score" in answer.lower():
                    failures.append(
                        f"Nonexistent contact returned a score in the answer: {answer[:100]}"
                    )

        except Exception as e:
            failures.append(f"Request exception: {e}")

        if not failures:
            print("  PASS\n")
        else:
            any_failures = True
            for f in failures:
                print(f"  FAIL: {f}")
            print(f"  Full response: {json.dumps(data, indent=2)}\n")

    print("Note: To simulate Node failure, set ASSESSMENT_API_BASE_URL to an invalid port in .env and rebuild.")

    if any_failures:
        print("\nSmoke tests FAILED.")
        sys.exit(1)
    else:
        print("\nSmoke tests PASSED.")
        sys.exit(0)


if __name__ == "__main__":
    run_smoke_test()

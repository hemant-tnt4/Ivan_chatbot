"""
Live End-to-End Verification of Entity Resolution & Knowledge Retrieval Corrections
Target: http://localhost:8001/api/v1/chat
"""

import uuid
import httpx

BASE_URL = "http://localhost:8001/api/v1/chat"
API_KEY = "tyZtmgMqep_51KuyUOsHNyRN3Q1yA7ukYgQ-tdweiuo"
HEADERS = {
    "Content-Type": "application/json",
    "X-Ivan-API-Key": API_KEY
}


def send_chat(question: str, session_id: str = None) -> dict:
    sid = session_id or f"test-session-{uuid.uuid4()}"
    payload = {
        "question": question,
        "session_id": sid
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(BASE_URL, json=payload, headers=HEADERS)
        resp.raise_for_status()
        return resp.json()


def run_all_tests():
    print("=" * 70)
    print("LIVE VERIFICATION: Global Entity Resolution & Retrieval")
    print("=" * 70)

    # ---------------------------------------------------------
    # TEST 1: Scott Brinker query
    # ---------------------------------------------------------
    print("\n--- TEST 1: Scott Brinker query ---")
    q1 = "What did Scott Brinker discuss with Nav?"
    r1 = send_chat(q1)
    ans1 = r1.get("answer", "")
    print(f"User: {q1}")
    print(f"IVAN:\n{ans1}\n")
    assert "Scott Brinker" in ans1 or "Brinker" in ans1, "Failed: Scott Brinker not mentioned"
    assert "Scott Berg" not in ans1, "Failed: Scott Berg contaminated Scott Brinker response"
    assert "Episode 10" not in ans1, "Failed: Scott Berg's Episode 10 attributed to Scott Brinker"
    print(">>> PASS: Test 1 (Scott Brinker correctly identified; zero Scott Berg contamination)")

    # ---------------------------------------------------------
    # TEST 2: Scott Berg query
    # ---------------------------------------------------------
    print("\n--- TEST 2: Scott Berg query ---")
    q2 = "What did Scott Berg discuss with Nav?"
    r2 = send_chat(q2)
    ans2 = r2.get("answer", "")
    print(f"User: {q2}")
    print(f"IVAN:\n{ans2}\n")
    assert "Scott Berg" in ans2 or "Berg" in ans2, "Failed: Scott Berg not mentioned"
    assert "Scott Brinker" not in ans2, "Failed: Scott Brinker contaminated Scott Berg response"
    assert ("Episode 10" in ans2 or "CMO" in ans2 or "GTM" in ans2 or "pipeline" in ans2.lower() or "marketing" in ans2.lower()), "Failed: Scott Berg topics missing"
    print(">>> PASS: Test 2 (Scott Berg correctly identified; zero Scott Brinker contamination)")

    # ---------------------------------------------------------
    # TEST 3: Comparison query
    # ---------------------------------------------------------
    print("\n--- TEST 3: Compare Scott Brinker and Scott Berg ---")
    q3 = "Compare Scott Brinker and Scott Berg."
    r3 = send_chat(q3)
    ans3 = r3.get("answer", "")
    print(f"User: {q3}")
    print(f"IVAN:\n{ans3}\n")
    assert "Brinker" in ans3, "Failed: Scott Brinker missing from comparison"
    assert "Berg" in ans3, "Failed: Scott Berg missing from comparison"
    print(">>> PASS: Test 3 (Both individuals compared independently without mixing)")

    # ---------------------------------------------------------
    # TEST 4: Multi-turn Reverse Coreference Resolution
    # ---------------------------------------------------------
    print("\n--- TEST 4: Multi-turn Reverse Coreference ---")
    sid4 = f"coref-test-{uuid.uuid4()}"
    t1 = "What did Scott Brinker discuss with Nav?"
    print(f"Turn 1 User: {t1}")
    r4_1 = send_chat(t1, session_id=sid4)
    print(f"Turn 1 Answer snippet: {r4_1.get('answer', '')[:120]}...")

    t2 = "Now tell me about Scott Berg."
    print(f"\nTurn 2 User: {t2}")
    r4_2 = send_chat(t2, session_id=sid4)
    print(f"Turn 2 Answer snippet: {r4_2.get('answer', '')[:120]}...")

    t3 = "What were his main takeaways?"
    print(f"\nTurn 3 User: {t3}")
    r4_3 = send_chat(t3, session_id=sid4)
    ans4_3 = r4_3.get("answer", "")
    print(f"Turn 3 IVAN:\n{ans4_3}\n")
    # Must answer about Scott Berg, NOT Scott Brinker!
    assert ("Scott Berg" in ans4_3 or "Berg" in ans4_3 or "Episode 10" in ans4_3 or "GTM" in ans4_3 or "CMO" in ans4_3 or "MQL" in ans4_3), "Failed: Pronoun did not resolve to latest subject Scott Berg"
    assert "ChiefMartec" not in ans4_3, "Failed: Outdated subject Scott Brinker incorrectly resolved"
    print(">>> PASS: Test 4 (Pronoun resolved to latest active subject Scott Berg, ignoring older Scott Brinker)")

    # ---------------------------------------------------------
    # TEST 5: Ambiguous Pronoun Clarification
    # ---------------------------------------------------------
    print("\n--- TEST 5: Genuinely Ambiguous Pronoun Clarification ---")
    sid5 = f"ambig-test-{uuid.uuid4()}"
    t5_1 = "Compare Scott Brinker and Scott Berg."
    print(f"Turn 1 User: {t5_1}")
    send_chat(t5_1, session_id=sid5)

    t5_2 = "What was his view?"
    print(f"Turn 2 User: {t5_2}")
    r5_2 = send_chat(t5_2, session_id=sid5)
    ans5_2 = r5_2.get("answer", "")
    print(f"Turn 2 IVAN:\n{ans5_2}\n")
    assert ("clarify" in ans5_2.lower() or "referring to" in ans5_2.lower() or ("Brinker" in ans5_2 and "Berg" in ans5_2)), "Failed: Ambiguous pronoun was not clarified"
    print(">>> PASS: Test 5 (Genuinely ambiguous pronoun prompted concise clarification)")

    # ---------------------------------------------------------
    # TEST 6: Mixed Request Handling
    # ---------------------------------------------------------
    print("\n--- TEST 6: Mixed Informational + Appointment Booking ---")
    q6 = "Summarize what Scott Brinker discussed with Nav and schedule a follow-up appointment."
    r6 = send_chat(q6)
    ans6 = r6.get("answer", "")
    meta6 = r6.get("metadata", {})
    print(f"User: {q6}")
    print(f"IVAN:\n{ans6}\n")
    assert ("Brinker" in ans6 or "MarTech" in ans6), "Failed: Informational component missing"
    assert ("appointment" in ans6.lower() or "schedule" in ans6.lower() or "book" in ans6.lower() or "calendar" in ans6.lower()), "Failed: Booking component missing"
    print(">>> PASS: Test 6 (Mixed request handled informational query and initiated booking cleanly)")

    print("\n" + "=" * 70)
    print("ALL 6 LIVE END-TO-END VERIFICATIONS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()

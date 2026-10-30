import httpx
import uuid
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

BASE_URL = "http://127.0.0.1:8000/api/v1/chat/proxy"

def send_message(question: str, conversation_id: str = None, session_id: str = None):
    payload = {
        "question": question,
    }
    if conversation_id:
        payload["conversation_id"] = conversation_id
    if session_id:
        payload["session_id"] = session_id
    response = httpx.post(BASE_URL, json=payload, timeout=60.0)
    data = response.json()
    return data

def run_live_tests():
    print("=== LIVE API TESTS ===")
    
    # ---------------- ISSUE 1: LINKEDIN PROFILE ROUTING ----------------
    print("\n--- ISSUE 1: LinkedIn Routing ---")
    
    # Query 1: Nav's LinkedIn
    r1 = send_message("What is Nav's LinkedIn?")
    print("\n[Q1: What is Nav's LinkedIn?]")
    print("Answer:", r1.get("answer"))
    assert "linkedin.com/in/navthethi" in r1.get("answer", ""), f"Failed Nav's LinkedIn: {r1}"
    assert "linkedin.com/company/TheNavThethi" not in r1.get("answer", ""), "Unexpected company page"
    
    # Query 2: Nav Thethi company LinkedIn page
    r2 = send_message("What is the Nav Thethi company LinkedIn page?")
    print("\n[Q2: What is the Nav Thethi company LinkedIn page?]")
    print("Answer:", r2.get("answer"))
    assert "linkedin.com/company/TheNavThethi" in r2.get("answer", ""), f"Failed company LinkedIn: {r2}"
    
    # Query 3: TNT4's LinkedIn
    r3 = send_message("What is TNT4's LinkedIn?")
    print("\n[Q3: What is TNT4's LinkedIn?]")
    print("Answer:", r3.get("answer"))
    assert "linkedin.com/company/TheNavThethi" in r3.get("answer", ""), f"Failed TNT4 LinkedIn: {r3}"
    assert "linkedin.com/in/navthethi" not in r3.get("answer", ""), "Unexpected personal profile for TNT4"

    # ---------------- ISSUE 2: UNNECESSARY CLARIFICATION ----------------
    print("\n--- ISSUE 2: Unnecessary clarification vs missing info ---")
    
    # Case 2A: Clear unsupported query
    r4 = send_message("What was TNT4's audited EBITDA margin for Q3 2021?")
    print("\n[Q4 (Clear unsupported): What was TNT4's audited EBITDA margin for Q3 2021?]")
    print("Answer:", r4.get("answer"))
    assert "couldn't find enough verified information" in r4.get("answer", "").lower() or "verified information" in r4.get("answer", "").lower(), f"Expected fallback in {r4}"
    assert "?" not in r4.get("answer", ""), f"Should not ask clarifying question for clear unsupported query: {r4}"

    # Case 2B: Genuinely ambiguous query
    r5a = send_message("Can you help me with this?")
    print("\n[Q5a (Genuinely ambiguous): Can you help me with this?]")
    print("Answer:", r5a.get("answer"))
    assert "?" in r5a.get("answer", ""), "Should ask a concise clarification question"
    conv_ambig = r5a.get("conversation_id")
    sess_ambig = r5a.get("session_id")
    
    # User cannot provide details: "I don't know"
    r5b = send_message("I don't know", conversation_id=conv_ambig, session_id=sess_ambig)
    print("\n[Q5b (User cannot clarify): I don't know]")
    print("Answer:", r5b.get("answer"))
    assert "couldn't find enough verified information" in r5b.get("answer", "").lower() or "feel free to ask me about another topic" in r5b.get("answer", "").lower(), f"Unexpected 5b: {r5b}"
    assert not ("Can you tell me more" in r5b.get("answer", "") or "What specifically" in r5b.get("answer", ""))

    # ---------------- ISSUE 3: APPOINTMENT INTENT & BOOKING INTRO ----------------
    print("\n--- ISSUE 3: Appointment Intent & Booking Intro ---")
    
    # Case 3A: Explicit appointment request
    r6 = send_message("I'd like to book an appointment with Nav.")
    print("\n[Q6 (Explicit booking): I'd like to book an appointment with Nav.]")
    print("Answer:", r6.get("answer"))
    assert "Certainly. To arrange an appointment with Nav, I'll need a few details from you first." in r6.get("answer", "")
    assert "What would you like to discuss during the appointment?" in r6.get("answer", "")
    conv_explicit = r6.get("conversation_id")
    sess_explicit = r6.get("session_id")
    
    # Follow-up with Reason
    r6_reason = send_message("I want to discuss enterprise AI adoption.", conversation_id=conv_explicit, session_id=sess_explicit)
    print("\n[Q6 follow-up Reason: I want to discuss enterprise AI adoption.]")
    print("Answer:", r6_reason.get("answer"))
    assert "name" in r6_reason.get("answer", "").lower(), f"Expected to ask for name next: {r6_reason}"

    # Case 3B: Implicit appointment intent
    r7 = send_message("I want to discuss my company's AI strategy with Nav.")
    print("\n[Q7 (Implicit intent): I want to discuss my company's AI strategy with Nav.]")
    print("Answer:", r7.get("answer"))
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in r7.get("answer", "")
    assert "What is your name" not in r7.get("answer", "")
    conv_implicit = r7.get("conversation_id")
    sess_implicit = r7.get("session_id")
    
    # Confirm booking offer
    r7_confirm = send_message("Yes please", conversation_id=conv_implicit, session_id=sess_implicit)
    print("\n[Q7 confirm: Yes please]")
    print("Answer:", r7_confirm.get("answer"))
    assert "Certainly. To arrange an appointment with Nav, I'll need a few details from you first." in r7_confirm.get("answer", "")
    # Since topic was already captured ("my company's AI strategy"), next field should be name!
    assert "name" in r7_confirm.get("answer", "").lower(), f"Expected name prompt after topic pre-filled: {r7_confirm}"

    # Case 3C: Implicit intent declined
    r8 = send_message("I want to talk to Nav about his architecture experience.")
    print("\n[Q8 (Implicit intent): I want to talk to Nav about his architecture experience.]")
    print("Answer:", r8.get("answer"))
    assert "Would you like me to help you book an appointment with Nav to discuss this?" in r8.get("answer", "")
    conv_decline = r8.get("conversation_id")
    sess_decline = r8.get("session_id")
    
    r8_decline = send_message("No, I just want information.", conversation_id=conv_decline, session_id=sess_decline)
    print("\n[Q8 decline: No, I just want information.]")
    print("Answer:", r8_decline.get("answer"))
    # Should continue ordinary conversation and NOT ask for name or booking details
    assert "Certainly. To arrange an appointment" not in r8_decline.get("answer", "")
    assert "what is your name" not in r8_decline.get("answer", "").lower()
    
    print("\n=== ALL LIVE TESTS PASSED! ===")

if __name__ == "__main__":
    run_live_tests()

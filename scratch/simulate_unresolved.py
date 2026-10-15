import re
from app.conversation.schemas import ConversationContext, Message, MessageRole
from app.intelligence.schemas import IntentResult, IntentType

def simulate_unresolved_state():
    unresolved_state = {}
    
    turns = [
        # (turn_num, role, text, is_vague, evidence_count, intent_meta)
        (1, "user", "We are already late in Q4, we have to show the AI implementation to the board on a large scale. How can you help?", False, 3, {}),
        (2, "assistant", "To tailor this for your board presentation, which business outcome will they judge most heavily—operational cost reduction, revenue growth, or risk governance?", False, 0, {}),
        (3, "user", "Leads through AI automation. Mainly marketing.", False, 2, {"user_contribution": True}),
        (4, "assistant", "For marketing lead automation under a tight Q4 deadline, focus on measuring qualified leads that convert to pipeline rather than raw lead volume. A 30-day yield plan can benchmark your baseline conversion, align marketing and sales handoffs, and deliver an auditable progress report for the board.", False, 0, {}),
        (5, "user", "What is SMA?", False, 3, {}),
        (6, "assistant", "The Strategic Maturity Assessment Framework (SMAF) 5x5 is a diagnostic model created by Nav Thethi and TNT4 that evaluates organizational maturity across five capability pillars and five stages from Awareness to Transformation.", False, 0, {}),
        (7, "user", "How exactly can Nav help?", False, 0, {"classification": "consulting_engagement_inquiry"}),
    ]
    
    # Let's inspect qa_orchestrator.py logic for updating unresolved_topic_state:
    for t_num, role, question, is_vague, ev_count, meta in turns:
        if role != "user":
            continue
        print(f"\n--- Turn {t_num}: '{question}' ---")
        
        is_off_topic = False
        is_user_contribution = bool(meta.get("user_contribution"))
        is_kb_meta = False
        
        if is_off_topic or is_user_contribution:
            unresolved_state = {}
        elif is_vague and not unresolved_state.get("clarification_requested"):
            unresolved_state = {
                "topic": question,
                "stage": "clarification_requested",
                "clarification_requested": True,
                "turn": t_num
            }
        elif unresolved_state.get("clarification_requested"):
            if ev_count > 0:
                unresolved_state = {}
            else:
                unresolved_state = {
                    "topic": question,
                    "stage": "unsupported_suggested",
                    "clarification_requested": False,
                    "unsupported_acknowledged": True,
                    "turn": t_num
                }
        elif unresolved_state.get("unsupported_acknowledged"):
            if question.lower().strip() == str(unresolved_state.get("topic", "")).lower().strip():
                pass
            else:
                unresolved_state = {}
        elif not is_vague and not is_kb_meta and not is_off_topic:
            if ev_count > 0:
                unresolved_state = {}
                
        print("Updated unresolved_state:", unresolved_state)

simulate_unresolved_state()

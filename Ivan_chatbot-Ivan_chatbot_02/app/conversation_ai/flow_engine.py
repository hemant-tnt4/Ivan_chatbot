"""
Conversation Flow Builder and Conditional Logic Engine for Conversation AI.
"""

from typing import Dict, Optional, Any
from app.conversation_ai.schemas import (
    ConversationFlow,
    FlowStep,
    FlowStepType,
    LeadProfile
)
from app.core.logging import logger


class FlowEngine:
    """Executes dynamic graph-based conversation flows with conditional branching."""

    def __init__(self):
        self._flows: Dict[str, ConversationFlow] = {}
        self._lead_steps: Dict[str, str] = {}  # lead_id -> current_step_id
        self._initialize_default_flow()

    def _initialize_default_flow(self):
        """Initializes canonical GHL Sales & Booking Flow."""
        steps = {
            "step_greeting": FlowStep(
                step_id="step_greeting",
                step_type=FlowStepType.GREETING,
                name="Warm Executive Welcome",
                prompt_instruction=(
                    "Greet the customer warmly in Ivan's executive tone. "
                    "Ask what brings them in today or how their enterprise is approaching AI maturity."
                ),
                next_step_id="step_qualification"
            ),
            "step_qualification": FlowStep(
                step_id="step_qualification",
                step_type=FlowStepType.QUALIFICATION,
                name="BANT Lead Qualification",
                prompt_instruction=(
                    "Gently inquire about their company size, core digital transformation challenge, "
                    "and budget/timeline considerations so we can tailor the right framework."
                ),
                required_fields=["budget", "timeline"],
                next_step_id="step_faq",
                conditions=[
                    {
                        "field": "qualification_score",
                        "operator": ">=",
                        "value": 60,
                        "next_step_id": "step_booking"
                    }
                ]
            ),
            "step_faq": FlowStep(
                step_id="step_faq",
                step_type=FlowStepType.FAQ,
                name="AI Strategy & Knowledge FAQ",
                prompt_instruction=(
                    "Answer any strategic questions using our knowledge base (SMAF 5x5, Governance, etc.). "
                    "Conclude by offering a strategic discovery session if they want deeper guidance."
                ),
                next_step_id="step_booking"
            ),
            "step_booking": FlowStep(
                step_id="step_booking",
                step_type=FlowStepType.BOOKING,
                name="Calendar Discovery Call Booking",
                prompt_instruction=(
                    "Suggest booking a 30-minute AI Strategy Discovery Session. "
                    "Present 2 convenient upcoming time slots (e.g., tomorrow at 10 AM or 2 PM UTC)."
                ),
                next_step_id="step_follow_up"
            ),
            "step_follow_up": FlowStep(
                step_id="step_follow_up",
                step_type=FlowStepType.FOLLOW_UP,
                name="Confirmation & Next Steps",
                prompt_instruction=(
                    "Confirm their booking details, express excitement for the upcoming session, "
                    "and invite any preparation materials or questions beforehand."
                ),
                next_step_id=None
            )
        }

        default_flow = ConversationFlow(
            flow_id="default_sales_flow",
            name="Executive Strategy & Booking Flow",
            description="Guides prospects from greeting through BANT qualification and calendar booking",
            initial_step_id="step_greeting",
            steps=steps
        )

        self._flows[default_flow.flow_id] = default_flow

    def get_current_step(self, lead_id: str, flow_id: str = "default_sales_flow") -> FlowStep:
        """Determines the current active flow step for a given lead."""
        flow = self._flows.get(flow_id, self._flows["default_sales_flow"])
        step_id = self._lead_steps.get(lead_id, flow.initial_step_id)
        return flow.steps.get(step_id, flow.steps[flow.initial_step_id])

    def evaluate_transition(
        self,
        lead_id: str,
        lead: LeadProfile,
        flow_id: str = "default_sales_flow"
    ) -> FlowStep:
        """
        Evaluates conditional branching logic and transitions lead to the next step
        based on qualification score, collected fields, and flow rules.
        """
        flow = self._flows.get(flow_id, self._flows["default_sales_flow"])
        current_step = self.get_current_step(lead_id, flow_id)

        next_step_id = current_step.next_step_id

        # Check conditional branching rules
        for condition in current_step.conditions:
            field_name = condition.get("field")
            op = condition.get("operator", "==")
            target_val = condition.get("value")
            branch_step = condition.get("next_step_id")

            actual_val = getattr(lead, field_name, None)
            if actual_val is None:
                actual_val = lead.custom_fields.get(field_name)

            if self._check_condition(actual_val, op, target_val):
                next_step_id = branch_step
                logger.info(f"Conditional branch taken for lead {lead_id}: {field_name} {op} {target_val} -> {branch_step}")
                break

        if next_step_id and next_step_id in flow.steps:
            self._lead_steps[lead_id] = next_step_id
            return flow.steps[next_step_id]

        return current_step

    def set_step(self, lead_id: str, step_id: str):
        """Manually sets the flow step for a lead."""
        self._lead_steps[lead_id] = step_id

    def _check_condition(self, actual: Any, operator: str, expected: Any) -> bool:
        """Evaluates a single condition expression."""
        if actual is None:
            return False
        try:
            if operator == "==":
                return actual == expected
            elif operator == "!=":
                return actual != expected
            elif operator == ">=":
                return float(actual) >= float(expected)
            elif operator == "<=":
                return float(actual) <= float(expected)
            elif operator == ">":
                return float(actual) > float(expected)
            elif operator == "<":
                return float(actual) < float(expected)
            elif operator == "in":
                return actual in expected
        except Exception:
            return False
        return False

    def list_flows(self) -> Dict[str, ConversationFlow]:
        """Returns all configured flows."""
        return self._flows


# Global singleton
flow_engine = FlowEngine()

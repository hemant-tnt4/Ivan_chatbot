from typing import Optional, Dict, Any
from app.assessment.client import AssessmentAPIClient
from app.assessment.exceptions import AssessmentNotFoundError, AssessmentError
from app.response.schemas import AssessmentState, ActionState
from app.core.logging import logger


def _mask(contact_id: str) -> str:
    """Return a masked contact ID safe for logging."""
    if not contact_id or len(contact_id) <= 8:
        return "*****"
    return contact_id[:4] + "****" + contact_id[-4:]


class AssessmentService:
    """Service to integrate external Assessment data into internal state."""

    def __init__(self, client: Optional[AssessmentAPIClient] = None):
        self.client = client or AssessmentAPIClient()

    async def get_assessment_state(self, contact_id: str) -> AssessmentState:
        """Fetches the report for a contact and maps it to AssessmentState."""
        try:
            response = await self.client.get_report_context(contact_id)
            if not response.success or not response.report:
                return AssessmentState(status=ActionState.NOT_AVAILABLE)
            
            report = response.report
            pillar_scores = {p.pillar: p.average_score for p in report.pillar_summaries}
            
            # Map into the expected external state format
            state = AssessmentState(
                status=ActionState.CONFIRMED,
                assessment_started=True,
                assessment_completed=True,
                report_available=True,
                maturity_score=int(report.maturity_score) if str(report.maturity_score).isdigit() else None,
                maturity_stage=report.maturity_stage,
                pdf_link=report.pdf_link,
                pillar_scores=pillar_scores,
                metadata={
                    "company_context": report.company_context.model_dump() if report.company_context else None,
                    "summary": report.summary,
                    "pdf_link": report.pdf_link,
                    "key_insights": [insight.model_dump() for insight in report.keyInsights] if report.keyInsights else [],
                    "cross_pillar_insights": [insight.model_dump() for insight in report.cross_pillar_insights] if report.cross_pillar_insights else [],
                    "veto_protocol_summary": report.veto_protocol_summary,
                    "recommended_programs": report.recommended_programs.model_dump() if report.recommended_programs else None
                }
            )
            
            if report.veto_protocol:
                state.veto_protocol_score = report.veto_protocol.score
                state.veto_weakest_factor = report.veto_protocol.weakest_factor
                state.veto_strongest_factor = report.veto_protocol.strongest_factor
                
            return state

        except AssessmentNotFoundError:
            logger.info(f"Assessment report not found for contact_id: {_mask(contact_id)}")
            return AssessmentState(status=ActionState.NOT_FOUND)
        except AssessmentError as e:
            logger.exception(f"Error fetching assessment state for {_mask(contact_id)}: {type(e).__name__} - {e.message}")
            return AssessmentState(status=ActionState.NOT_AVAILABLE)

    async def get_benchmark_state(self, company_size: Optional[str], company_industry: Optional[str]) -> Optional[Dict[str, Any]]:
        """Fetches benchmark stats to be included in external state metadata."""
        try:
            response = await self.client.get_aggregate_stats(company_size, company_industry)
            if not response.success or not response.benchmark:
                return None
                
            return response.benchmark.model_dump()
        except AssessmentError as e:
            logger.error(f"Error fetching benchmark state: {e.message}")
            return None

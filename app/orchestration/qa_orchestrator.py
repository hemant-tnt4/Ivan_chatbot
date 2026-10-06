"""Conversation QA Orchestrator for Phase 10."""

from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.retrieval.retriever import Retriever
from app.retrieval.embeddings import get_embedding_service
from app.context.assembler import ContextAssembler
from app.response.generator import ResponseGenerator
from app.response.schemas import ResponseGenerationRequest, ExternalState, AssessmentState, ActionState
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.conversation.service import ConversationContextService
from app.conversation.schemas import MessageRole
from app.assessment.service import AssessmentService
from app.orchestration.schemas import (
    QARequest,
    QAResponse,
    QAStatus,
    QAPipelineMetadata
)
from app.core.logging import logger
from app.core.exceptions import AIEngineException


class QAOrchestrationError(AIEngineException):
    """Raised when QA orchestration fails."""
    pass


class ConversationQAOrchestrator:
    """
    Orchestrates the complete question-answering pipeline.

    Pipeline:
    1. Receive user question
    2. Load conversation context (if conversation_id provided)
    3. Intent analysis (Phase 7)
    4. KB routing (Phase 7)
    5. Knowledge retrieval (Phase 3)
    6. Context assembly (Phase 5)
    7. Ivan response generation (Phase 8)
    8. Response validation (Phase 9)
    9. Return final answer

    Responsibilities:
    - Coordinate existing Phase 1-9 components
    - Execute pipeline in correct order
    - Handle errors appropriately
    - Return structured QA response

    Does NOT:
    - Implement duplicate retrieval/routing/validation logic
    - Call OpenRouter directly
    - Access PostgreSQL directly
    - Execute GHL actions
    - Automatically regenerate on validation failure
    """

    def __init__(
        self,
        session: AsyncSession,
        intent_analyzer: Optional[IntentAnalyzer] = None,
        kb_router: Optional[KBRouter] = None,
        retriever: Optional[Retriever] = None,
        context_assembler: Optional[ContextAssembler] = None,
        response_generator: Optional[ResponseGenerator] = None,
        validation_orchestrator: Optional[ResponseValidationOrchestrator] = None,
        conversation_service: Optional[ConversationContextService] = None,
        assessment_service: Optional[AssessmentService] = None
    ):
        """
        Initialize the QA orchestrator with all required components.

        Args:
            session: Database session for retrieval and conversation services
            intent_analyzer: Optional custom IntentAnalyzer
            kb_router: Optional custom KBRouter
            retriever: Optional custom Retriever
            context_assembler: Optional custom ContextAssembler
            response_generator: Optional custom ResponseGenerator
            validation_orchestrator: Optional custom ResponseValidationOrchestrator
            conversation_service: Optional custom ConversationContextService
            assessment_service: Optional custom AssessmentService
        """
        self.session = session

        # Initialize or use provided components
        self.intent_analyzer = intent_analyzer or IntentAnalyzer()
        self.kb_router = kb_router or KBRouter()

        # Retriever requires embedding service
        embedding_service = get_embedding_service()
        self.retriever = retriever or Retriever(session, embedding_service)

        self.context_assembler = context_assembler or ContextAssembler()
        self.response_generator = response_generator or ResponseGenerator()
        self.validation_orchestrator = validation_orchestrator or ResponseValidationOrchestrator()
        self.conversation_service = conversation_service or ConversationContextService(session)
        self.assessment_service = assessment_service or AssessmentService()

        logger.info("ConversationQAOrchestrator initialized")

    async def answer(self, request: QARequest) -> QAResponse:
        """
        Answer a user question through the complete pipeline.

        Args:
            request: QA request with question and optional conversation_id

        Returns:
            QAResponse with answer and orchestration metadata

        Raises:
            QAOrchestrationError: If pipeline fails critically
        """
        request_id = request.request_id or self._generate_request_id()
        logger.info(f"QA Orchestrator: Starting answer for request_id={request_id}, question={request.question[:50]}...")

        pipeline_metadata = QAPipelineMetadata()

        try:
            # Stage 1: Load conversation context (if conversation_id provided)
            # contact_id is passed so the service can enforce conversation ownership.
            conversation_context = await self._load_conversation_context(
                request.conversation_id,
                request.contact_id
            )

            # Stage 2: Intent analysis
            logger.info(f"Stage: Intent analysis for request_id={request_id}")
            intent_result = await self._analyze_intent(
                request.question,
                conversation_context
            )
            # (b) Propagate intent_type and intent_failed/intent_error into metadata
            pipeline_metadata.intent_type = intent_result.intent_type.value
            if intent_result.metadata.get("intent_failed"):
                pipeline_metadata.error_stage = "intent_analysis"
                pipeline_metadata.error_message = intent_result.metadata.get("intent_error")

            # Stage 3: KB routing
            logger.info(f"Stage: KB routing for request_id={request_id}")
            routing_decision = self.kb_router.route(intent_result)
            pipeline_metadata.routing_decision = {
                "knowledge_bases": routing_decision.knowledge_bases,
                "source_types": routing_decision.source_types,
                "persona_id": routing_decision.persona_id,
                "confidence": routing_decision.confidence
            }

            # Stage 3.5: Handle Assessment State
            # (a) Fetch assessment data and build ExternalState for assessment intents
            external_state = None
            if intent_result.intent_type.value in ("personal_assessment", "assessment_benchmark"):
                logger.info(f"Stage: Handling assessment state for request_id={request_id}")

                contact_id = request.contact_id
                if not contact_id and conversation_context:
                    contact_id = conversation_context.contact_id

                if not contact_id:
                    # Missing contact_id -> LLM should know it's not available
                    external_state = ExternalState(
                        assessment=AssessmentState(status=ActionState.NOT_AVAILABLE)
                    )
                else:
                    assessment_state = await self.assessment_service.get_assessment_state(contact_id)

                    # Log the state to trace what we fetched, masking contact_id
                    def mask_contact(cid: str) -> str:
                        if not cid or len(cid) <= 8:
                            return "****"
                        return f"{cid[:4]}****{cid[-4:]}"
                        
                    masked_cid = mask_contact(contact_id)
                    has_score = assessment_state.maturity_score is not None
                    has_link = bool(assessment_state.pdf_link)
                    logger.info(
                        f"Assessment state for {masked_cid}: status={assessment_state.status.value}, "
                        f"has_score={has_score}, has_link={has_link}"
                    )

                    if intent_result.intent_type.value == "assessment_benchmark" and assessment_state.metadata:
                        company_context = assessment_state.metadata.get("company_context")
                        if company_context:
                            company_size = company_context.get("size")
                            company_industry = company_context.get("industry")
                            benchmark_state = await self.assessment_service.get_benchmark_state(
                                company_size, company_industry
                            )
                            if benchmark_state:
                                assessment_state.metadata["benchmark"] = benchmark_state

                    external_state = ExternalState(assessment=assessment_state)

            # Stage 4: Retrieval
            logger.info(f"Stage: Retrieval for request_id={request_id}")
            retrieval_result = await self._retrieve(
                request.question,
                routing_decision
            )
            # (a) Count assessment state as evidence ONLY if a report is actually found with a score
            assessment_evidence = 0
            if external_state and external_state.assessment:
                is_found = external_state.assessment.status.value == "confirmed"
                has_score = external_state.assessment.maturity_score is not None
                if is_found and has_score:
                    assessment_evidence = 1
                    
            pipeline_metadata.evidence_count = len(retrieval_result.evidence) + assessment_evidence

            # Stage 5: Context assembly
            logger.info(f"Stage: Context assembly for request_id={request_id}")
            assembled_context = self.context_assembler.assemble(
                conversation_context=conversation_context,
                retrieved_evidence=retrieval_result.evidence,
                current_user_message=request.question
            )

            # Stage 6: Ivan response generation
            logger.info(f"Stage: Response generation for request_id={request_id}")
            generation_result = await self._generate_response(
                request.question,
                intent_result,
                routing_decision,
                retrieval_result.evidence,
                conversation_context,
                external_state
            )
            pipeline_metadata.generation_model = generation_result.model
            pipeline_metadata.generation_tokens = generation_result.total_tokens

            # Stage 7: Response validation
            logger.info(f"Stage: Response validation for request_id={request_id}")
            validation_result = await self._validate_response(
                generation_result,
                request.question,
                intent_result,
                routing_decision,
                retrieval_result.evidence,
                conversation_context,
                external_state
            )
            pipeline_metadata.validation_summary = {
                "status": validation_result.status.value,
                "violations": len(validation_result.violations),
                "warnings": len(validation_result.warnings)
            }

            # Stage 8: Persist conversation (if conversation_id provided)
            if request.conversation_id:
                await self._persist_conversation(
                    request.conversation_id,
                    request.question,
                    generation_result.response
                )

            # Stage 9: Build final response
            return self._build_qa_response(
                generation_result.response,
                validation_result,
                request.conversation_id,
                request_id,
                pipeline_metadata
            )

        except Exception as e:
            # (c) Use logger.exception so the full traceback is visible in logs
            logger.exception(f"QA Orchestrator error for request_id={request_id}: {e}")
            pipeline_metadata.error_stage = pipeline_metadata.error_stage or "pipeline"
            pipeline_metadata.error_message = str(e)
            # (d) intent_type is set before most failure points; keep whatever was parsed
            return QAResponse(
                answer="I apologize, but I encountered an error processing your question. Please try again.",
                status=QAStatus.PIPELINE_ERROR,
                request_id=request_id,
                conversation_id=request.conversation_id,
                metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
            )

    async def _load_conversation_context(
        self,
        conversation_id: Optional[str],
        request_contact_id: Optional[str] = None,
    ):
        """Load conversation context if conversation_id is provided.

        Security: when both conversation_id AND contact_id are supplied we
        verify that the conversation belongs to that contact_id.  A mismatch
        is treated as an access-control violation — the context is NOT loaded
        and the pipeline continues without conversation history (safe-fail).
        """
        if not conversation_id:
            return None

        try:
            context = await self.conversation_service.get_conversation_context(conversation_id)

            # --- Ownership check (IDOR guard) ---
            if context and request_contact_id and context.contact_id:
                if context.contact_id != request_contact_id:
                    logger.warning(
                        f"Conversation ownership mismatch: conversation_id={conversation_id} "
                        f"belongs to a different contact_id than the one in the request. "
                        f"Refusing to load conversation context."
                    )
                    return None

            logger.info(f"Loaded conversation context for conversation_id={conversation_id}")
            return context
        except Exception as e:
            logger.warning(f"Failed to load conversation context: {e}")
            return None

    async def _analyze_intent(self, question: str, conversation_context):
        """Perform intent analysis using Phase 7 IntentAnalyzer."""
        # Build input for intent analyzer
        recent_context = None
        if conversation_context and conversation_context.recent_messages:
            recent_context = [
                {
                    "role": msg.role.value,
                    "content": msg.content
                }
                for msg in conversation_context.recent_messages[-3:]  # Last 3 messages
            ]

        summary = None
        if conversation_context and conversation_context.summary:
            summary = conversation_context.summary.summary_text

        input_data = IntentAnalysisInput(
            current_message=question,
            recent_context=recent_context,
            conversation_summary=summary,
            persona_id="nav"
        )

        return await self.intent_analyzer.analyze(input_data)

    async def _retrieve(self, question: str, routing_decision):
        """Perform retrieval using Phase 3 Retriever."""
        retrieval_query = self.kb_router.to_retrieval_query(
            routing_decision,
            question,
            top_k=5
        )
        return await self.retriever.retrieve(retrieval_query)

    async def _generate_response(
        self,
        question: str,
        intent_result,
        routing_decision,
        retrieved_evidence,
        conversation_context,
        external_state: Optional[ExternalState] = None
    ):
        """Generate response using Phase 8 ResponseGenerator."""
        generation_request = ResponseGenerationRequest(
            current_user_message=question,
            conversation_context=conversation_context,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=external_state
        )
        return await self.response_generator.generate(generation_request)

    async def _validate_response(
        self,
        generation_result,
        question: str,
        intent_result,
        routing_decision,
        retrieved_evidence,
        conversation_context,
        external_state: Optional[ExternalState] = None
    ):
        """Validate response using Phase 9 ResponseValidationOrchestrator."""
        validation_request = ValidationRequest(
            generated_response=generation_result.response,
            generation_result=generation_result,
            current_user_message=question,
            conversation_context=conversation_context,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=external_state
        )
        return self.validation_orchestrator.validate(validation_request)

    async def _persist_conversation(
        self,
        conversation_id: str,
        user_message: str,
        assistant_response: str
    ):
        """Persist user and assistant messages to conversation."""
        try:
            # Append user message
            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.USER,
                content=user_message
            )

            # Append assistant response
            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.ASSISTANT,
                content=assistant_response
            )

            logger.info(f"Persisted conversation for conversation_id={conversation_id}")
        except Exception as e:
            logger.warning(f"Failed to persist conversation: {e}")
            # Don't fail the entire pipeline if persistence fails

    def _build_qa_response(
        self,
        answer: str,
        validation_result,
        conversation_id: Optional[str],
        request_id: str,
        pipeline_metadata: QAPipelineMetadata
    ) -> QAResponse:
        """Build the final QA response based on validation result."""
        if validation_result.status == ValidationStatus.PASS:
            status = QAStatus.SUCCESS
            final_answer = answer
        elif validation_result.status == ValidationStatus.WARNING:
            status = QAStatus.VALIDATION_WARNING
            final_answer = answer
        else:
            status = QAStatus.VALIDATION_FAILED
            # Return controlled failure message instead of generated answer
            final_answer = "I apologize, but I'm unable to provide a response that meets my quality standards at this time."

        return QAResponse(
            answer=final_answer,
            status=status,
            conversation_id=conversation_id,
            validation_status=validation_result.status,
            request_id=request_id,
            metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
        )

    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        import uuid
        return str(uuid.uuid4())

"""Conversation QA Orchestrator for Phase 10."""

from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession

from app.intelligence.intent_analyzer import IntentAnalyzer, IntentAnalysisInput
from app.intelligence.kb_router import KBRouter
from app.retrieval.retriever import Retriever
from app.retrieval.embeddings import get_embedding_service
from app.context.assembler import ContextAssembler
from app.response.generator import ResponseGenerator
from app.response.schemas import ResponseGenerationRequest, ExternalState
from app.response_validation.orchestrator import ResponseValidationOrchestrator
from app.response_validation.schemas import ValidationRequest, ValidationStatus
from app.conversation.service import ConversationContextService
from app.conversation.guest_sessions import (
    ConversationAccessError,
    GuestSession,
    GuestSessionService
)
from app.conversation.user_memory import UserMemoryService
from app.db.repositories.documents import DocumentRepository
from app.conversation.schemas import MessageRole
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
<<<<<<< Updated upstream
        conversation_service: Optional[ConversationContextService] = None
=======
        conversation_service: Optional[ConversationContextService] = None,
        guest_session_service: Optional[GuestSessionService] = None,
        user_memory_service: Optional[UserMemoryService] = None,
        assessment_service: Optional[AssessmentService] = None
>>>>>>> Stashed changes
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
<<<<<<< Updated upstream
=======
        self.guest_session_service = guest_session_service or GuestSessionService(session)
        self.user_memory_service = user_memory_service or UserMemoryService(session)
        self.assessment_service = assessment_service or AssessmentService()
>>>>>>> Stashed changes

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
        guest_session: Optional[GuestSession] = None

        try:
<<<<<<< Updated upstream
            # Stage 1: Load conversation context (if conversation_id provided)
            conversation_context = await self._load_conversation_context(
                request.conversation_id
=======
            # Stage 1: Resolve the opaque guest token before accessing memory.
            guest_session = await self.guest_session_service.resolve(request.session_id)
            conversation_context = await self._load_conversation_context(
                request.conversation_id,
                request.contact_id,
                guest_session,
                session_id_was_supplied=request.session_id is not None
            )
            conversation_id = conversation_context.conversation_id
            user_memory = await self.user_memory_service.remember_from_message(
                guest_session.token_hash,
                request.question,
                user_id=conversation_context.user_id
>>>>>>> Stashed changes
            )

            # Stage 2: Intent analysis
            logger.info(f"Stage: Intent analysis for request_id={request_id}")
            available_knowledge_bases = await DocumentRepository(
                self.session
            ).list_knowledge_bases()
            intent_result = await self._analyze_intent(
                request.question,
                conversation_context,
                available_knowledge_bases
            )
            pipeline_metadata.intent_type = intent_result.intent_type.value

            # Stage 3: KB routing
            logger.info(f"Stage: KB routing for request_id={request_id}")
            routing_decision = self.kb_router.route(
                intent_result,
                available_knowledge_bases=available_knowledge_bases
            )
            pipeline_metadata.routing_decision = {
                "knowledge_bases": routing_decision.knowledge_bases,
                "knowledge_base_filters": routing_decision.knowledge_base_filters,
                "dynamic_selection_used": routing_decision.metadata.get(
                    "dynamic_selection_used", False
                ),
                "source_types": routing_decision.source_types,
                "persona_id": routing_decision.persona_id,
                "confidence": routing_decision.confidence
            }

            # Stage 4: Retrieval
            logger.info(f"Stage: Retrieval for request_id={request_id}")
            retrieval_result = await self._retrieve(
                request.question,
                routing_decision
            )
<<<<<<< Updated upstream
            pipeline_metadata.evidence_count = len(retrieval_result.evidence)
=======
            pipeline_metadata.retrieval_metadata = retrieval_result.retrieval_metadata
            # (a) Count assessment state as evidence ONLY if a report is actually found with a score
            assessment_evidence = 0
            if external_state and external_state.assessment:
                is_found = external_state.assessment.status.value == "confirmed"
                has_score = external_state.assessment.maturity_score is not None
                if is_found and has_score:
                    assessment_evidence = 1
                    
            pipeline_metadata.evidence_count = len(retrieval_result.evidence) + assessment_evidence
>>>>>>> Stashed changes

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
<<<<<<< Updated upstream
                conversation_context
=======
                conversation_context,
                external_state,
                user_memory
>>>>>>> Stashed changes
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
                conversation_context
            )
            pipeline_metadata.validation_summary = {
                "status": validation_result.status.value,
                "violations": len(validation_result.violations),
                "warnings": len(validation_result.warnings)
            }

            # Stage 8: Build and persist the exact answer returned to the user.
            qa_response = self._build_qa_response(
                generation_result.response,
                validation_result,
                conversation_id,
                guest_session.session_id,
                request_id,
                pipeline_metadata
            )
            await self._persist_conversation(
                conversation_id,
                request.question,
                qa_response.answer
            )

            # Stage 9: Return the response after conversation persistence commits.
            return qa_response

        except ConversationAccessError:
            raise
        except Exception as e:
            logger.error(f"QA Orchestrator error for request_id={request_id}: {e}")
            pipeline_metadata.error_stage = "pipeline"
            pipeline_metadata.error_message = str(e)
            
            return QAResponse(
                answer="I apologize, but I encountered an error processing your question. Please try again.",
                status=QAStatus.PIPELINE_ERROR,
                request_id=request_id,
                conversation_id=request.conversation_id,
                session_id=guest_session.session_id if guest_session else None,
                metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
            )

    async def _load_conversation_context(
        self,
<<<<<<< Updated upstream
        conversation_id: Optional[str]
    ):
        """Load conversation context if conversation_id is provided."""
        if not conversation_id:
            return None

        try:
            context = await self.conversation_service.get_conversation_context(conversation_id)
            logger.info(f"Loaded conversation context for conversation_id={conversation_id}")
            return context
        except Exception as e:
            logger.warning(f"Failed to load conversation context: {e}")
            return None

    async def _analyze_intent(self, question: str, conversation_context):
=======
        conversation_id: Optional[str],
        request_contact_id: Optional[str] = None,
        guest_session: Optional[GuestSession] = None,
        session_id_was_supplied: bool = False,
    ):
        """Load a conversation only after enforcing its guest-session ownership."""
        if guest_session is None:
            raise RuntimeError("Guest session must be resolved before loading context")

        if conversation_id:
            try:
                context = await self.conversation_service.get_conversation_context(conversation_id)
            except (ValueError, TypeError):
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise
            if context is None:
                if session_id_was_supplied:
                    raise ConversationAccessError(guest_session.session_id)
                raise ValueError(f"Conversation {conversation_id} not found")
            if (
                session_id_was_supplied
                and context.owner_session_hash is not None
                and context.owner_session_hash != guest_session.token_hash
            ):
                raise ConversationAccessError(guest_session.session_id)
        else:
            context = await self.conversation_service.get_or_create_conversation_context(
                session_id=guest_session.token_hash,
                contact_id=request_contact_id,
                owner_session_hash=guest_session.token_hash
            )

        if request_contact_id and context.contact_id and context.contact_id != request_contact_id:
            raise PermissionError(
                f"Conversation {context.conversation_id} belongs to a different contact"
            )

        logger.info(
            f"Loaded conversation context for conversation_id={context.conversation_id} "
            f"with {len(context.recent_messages)} recent messages"
        )
        return context

    async def _analyze_intent(
        self,
        question: str,
        conversation_context,
        available_knowledge_bases: Optional[list[str]] = None
    ):
>>>>>>> Stashed changes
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
            persona_id="nav",
            available_knowledge_bases=available_knowledge_bases or []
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
<<<<<<< Updated upstream
        conversation_context
=======
        conversation_context,
        external_state: Optional[ExternalState] = None,
        user_memory: Optional[dict] = None
>>>>>>> Stashed changes
    ):
        """Generate response using Phase 8 ResponseGenerator."""
        generation_request = ResponseGenerationRequest(
            current_user_message=question,
            conversation_context=conversation_context,
            user_memory=user_memory,
            intent_result=intent_result,
            routing_decision=routing_decision,
            retrieved_evidence=retrieved_evidence,
            external_state=None  # No external state for basic QA
        )
        return await self.response_generator.generate(generation_request)

    async def _validate_response(
        self,
        generation_result,
        question: str,
        intent_result,
        routing_decision,
        retrieved_evidence,
        conversation_context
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
            external_state=None
        )
        return self.validation_orchestrator.validate(validation_request)

    async def _persist_conversation(
        self,
        conversation_id: str,
        user_message: str,
        assistant_response: str
    ):
        """Persist a complete turn atomically before returning success."""
        try:
            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.USER,
                content=user_message
            )

            await self.conversation_service.append_message(
                conversation_id=conversation_id,
                role=MessageRole.ASSISTANT,
                content=assistant_response
            )

            await self.session.commit()
            logger.info(f"Persisted conversation for conversation_id={conversation_id}")
        except Exception as e:
            await self.session.rollback()
            logger.exception(f"Failed to persist conversation {conversation_id}: {e}")
            raise

    def _build_qa_response(
        self,
        answer: str,
        validation_result,
        conversation_id: Optional[str],
        session_id: Optional[str],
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
            session_id=session_id,
            validation_status=validation_result.status,
            request_id=request_id,
            metadata={"pipeline_metadata": pipeline_metadata.model_dump()}
        )

    def _generate_request_id(self) -> str:
        """Generate a unique request ID."""
        import uuid
        return str(uuid.uuid4())

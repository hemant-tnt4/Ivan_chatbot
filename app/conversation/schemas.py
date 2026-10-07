from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class MessageRole(str, Enum):
    """Message role types."""
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    """Message representation."""
    id: str
    conversation_id: str
    role: MessageRole
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class ConversationSummary(BaseModel):
    """Conversation summary representation."""
    summary_text: Optional[str] = None
    covered_message_range: Optional[tuple[int, int]] = None  # (start_idx, end_idx)
    token_count: int = 0
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class ConversationContext(BaseModel):
    """High-level conversation context object."""
    conversation_id: str
    session_id: str
    user_id: Optional[str] = None
<<<<<<< Updated upstream
=======
    contact_id: Optional[str] = None
    owner_session_hash: Optional[str] = None
>>>>>>> Stashed changes
    recent_messages: List[Message] = Field(default_factory=list)
    summary: Optional[ConversationSummary] = None
    token_count: int = 0
    available_budget: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ContextBudget(BaseModel):
    """Context window budget configuration."""
    total_tokens: int = 8192  # Default for many models
    system_allocation: int = 1000
    conversation_allocation: int = 2000
    evidence_allocation: int = 3000
    response_allocation: int = 2192  # Remaining after other allocations

    def get_available_for_conversation(self) -> int:
        """Get available tokens for conversation history."""
        return self.conversation_allocation

    def get_available_for_evidence(self) -> int:
        """Get available tokens for retrieved evidence."""
        return self.evidence_allocation

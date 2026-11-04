"""Session-scoped long-term user facts, separate from conversation transcripts."""

import re
from typing import Any, Dict, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import UserMemoryModel


_NAME_PATTERN = re.compile(
    r"\b(?:my name is|call me|i am|i'm)\s+"
    r"([A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){0,2})",
    re.IGNORECASE
)
_COMPANY_PATTERN = re.compile(
    r"\b(?:i work at|i work for|my company is|our company is|i represent)\s+"
    r"([A-Za-z0-9][A-Za-z0-9&'’.-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’.-]*){0,5})"
    r"|\b(?:(?:CTO|CEO|COO|CIO|CFO|CMO|founder|co-founder|director|head|vp|manager|lead)\s+(?:at|of|for))\s+"
    r"([A-Za-z0-9][A-Za-z0-9&'’.-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’.-]*){0,5})"
    r"|\b([A-Za-z0-9][A-Za-z0-9&'’-]*(?:\s+[A-Za-z0-9][A-Za-z0-9&'’-]*){0,3}\s+(?:Pvt\s+Ltd|Ltd|Inc|LLC|Corp|Corporation))\b",
    re.IGNORECASE
)
_EMAIL_PATTERN = re.compile(
    r"\b(?:my email is|email is|reach me at|contact me at)\s+([A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9.-]+\.[A-Z]{2,})\b",
    re.IGNORECASE
)
_PHONE_PATTERN = re.compile(
    r"\b(?:my phone is|my phone number is|phone is|call me at|reach me at)\s+(\+?\d[\d\s().-]{5,}\d)\b",
    re.IGNORECASE
)
_PREFERENCE_PATTERN = re.compile(
    r"\b(?:i prefer|i like|please use|please keep)\s+([^.!?\n]{2,160})",
    re.IGNORECASE
)


_ROLE_PATTERN = re.compile(
    r"\b(?:i am the|i'm the|i am a|i'm a|my role is|as the|serving as)\s+"
    r"((?:Chief\s+[A-Za-z]+\s+Officer|CTO|CEO|COO|CIO|CFO|CMO|VP(?:\s+of)?\s+[A-Za-z]+|Director(?:\s+of)?\s+[A-Za-z]+|Head\s+of\s+[A-Za-z]+|Product\s+Manager|Engineering\s+Lead|Founder|Co-Founder))\b"
    r"|\b(CTO|CEO|COO|CIO|CFO|CMO)\b",
    re.IGNORECASE
)
_BUDGET_PATTERN = re.compile(
    r"\b(?:have\s+(?:a\s+)?|with\s+(?:a\s+)?|our\s+budget\s+is\s+|my\s+budget\s+is\s+|on\s+(?:a\s+)?)"
    r"(limited|tight|modest|restricted|small|fixed|shoestring|constrained)\s+budget\b|"
    r"\bbudget\s+is\s+(limited|tight|modest|restricted|small|fixed|shoestring|constrained)\b",
    re.IGNORECASE
)
_OBJECTIVE_PATTERN = re.compile(
    r"\b(?:want\s+to|looking\s+to|aiming\s+to|goal\s+is\s+to|objective\s+is\s+to|like\s+to|need\s+to)\s+"
    r"((?:efficiently\s+)?integrate\s+ai\s+into\s+[^.!?\n,]{2,80}|improve\s+[^.!?\n,]{2,80}|automate\s+[^.!?\n,]{2,80})",
    re.IGNORECASE
)

_INVALID_NAME_WORDS = re.compile(
    r"\b(?:"
    r"not|no|never|just|so|very|really|also|still|already|none|"
    r"a|an|the|this|that|these|those|in|on|at|for|to|of|with|from|and|or|as|is|are|was|were|"
    r"facing|dealing|having|struggling|seeking|running|building|leading|managing|"
    r"experiencing|integrating|exploring|planning|spending|investing|solving|"
    r"satisfied|unsatisfied|statisified|convinced|unconvinced|skeptical|disagree|agree|"
    r"disappointed|happy|unhappy|sure|clear|confused|asking|wondering|trying|looking|"
    r"ready|interested|ivan|here|writing|reaching|schedule|booking|"
    r"good|bad|fine|okay|ok|help|helping|working|talking|saying|thinking|"
    r"problem|issue|challenge|business|company|ai|agent|operational|technology|system|process|"
    r"curious|interested|wondering|"
    r"cto|ceo|coo|cio|cfo|cmo|founder|director|vp|head|manager|lead"
    r")\b",
    re.IGNORECASE
)


def extract_stable_user_facts(message: str) -> Dict[str, Any]:
    """Extract explicit name, role, company, budget constraint, objective, email, phone, and preferences."""
    facts: Dict[str, Any] = {}

    name = _NAME_PATTERN.search(message)
    if name:
        cand = name.group(1).strip()
        words = cand.lower().split()
        first_word = words[0] if words else ""
        if (
            first_word not in ("not", "no", "never", "just", "so", "very", "really", "also", "still", "already", "none")
            and not _INVALID_NAME_WORDS.search(cand)
            and not any(w.endswith("ing") for w in words)
            and not any(w in ("a", "an", "the", "in", "on", "at", "for", "to", "of", "with", "so", "you", "me") for w in words)
            and len(words) >= 1
            and len(cand) >= 2
        ):
            facts["name"] = cand

    role_m = _ROLE_PATTERN.search(message)
    if role_m:
        facts["role"] = (role_m.group(1) or role_m.group(2)).strip()

    company = _COMPANY_PATTERN.search(message)
    if company:
        cand = (company.group(1) or (company.group(2) if len(company.groups()) > 1 else None) or (company.group(3) if len(company.groups()) > 2 else None))
        if cand:
            cand = re.split(r"[.,;:!?\n]|\b(?:we|our|my|and|with|having|who)\b", cand, flags=re.IGNORECASE)[0].strip()
            cand = re.sub(r"^(?:the\s+)?(?:CTO|CEO|COO|CIO|CFO|CMO|founder|co-founder|director|head|vp|manager|lead)?\s*(?:at|of|for)?\s*", "", cand, flags=re.IGNORECASE).strip()
            cand = cand.rstrip(",")
            words = [w.lower() for w in cand.split()]
            if len(cand) >= 2 and not all(w in ("a", "an", "the", "and", "or", "in", "on", "at", "for", "to", "of", "with") for w in words):
                from app.booking.service import AppointmentBookingService
                if AppointmentBookingService.is_valid_company_name(cand):
                    facts["company"] = cand

    budget_m = _BUDGET_PATTERN.search(message)
    if budget_m:
        b_val = (budget_m.group(1) or budget_m.group(2)).strip().lower()
        facts["budget"] = b_val
        facts["budget_constraint"] = b_val

    obj_m = _OBJECTIVE_PATTERN.search(message)
    if obj_m:
        o_val = obj_m.group(1).strip()
        facts["objective"] = o_val
        facts["business_objective"] = o_val

    if re.search(r"\b(?:cx|customer\s+experience)\b", message, re.IGNORECASE):
        facts["focus_department"] = "Customer Experience (CX)"

    email = _EMAIL_PATTERN.search(message)
    if email:
        facts["email"] = email.group(1).strip()

    phone = _PHONE_PATTERN.search(message)
    if phone:
        facts["phone"] = phone.group(1).strip()

    preference = _PREFERENCE_PATTERN.search(message)
    if preference:
        facts["preference"] = preference.group(1).strip().rstrip(",")

    return facts


class UserMemoryService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_memory(
        self,
        session_token_hash: str,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Read facts only for the owning session and, when present, matching user."""
        statement = select(UserMemoryModel).where(
            UserMemoryModel.session_token_hash == session_token_hash
        )
        if user_id is not None:
            statement = statement.where(UserMemoryModel.user_id == user_id)
        result = await self.session.execute(statement)
        memory = result.scalar_one_or_none()
        if memory is None:
            return {}
        if memory.user_id is not None and memory.user_id != user_id:
            return {}
        return dict(memory.memory_data)

    async def remember_facts(
        self,
        session_token_hash: str,
        facts: Dict[str, Any],
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Merge explicit dictionary of facts into this session's separate memory record."""
        if not session_token_hash or not facts:
            return {}
        statement = select(UserMemoryModel).where(
            UserMemoryModel.session_token_hash == session_token_hash
        )
        if user_id is not None:
            statement = statement.where(UserMemoryModel.user_id == user_id)
        result = await self.session.execute(statement)
        memory = result.scalar_one_or_none()

        if memory is None:
            other_identity = await self.session.execute(
                select(UserMemoryModel.session_token_hash).where(
                    UserMemoryModel.session_token_hash == session_token_hash
                )
            )
            if other_identity.scalar_one_or_none() is not None:
                return {}
            memory = UserMemoryModel(
                session_token_hash=session_token_hash,
                user_id=user_id,
                memory_data={}
            )
            self.session.add(memory)
            await self.session.flush()

        if memory.user_id is not None and memory.user_id != user_id:
            return {}

        clean_facts = {k: v for k, v in facts.items() if v is not None and str(v).strip()}
        if clean_facts:
            memory.memory_data = {**memory.memory_data, **clean_facts}
            if user_id is not None:
                memory.user_id = user_id
            await self.session.flush()

        return dict(memory.memory_data)

    async def remember_from_message(
        self,
        session_token_hash: str,
        message: str,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Merge explicit stable facts into this session's separate memory record."""
        statement = select(UserMemoryModel).where(
            UserMemoryModel.session_token_hash == session_token_hash
        )
        if user_id is not None:
            statement = statement.where(UserMemoryModel.user_id == user_id)
        result = await self.session.execute(statement)
        memory = result.scalar_one_or_none()

        if memory is None:
            other_identity = await self.session.execute(
                select(UserMemoryModel.session_token_hash).where(
                    UserMemoryModel.session_token_hash == session_token_hash
                )
            )
            if other_identity.scalar_one_or_none() is not None:
                return {}
            memory = UserMemoryModel(
                session_token_hash=session_token_hash,
                user_id=user_id,
                memory_data={}
            )
            self.session.add(memory)
            await self.session.flush()

        if memory.user_id is not None and memory.user_id != user_id:
            return {}

        facts = extract_stable_user_facts(message)
        if facts:
            memory.memory_data = {**memory.memory_data, **facts}
            if user_id is not None:
                memory.user_id = user_id
            await self.session.flush()

        return dict(memory.memory_data)

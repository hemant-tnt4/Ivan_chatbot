"""Validation of the entities returned by the booking turn router.

The router LLM reads the user's message and returns a list of entities. For a company it must also say what
kind of thing it extracted and quote the exact words that prove it:

    {"field": "company", "value": "Acme", "owner": "user", "kind": "organization", "evidence": "I work at Acme"}

The model decides the meaning (is "CX department" an organization or a team?). This module only checks that the
answer is complete and honest, using pydantic:

* ``kind`` must be ``organization``. A department, a team, a topic or an unknown kind is never a company.
* ``evidence`` must be a quote that really appears in the user's message and must contain the company value.

A company that fails any check is dropped and nothing is saved, so the booking asks for the company instead of
using a wrong one. Name, email, phone and role are not affected.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from pydantic import BaseModel, ConfigDict, field_validator

ORGANIZATION_KIND = "organization"
KNOWN_KINDS = (ORGANIZATION_KIND, "department_or_team", "topic", "unknown")


def _normalize(text: Any) -> str:
    return " ".join(str(text or "").split()).casefold()


class RouterEntity(BaseModel):
    """One entity from the router. Unknown or missing optional fields never raise."""

    model_config = ConfigDict(extra="ignore")

    field: str
    value: str
    owner: str = "uncertain"
    kind: str = "unknown"
    evidence: str = ""

    @field_validator("field", "owner", "kind", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> str:
        return str(v or "").strip().lower()

    @field_validator("value", "evidence", mode="before")
    @classmethod
    def _clean(cls, v: Any) -> str:
        return " ".join(str(v or "").split()).strip()

    @field_validator("kind", mode="after")
    @classmethod
    def _known_kind(cls, v: str) -> str:
        return v if v in KNOWN_KINDS else "unknown"


def parse_entity(item: Any) -> Optional[RouterEntity]:
    """Return a validated entity, or None when the item is not a usable entity."""
    if not isinstance(item, dict) or not isinstance(item.get("value"), str):
        return None
    try:
        entity = RouterEntity.model_validate(item)
    except Exception:
        return None
    return entity if entity.field and entity.value else None


def check_company(entity: RouterEntity, current_message: str) -> Tuple[bool, str]:
    """Decide whether a company entity can be trusted. Returns (accepted, reason_if_rejected)."""
    if entity.kind != ORGANIZATION_KIND:
        return False, f"kind={entity.kind}"
    if not entity.evidence:
        return False, "no_evidence"
    evidence = _normalize(entity.evidence)
    if evidence not in _normalize(current_message):
        return False, "evidence_not_in_message"
    if _normalize(entity.value) not in evidence:
        return False, "value_not_in_evidence"
    return True, ""
"""Numerical provenance tracking and data classification for Ivan.

Maintains explicit provenance for numerical claims, distinguishing:
1. Reported facts: what the user or a source explicitly stated.
2. Verified facts: values supported by an appropriate source or validation.
3. Derived values: deterministic calculations based on identified inputs.
4. Assumptions: conditions used for hypothetical analysis.
5. Estimates and forecasts: outputs dependent on uncertain assumptions.
6. Unknowns: values that cannot be established from available information.
"""

from decimal import Decimal, InvalidOperation
from enum import Enum
import re
from typing import Any, Dict, List, Optional
import uuid

from pydantic import BaseModel, Field, ConfigDict


class DataClassification(str, Enum):
    """Classification of numerical data according to epistemic status."""
    REPORTED_FACT = "reported_fact"              # Explicitly supplied figure by user/source
    VERIFIED_FACT = "verified_fact"              # Independently verified by authoritative records/audit
    UNVERIFIED_CLAIM = "unverified_claim"        # Assertions/claims (e.g. "CEO says 80% left due to service")
    DERIVED_VALUE = "derived_value"              # Deterministically calculated from known inputs
    ASSUMPTION = "assumption"                    # Hypothetical condition for scenario analysis
    ESTIMATE_FORECAST = "estimate_forecast"      # Uncertain projection or extrapolation
    MISSING_INFORMATION = "missing_information"  # Evidence required but missing/unavailable
    UNKNOWN = "unknown"                          # Missing or unverified value fallback


class NumericalProvenance(BaseModel):
    """Metadata detailing the origin and verification status of a numerical claim."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    classification: DataClassification = Field(default=DataClassification.REPORTED_FACT)
    source: str = Field(default="user_message")  # e.g., "user_message", "fact_ledger", "deterministic_calc", "kb_retrieval"
    reporting_period: Optional[str] = None       # e.g., "Month 1", "Month 2", "Month 3", "2026-Q1"
    entity: Optional[str] = None                 # e.g., "company", "marketing_department", "channel_a"
    claimant: Optional[str] = None               # e.g., "CEO", "CFO", "Board", "user"
    formula: Optional[str] = None                # e.g., "Operating Profit = Revenue - Operating Expenses"
    input_values: Dict[str, Any] = Field(default_factory=dict)  # e.g., {"revenue": 41.0, "opex": 34.0}
    assumptions: List[str] = Field(default_factory=list)        # Stated assumptions for derived/hypothetical figures
    verification_status: str = Field(default="unverified")      # "unverified", "verified", "calculated", "hypothetical"
    dependencies: List[str] = Field(default_factory=list)       # IDs or names of values this depends on
    is_correction: bool = False
    supersedes_value: Optional[Decimal] = None
    supersedes_id: Optional[str] = None


class NumericalValue(BaseModel):
    """A numerical value with complete provenance and epistemic classification."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    metric_name: str
    value: Decimal
    raw_text: Optional[str] = None
    unit: Optional[str] = None
    currency: Optional[str] = None
    provenance: NumericalProvenance = Field(default_factory=NumericalProvenance)

    def format_display(self, include_provenance: bool = False) -> str:
        """Format value for user-facing display with currency/unit."""
        val_str = f"{self.value:,.2f}".rstrip('0').rstrip('.')
        if self.currency:
            display = f"{self.currency}{val_str}"
        elif self.unit:
            display = f"{val_str} {self.unit}"
        else:
            display = val_str

        if include_provenance:
            display += f" [{self.provenance.classification.value}: {self.provenance.verification_status}]"
        return display


class ProvenanceTracker:
    """Tracks and organizes numerical values across turns, honoring period scoping and corrections."""

    def __init__(self):
        # Keyed by (entity, metric_name, reporting_period) -> NumericalValue
        self.active_values: Dict[tuple, NumericalValue] = {}
        # History of overwritten/superseded values
        self.history: List[NumericalValue] = []

    @staticmethod
    def _make_key(entity: Optional[str], metric_name: str, period: Optional[str]) -> tuple:
        ent_norm = (entity or "global").strip().lower()
        met_norm = metric_name.strip().lower()
        per_norm = (period or "current").strip().lower()
        return (ent_norm, met_norm, per_norm)

    def record_value(
        self,
        metric_name: str,
        value: Decimal,
        raw_text: Optional[str] = None,
        unit: Optional[str] = None,
        currency: Optional[str] = None,
        classification: DataClassification = DataClassification.REPORTED_FACT,
        source: str = "user_message",
        period: Optional[str] = None,
        entity: Optional[str] = None,
        claimant: Optional[str] = None,
        formula: Optional[str] = None,
        input_values: Optional[Dict[str, Any]] = None,
        assumptions: Optional[List[str]] = None,
        verification_status: str = "unverified",
        dependencies: Optional[List[str]] = None,
        is_correction: bool = False,
    ) -> NumericalValue:
        """Record a numerical value, properly superseding any previous value in the same period."""
        key = self._make_key(entity, metric_name, period)
        prev_entry = self.active_values.get(key)

        # Repetition across senior stakeholders (CEO, CFO, Board) does not upgrade a claim to verified
        if claimant and claimant.lower() in ("ceo", "cfo", "board", "leadership", "management"):
            if verification_status != "verified":
                classification = DataClassification.UNVERIFIED_CLAIM
                verification_status = "unverified"

        prov = NumericalProvenance(
            classification=classification,
            source=source,
            reporting_period=period,
            entity=entity,
            claimant=claimant,
            formula=formula,
            input_values=input_values or {},
            assumptions=assumptions or [],
            verification_status=verification_status,
            dependencies=dependencies or [],
            is_correction=is_correction or (prev_entry is not None),
            supersedes_value=prev_entry.value if prev_entry else None,
            supersedes_id=prev_entry.provenance.id if prev_entry else None,
        )

        num_val = NumericalValue(
            metric_name=metric_name,
            value=value,
            raw_text=raw_text,
            unit=unit,
            currency=currency,
            provenance=prov,
        )

        if prev_entry:
            self.history.append(prev_entry)

        self.active_values[key] = num_val
        return num_val

    def get_value(
        self,
        metric_name: str,
        period: Optional[str] = None,
        entity: Optional[str] = None
    ) -> Optional[NumericalValue]:
        """Retrieve the currently active value for the specified metric, period, and entity."""
        key = self._make_key(entity, metric_name, period)
        return self.active_values.get(key)

    def get_all_active_for_period(self, period: Optional[str]) -> List[NumericalValue]:
        """Get all active values associated with a specific reporting period."""
        per_norm = (period or "current").strip().lower()
        return [
            v for k, v in self.active_values.items()
            if k[2] == per_norm
        ]

    def to_summary_dict(self) -> Dict[str, Any]:
        """Export a clean dictionary summary for prompt context injection."""
        summary = {}
        for (ent, metric, per), item in self.active_values.items():
            k = f"{metric} ({per})" if per != "current" else metric
            summary[k] = {
                "value": str(item.value),
                "unit": item.unit,
                "currency": item.currency,
                "classification": item.provenance.classification.value,
                "verification_status": item.provenance.verification_status,
                "is_correction": item.provenance.is_correction,
                "supersedes_value": str(item.provenance.supersedes_value) if item.provenance.supersedes_value else None,
                "formula": item.provenance.formula,
            }
        return summary

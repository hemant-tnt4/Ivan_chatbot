from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, ConfigDict


class CompanyContext(BaseModel):
    name: Optional[str] = None
    size: Optional[str] = None
    industry: Optional[str] = None
    revenue: Optional[str] = None


class PillarSummary(BaseModel):
    pillar: str
    average_score: float
    pattern: Optional[str] = None
    risk_level: Optional[str] = None
    confidence: Optional[str] = None


class PillarAnalysis(BaseModel):
    pillar: str
    average_score: float
    summary: List[str] = Field(default_factory=list)
    key_insights: List[str] = Field(default_factory=list)
    common_pitfalls: List[str] = Field(default_factory=list)
    improvement_areas: List[str] = Field(default_factory=list)
    veto_angle: Optional[str] = None


class RecommendedProgram(BaseModel):
    program_id: Optional[str] = None
    program_name: Optional[str] = None
    effort: Optional[float] = None
    value: Optional[float] = None
    title: Optional[str] = None
    details: Optional[str] = None
    veto_fit: Optional[str] = None


class RecommendedPrograms(BaseModel):
    summary: Optional[str] = None
    programs: List[RecommendedProgram] = Field(default_factory=list)


class NavThethiAdvice(BaseModel):
    summary: Optional[str] = None
    points: List[str] = Field(default_factory=list)


class VetoProtocol(BaseModel):
    score: Optional[int] = None
    weakest_factor: Optional[str] = None
    strongest_factor: Optional[str] = None
    # Add other fields as necessary based on actual API payload, keeping it controlled


class KeyInsight(BaseModel):
    model_config = ConfigDict(extra="allow")
    heading: str
    description: str

class CrossPillarInsight(BaseModel):
    model_config = ConfigDict(extra="allow")
    insight_id: Optional[str] = None
    type: Optional[str] = None
    severity: Optional[str] = None
    confidence: Optional[str] = None
    affected_pillars: List[str] = Field(default_factory=list)
    summary_key: Optional[str] = None

class AssessmentReport(BaseModel):
    """Controlled internal representation of an Assessment Report."""
    model_config = ConfigDict(extra="allow")
    company_context: Optional[CompanyContext] = None
    maturity_score: Optional[int | str] = None
    maturity_stage: Optional[str] = None
    currentCompanyStatus: Optional[str] = None
    summary: Optional[str] = None
    consolidatedKeyInsights: Optional[str] = None
    keyInsights: List[KeyInsight] = Field(default_factory=list)
    pillar_analysis: List[PillarAnalysis] = Field(default_factory=list)
    pillar_summaries: List[PillarSummary] = Field(default_factory=list)
    recommended_programs: Optional[RecommendedPrograms] = None
    nav_thethi_advice: Optional[NavThethiAdvice] = None
    cross_pillar_insights: List[CrossPillarInsight] = Field(default_factory=list)
    veto_protocol: Optional[VetoProtocol] = None
    veto_protocol_summary: Optional[str] = None
    pdf_link: Optional[str] = None

class ReportContextResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    success: bool
    report: Optional[AssessmentReport] = None
    error: Optional[str] = None


class BenchmarkSegment(BaseModel):
    company_size: Optional[str] = None
    company_industry: Optional[str] = None


class AggregateBenchmark(BaseModel):
    report_count: int
    overall_strategic_maturity_score: float
    pillar_scores: Dict[str, float] = Field(default_factory=dict)
    segment: Optional[BenchmarkSegment] = None
    scale: Optional[Dict[str, str]] = None


class AggregateStatsResponse(BaseModel):
    success: bool
    benchmark: Optional[AggregateBenchmark] = None
    error: Optional[str] = None

"""Structured shapes shared by extraction, the model, scoring, and storage."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class EvidenceType(str, Enum):
    explicit = "explicit"
    hypothesis = "hypothesis"
    not_found = "not_found"


class RoleType(str, Enum):
    decision_maker = "decision_maker"
    influencer = "influencer"
    end_user = "end_user"


class SourcedText(BaseModel):
    text: str
    evidence_type: EvidenceType
    source_urls: list[str]


class SourcedItems(BaseModel):
    items: list[str]
    evidence_type: EvidenceType
    source_urls: list[str]


class EvidenceNote(BaseModel):
    statement: str
    evidence_type: EvidenceType
    source_urls: list[str]


class CompanyAnalysis(BaseModel):
    company_name: SourcedText
    company_description: SourcedText
    products_and_services: SourcedItems
    target_audience: SourcedItems
    pricing_information: SourcedText
    value_proposition: SourcedText
    business_model: SourcedText
    industry: SourcedText
    key_differentiators: SourcedItems
    potential_customer_problems: SourcedItems
    evidence_notes: list[EvidenceNote]


class ExtractedPage(BaseModel):
    url: str
    final_url: str
    kind: str
    title: str
    text: str


class ExplicitFacts(BaseModel):
    company_name: str = ""
    company_name_url: str = ""
    meta_descriptions: list[str] = Field(default_factory=list)
    headings: list[str] = Field(default_factory=list)
    pricing_snippets: list[str] = Field(default_factory=list)
    structured_data: list[str] = Field(default_factory=list)
    page_urls: list[str] = Field(default_factory=list)


class WebsiteExtraction(BaseModel):
    input_url: str
    final_url: str
    pages: list[ExtractedPage]
    explicit_facts: ExplicitFacts
    warnings: list[str] = Field(default_factory=list)


class PlatformProspectingFilters(BaseModel):
    apollo_filters: list[str] = Field(default_factory=list)
    linkedin_sales_navigator_filters: list[str] = Field(default_factory=list)
    clay_filters: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)
    seniority: list[str] = Field(default_factory=list)
    company_size: list[str] = Field(default_factory=list)
    industry: list[str] = Field(default_factory=list)
    geography: list[str] = Field(default_factory=list)
    technology_filters: list[str] = Field(default_factory=list)

    @field_validator("*", mode="before")
    @classmethod
    def _coerce_list(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                return []
            if "," in cleaned:
                return [x.strip() for x in cleaned.split(",") if x.strip()]
            return [cleaned]
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip()]
        return []


class ICPSegment(BaseModel):
    name: str
    industry: str
    sub_industries: list[str] = Field(default_factory=list)
    company_size: str
    employee_range: str
    estimated_revenue_range: str = ""
    geographic_markets: list[str] = Field(default_factory=list)
    business_model: str
    technology_requirements: list[str] = Field(default_factory=list)
    core_business_problems: list[str] = Field(default_factory=list)
    reasons_to_buy: list[str] = Field(default_factory=list)
    buying_triggers: list[str] = Field(default_factory=list)
    disqualifying_characteristics: list[str] = Field(default_factory=list)
    prospecting_filters: list[str] = Field(default_factory=list)
    why_relevant: str
    evidence: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    confidence_score: int
    # Persist with the report so history / JSON / CSV reloads keep Apollo / LinkedIn / Clay filters.
    platform_filters: PlatformProspectingFilters | None = None

    @field_validator("platform_filters", mode="before")
    @classmethod
    def _coerce_platform_filters(cls, v: Any) -> Any:
        if isinstance(v, (str, int, float, bool)) or v is None:
            return None
        if isinstance(v, dict):
            return v
        if isinstance(v, PlatformProspectingFilters):
            return v
        return None

    @field_validator(
        "sub_industries",
        "geographic_markets",
        "technology_requirements",
        "core_business_problems",
        "reasons_to_buy",
        "buying_triggers",
        "disqualifying_characteristics",
        "prospecting_filters",
        "evidence",
        "assumptions",
        mode="before",
    )
    @classmethod
    def _coerce_string_to_list(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                return []
            if "," in cleaned:
                return [x.strip() for x in cleaned.split(",") if x.strip()]
            return [cleaned]
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip()]
        return []


class ICPSet(BaseModel):
    segments: list[ICPSegment]


class BuyerPersona(BaseModel):
    icp_name: str
    role_type: RoleType
    job_title: str
    department: str
    seniority: str
    decision_making_authority: str
    responsibilities: list[str] = Field(default_factory=list)
    pain_points: list[str] = Field(default_factory=list)
    goals_and_kpis: list[str] = Field(default_factory=list)
    buying_motivations: list[str] = Field(default_factory=list)
    common_objections: list[str] = Field(default_factory=list)
    preferred_channels: list[str] = Field(default_factory=list)
    messaging_recommendations: list[str] = Field(default_factory=list)
    evidence_basis: str
    is_hypothesis: bool

    @field_validator(
        "responsibilities",
        "pain_points",
        "goals_and_kpis",
        "buying_motivations",
        "common_objections",
        "preferred_channels",
        "messaging_recommendations",
        mode="before",
    )
    @classmethod
    def _coerce_persona_lists(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            cleaned = v.strip()
            if not cleaned:
                return []
            if "," in cleaned:
                return [x.strip() for x in cleaned.split(",") if x.strip()]
            return [cleaned]
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip()]
        return []


class PersonaSet(BaseModel):
    personas: list[BuyerPersona]


class ScoreComponent(BaseModel):
    name: str
    score: int
    weight: float
    reason: str


class ICPScore(BaseModel):
    icp_name: str
    overall: int
    components: list[ScoreComponent]
    summary: str


class AnalysisReport(BaseModel):
    schema_version: int = 1
    created_at: str
    model: str
    input_url: str
    disclaimer: str
    extraction: WebsiteExtraction
    analysis: CompanyAnalysis
    icps: list[ICPSegment]
    personas: list[BuyerPersona]
    scores: list[ICPScore]
    warnings: list[str] = Field(default_factory=list)


DISCLAIMER = (
    "These profiles are AI hypotheses grounded in public website text. "
    "They are not verified market research, customer interviews, or a complete market map. "
    "Validate the assumptions before you change targeting, messaging, or spend."
)


def profile_fields(analysis: CompanyAnalysis) -> list[tuple[str, SourcedText | SourcedItems]]:
    return [
        ("Company name", analysis.company_name),
        ("Company description", analysis.company_description),
        ("Products and services", analysis.products_and_services),
        ("Target audience", analysis.target_audience),
        ("Pricing information", analysis.pricing_information),
        ("Value proposition", analysis.value_proposition),
        ("Business model", analysis.business_model),
        ("Industry", analysis.industry),
        ("Key differentiators", analysis.key_differentiators),
        ("Potential customer problems", analysis.potential_customer_problems),
    ]

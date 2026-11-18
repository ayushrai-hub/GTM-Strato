"""Shared report fixtures for local tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.schemas import (
    AnalysisReport,
    BuyerPersona,
    CompanyAnalysis,
    DISCLAIMER,
    EvidenceNote,
    EvidenceType,
    ExplicitFacts,
    ExtractedPage,
    ICPSegment,
    RoleType,
    SourcedItems,
    SourcedText,
    WebsiteExtraction,
)


def text(value: str, kind: EvidenceType = EvidenceType.explicit, urls: list[str] | None = None) -> SourcedText:
    return SourcedText(text=value, evidence_type=kind, source_urls=urls or ["https://example.com/"])


def items(values: list[str], kind: EvidenceType = EvidenceType.explicit) -> SourcedItems:
    return SourcedItems(items=values, evidence_type=kind, source_urls=["https://example.com/"])


def analysis(pricing: str = "Not found on the website.", pricing_kind: EvidenceType = EvidenceType.not_found) -> CompanyAnalysis:
    return CompanyAnalysis(
        company_name=text("Acme"),
        company_description=text("Acme sells workflow software to finance teams."),
        products_and_services=items(["Workflow software"]),
        target_audience=items(["Finance teams"]),
        pricing_information=SourcedText(text=pricing, evidence_type=pricing_kind, source_urls=[]),
        value_proposition=text("Closes the books faster."),
        business_model=text("Subscription software."),
        industry=text("Financial software"),
        key_differentiators=items(["Audit trail"]),
        potential_customer_problems=items(["Manual reconciliation"]),
        evidence_notes=[
            EvidenceNote(
                statement="The homepage says workflow software.",
                evidence_type=EvidenceType.explicit,
                source_urls=["https://example.com/"],
            )
        ],
    )


def extraction(page_text: str = "Acme workflow software for finance teams. Manual reconciliation.", pricing: list[str] | None = None) -> WebsiteExtraction:
    return WebsiteExtraction(
        input_url="https://example.com/",
        final_url="https://example.com/",
        pages=[
            ExtractedPage(
                url="https://example.com/",
                final_url="https://example.com/",
                kind="homepage",
                title="Acme",
                text=page_text,
            )
        ],
        explicit_facts=ExplicitFacts(
            company_name="Acme",
            company_name_url="https://example.com/",
            meta_descriptions=["Workflow software for finance teams."],
            headings=["Close faster"],
            pricing_snippets=pricing or [],
            page_urls=["https://example.com/"],
        ),
        warnings=[],
    )


def icp(name: str = "Mid-market finance teams", confidence: int = 70, revenue: str = "$10M") -> ICPSegment:
    return ICPSegment(
        name=name,
        industry="Financial services",
        sub_industries=["Accounting firms"],
        company_size="Mid-market",
        employee_range="100-500",
        estimated_revenue_range=revenue,
        geographic_markets=["United States"],
        business_model="B2B",
        technology_requirements=["ERP"],
        core_business_problems=["Manual reconciliation slows the monthly close."],
        reasons_to_buy=["Workflow software reduces close time."],
        buying_triggers=["A new controller is hired and inherits a manual close."],
        disqualifying_characteristics=["No finance system of record."],
        prospecting_filters=["Industry: accounting", "Employees: 100-500"],
        why_relevant="The site speaks to finance teams that reconcile manually.",
        evidence=["Homepage describes workflow software for finance teams."],
        assumptions=["Confirm that controllers, not IT, own the budget."],
        confidence_score=confidence,
    )


def persona(icp_name: str = "Mid-market finance teams", hypothetical: bool = True) -> BuyerPersona:
    return BuyerPersona(
        icp_name=icp_name,
        role_type=RoleType.decision_maker,
        job_title="Controller",
        department="Finance",
        seniority="Director",
        decision_making_authority="Approves the purchase.",
        responsibilities=["Owns the monthly close."],
        pain_points=["Manual reconciliation."],
        goals_and_kpis=["Days to close."],
        buying_motivations=["Shorter close."],
        common_objections=["Implementation time."],
        preferred_channels=["Email"],
        messaging_recommendations=["Lead with close time."],
        evidence_basis="The site addresses finance teams.",
        is_hypothesis=hypothetical,
    )


def report() -> AnalysisReport:
    from services.scoring_engine import score_icps

    extracted = extraction()
    company = analysis()
    segments = [icp(), icp("Enterprise controllership", 40, ""), icp("Startup finance", 30, "")]
    people = [persona(segment.name) for segment in segments]
    return AnalysisReport(
        created_at="2026-11-18T00:00:00+00:00",
        model="test-model",
        input_url=extracted.input_url,
        disclaimer=DISCLAIMER,
        extraction=extracted,
        analysis=company,
        icps=segments,
        personas=people,
        scores=score_icps(company, segments, people, extracted),
        warnings=[],
    )

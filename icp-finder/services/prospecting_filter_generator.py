"""Generate structured prospecting filters for Apollo, LinkedIn Sales Navigator, and Clay using NVIDIA Build API."""

from __future__ import annotations

import json
import logging

from models.schemas import (
    BuyerPersona,
    CompanyAnalysis,
    ICPSegment,
    PlatformProspectingFilters,
)
from services.nvidia_client import generate_structured

logger = logging.getLogger(__name__)

_RULES = """
You are a B2B sales development and prospecting operations specialist.

Given a company analysis, an ICP segment, and the associated buyer personas, generate actionable prospecting search filters for:
1. Apollo.io (keywords, company headcount, verified email search criteria, job titles, technologies)
2. LinkedIn Sales Navigator (Boolean title search, function & seniority levels, geography, company headcounts)
3. Clay (data enrichment sources, automated qualification waterfall, signals, and waterfall lookup criteria)
4. Specific standardized target criteria: job titles, seniority levels, company size bands, industries, geographies, and technology filters.

Be practical, specific, and directly aligned with the ICP segment and buyer personas.
""".strip()


def generate_prospecting_filters(
    analysis: CompanyAnalysis,
    icp: ICPSegment,
    personas: list[BuyerPersona],
) -> PlatformProspectingFilters:
    """Generate platform-specific prospecting filters using NVIDIA Build inference."""
    payload = {
        "company": analysis.company_name.text,
        "industry": analysis.industry.text,
        "segment_name": icp.name,
        "segment_industry": icp.industry,
        "company_size": icp.company_size,
        "employee_range": icp.employee_range,
        "geography": icp.geographic_markets,
        "core_problems": icp.core_business_problems,
        "technology_requirements": icp.technology_requirements,
        "personas": [
            {
                "title": p.job_title,
                "role_type": p.role_type.value,
                "seniority": p.seniority,
                "department": p.department,
            }
            for p in personas
            if p.icp_name == icp.name
        ],
    }

    user_input = "ICP_AND_PERSONA_CONTEXT_JSON:\n" + json.dumps(payload, indent=2)

    try:
        filters = generate_structured(
            PlatformProspectingFilters,
            _RULES,
            user_input,
            max_tokens=3000,
            temperature=0.2,
        )
        return filters
    except Exception as exc:
        logger.warning("Failed to generate platform prospecting filters: %s", exc)
        # Fallback to local heuristic synthesis from segment data if model call fails
        titles = [p.job_title for p in personas if p.icp_name == icp.name]
        return PlatformProspectingFilters(
            apollo_filters=[
                f"Job Titles: {', '.join(titles[:3])}" if titles else "Decision Maker titles",
                f"Employee Count: {icp.employee_range}",
                f"Industry: {icp.industry}",
                f"Locations: {', '.join(icp.geographic_markets[:2])}",
            ],
            linkedin_sales_navigator_filters=[
                f'Title: ({" OR ".join([f'"{t}"' for t in titles[:3]])})' if titles else "Title: (Head OR Director OR VP)",
                f"Company Headcount: {icp.employee_range}",
                f"Industry: {icp.industry}",
                f"Geography: {', '.join(icp.geographic_markets[:2])}",
            ],
            clay_filters=[
                "Enrich company domain via Clearbit / Findymail",
                f"Filter for tech stack: {', '.join(icp.technology_requirements[:2]) or 'Modern SaaS'}",
                f"Find work emails for verified {titles[0] if titles else 'decision makers'}",
            ],
            job_titles=titles or ["VP", "Director"],
            seniority=["Director", "VP", "C-Level"],
            company_size=[icp.company_size, icp.employee_range],
            industry=[icp.industry] + icp.sub_industries[:2],
            geography=icp.geographic_markets,
            technology_filters=icp.technology_requirements,
        )

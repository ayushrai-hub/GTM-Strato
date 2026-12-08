"""Shared analysis pipeline used by Streamlit and the FastAPI/Vercel entrypoint."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from config import get_settings
from models.schemas import (
    AnalysisReport,
    DISCLAIMER,
    EvidenceType,
    RoleType,
    profile_fields,
)
from services.ai_analyzer import AIAnalysisError, analyze_company
from services.icp_generator import generate_icps
from services.persona_generator import generate_personas
from services.prospecting_filter_generator import generate_prospecting_filters
from services.scoring_engine import score_icps
from services.website_extractor import extract_website
from utils.validators import normalize_public_url

logger = logging.getLogger("icp_finder.pipeline")


def build_report(url: str, progress=None) -> AnalysisReport:
    """Run extraction, analysis, ICP generation, personas, filters, and scoring."""

    def step(message: str) -> None:
        if progress is not None:
            progress(message)

    settings = get_settings()
    step("Checking the URL.")
    normalize_public_url(url)
    if not settings.has_api_key:
        raise AIAnalysisError(
            "Set NVIDIA_API_KEY before running an analysis. "
            "Locally: put it in icp-finder/.env. On Vercel: Project → Settings → Environment Variables."
        )

    step("Reading public pages.")
    extraction = extract_website(url)
    step(f"Read {len(extraction.pages)} pages. Writing the company analysis.")
    analysis, analysis_warnings = analyze_company(extraction)
    step("Drafting three ICP hypotheses.")
    icps = generate_icps(analysis, extraction)
    step("Drafting buyer personas.")
    personas, persona_warnings = generate_personas(analysis, icps, extraction)
    step("Generating prospecting filters for sales tools.")
    for icp in icps:
        try:
            icp.platform_filters = generate_prospecting_filters(analysis, icp, personas)
        except Exception as exc:
            logger.warning("Could not generate platform filters for %s: %s", icp.name, exc)
    step("Scoring the segments from the evidence.")
    scores = score_icps(analysis, icps, personas, extraction)

    warnings = [*extraction.warnings, *analysis_warnings, *persona_warnings]
    explicit = sum(
        1 for _label, field in profile_fields(analysis) if field.evidence_type == EvidenceType.explicit
    )
    if explicit <= 2:
        warnings.append(
            "Very little of this profile is stated on the website. Treat every segment as a weak hypothesis."
        )
    if not personas:
        warnings.append("The model did not return any buyer personas.")
    for icp in icps:
        has_owner = any(
            persona.icp_name == icp.name and persona.role_type == RoleType.decision_maker
            for persona in personas
        )
        if not has_owner:
            warnings.append(f"No decision-maker persona was returned for {icp.name}.")

    return AnalysisReport(
        created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        model=settings.nvidia_model,
        input_url=extraction.input_url,
        disclaimer=DISCLAIMER,
        extraction=extraction,
        analysis=analysis,
        icps=icps,
        personas=personas,
        scores=scores,
        warnings=warnings,
    )

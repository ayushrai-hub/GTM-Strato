"""ICP Finder — a local workspace for evidence-backed ideal customer profiles."""

from __future__ import annotations

import html
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import get_settings
from database.db import delete_analysis, get_report, list_analyses, save_report
from models.schemas import (
    AnalysisReport,
    DISCLAIMER,
    BuyerPersona,
    EvidenceType,
    ICPSegment,
    RoleType,
    SourcedItems,
    SourcedText,
    profile_fields,
)
from services.ai_analyzer import AIAnalysisError, analyze_company
from services.icp_generator import generate_icps
from services.persona_generator import generate_personas
from services.prospecting_filter_generator import generate_prospecting_filters
from services.scoring_engine import WEIGHTS, score_icps
from services.website_extractor import ExtractionError, extract_website
from utils.validators import ValidationError, normalize_public_url

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("icp_finder")

EVIDENCE_LABELS = {
    EvidenceType.explicit: "Website fact",
    EvidenceType.hypothesis: "Hypothesis",
    EvidenceType.not_found: "Not found",
}
EVIDENCE_COLORS = {
    "Website fact": "#1F6F6A",
    "Hypothesis": "#B86E2A",
    "Not found": "#8B93A1",
}
ROLE_LABELS = {
    RoleType.decision_maker: "Decision maker",
    RoleType.influencer: "Influencer",
    RoleType.end_user: "End user",
}


def build_report(url: str, progress=None) -> AnalysisReport:
    """Run extraction, analysis, ICP generation, personas, and scoring using NVIDIA Build API."""

    def step(message: str) -> None:
        if progress is not None:
            progress(message)

    settings = get_settings()
    step("Checking the URL.")
    normalize_public_url(url)
    if not settings.has_api_key:
        raise AIAnalysisError(
            "Set NVIDIA_API_KEY in icp-finder/.env before running an analysis. "
            "Copy .env.example to .env and paste a key from https://build.nvidia.com/"
        )

    step("Reading public pages.")
    extraction = extract_website(url)
    step(f"Read {len(extraction.pages)} pages. Writing the company analysis with NVIDIA Build.")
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


def _safe_inline(text: str) -> str:
    escaped = html.escape(str(text).strip())
    for char in ("\\", "`", "*", "_", "{", "}", "[", "]", "(", ")", "#", "+", "-", "!", "|"):
        escaped = escaped.replace(char, f"&#{ord(char)};")
    return escaped


def _show(text: str) -> None:
    cleaned = str(text).strip() or "Not available."
    escaped = _safe_inline(cleaned)
    st.markdown(
        f'<div style="white-space:pre-wrap;font-size:0.95rem;line-height:1.5">{escaped}</div>',
        unsafe_allow_html=True,
    )


def _bullets(items: list[str]) -> None:
    if not items:
        _show("None listed.")
        return
    for item in items:
        _show(f"• {item}")


def _segment(report: AnalysisReport, name: str) -> ICPSegment:
    for icp in report.icps:
        if icp.name == name:
            return icp
    return report.icps[0]


def _slug(report: AnalysisReport) -> str:
    name = report.analysis.company_name.text or "company"
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "company"


def _icp_frame(report: AnalysisReport) -> pd.DataFrame:
    scores = {score.icp_name: score.overall for score in report.scores}
    rows = []
    for icp in report.icps:
        rows.append(
            {
                "ICP": icp.name,
                "Fit score": scores.get(icp.name, ""),
                "Model confidence": icp.confidence_score,
                "Industry": icp.industry,
                "Company size": icp.company_size,
                "Employees": icp.employee_range,
                "Revenue range": icp.estimated_revenue_range or "Not supported",
                "Geography": "; ".join(icp.geographic_markets),
                "Business model": icp.business_model,
                "Problems": "; ".join(icp.core_business_problems),
                "Reasons to buy": "; ".join(icp.reasons_to_buy),
                "Buying triggers": "; ".join(icp.buying_triggers),
                "Disqualifiers": "; ".join(icp.disqualifying_characteristics),
                "Prospecting filters": "; ".join(icp.prospecting_filters),
                "Why relevant": icp.why_relevant,
                "Evidence": "; ".join(icp.evidence),
                "Assumptions": "; ".join(icp.assumptions),
            }
        )
    return pd.DataFrame(rows)


def _persona_frame(report: AnalysisReport) -> pd.DataFrame:
    rows = []
    for persona in report.personas:
        rows.append(
            {
                "ICP": persona.icp_name,
                "Role": ROLE_LABELS.get(persona.role_type, persona.role_type.value),
                "Hypothesis": persona.is_hypothesis,
                "Title": persona.job_title,
                "Department": persona.department,
                "Seniority": persona.seniority,
                "Authority": persona.decision_making_authority,
                "Responsibilities": "; ".join(persona.responsibilities),
                "Pain points": "; ".join(persona.pain_points),
                "Goals and KPIs": "; ".join(persona.goals_and_kpis),
                "Motivations": "; ".join(persona.buying_motivations),
                "Objections": "; ".join(persona.common_objections),
                "Channels": "; ".join(persona.preferred_channels),
                "Messaging": "; ".join(persona.messaging_recommendations),
                "Evidence basis": persona.evidence_basis,
            }
        )
    return pd.DataFrame(rows)


def _field(label: str, field: SourcedText | SourcedItems) -> None:
    st.markdown(f"**{label}**")
    st.caption(EVIDENCE_LABELS[field.evidence_type])
    if isinstance(field, SourcedItems):
        _bullets(field.items)
    else:
        _show(field.text)
    if field.source_urls:
        st.caption("Source pages")
        for url in field.source_urls:
            _show(url)


def _evidence_chart(report: AnalysisReport) -> go.Figure:
    counts = {label: 0 for label in EVIDENCE_COLORS}
    for _label, field in profile_fields(report.analysis):
        counts[EVIDENCE_LABELS[field.evidence_type]] += 1
    figure = go.Figure(
        data=[
            go.Pie(
                labels=list(counts),
                values=list(counts.values()),
                hole=0.58,
                marker={"colors": [EVIDENCE_COLORS[label] for label in counts]},
                sort=False,
            )
        ]
    )
    figure.update_layout(
        title="How the company profile is supported",
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        height=360,
        showlegend=True,
    )
    return figure


def _score_chart(report: AnalysisReport) -> go.Figure:
    figure = go.Figure(
        data=[
            go.Bar(
                x=[score.overall for score in report.scores],
                y=[score.icp_name for score in report.scores],
                orientation="h",
                marker={"color": "#1F6F6A"},
                text=[str(score.overall) for score in report.scores],
                textposition="auto",
            )
        ]
    )
    figure.update_layout(
        title="Fit score by segment",
        xaxis={"range": [0, 100], "title": "Fit score"},
        yaxis={"autorange": "reversed"},
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        height=320,
    )
    return figure


def _radar(report: AnalysisReport) -> go.Figure:
    categories = list(WEIGHTS)
    figure = go.Figure()
    for score in report.scores:
        by_name = {component.name: component.score for component in score.components}
        values = [by_name.get(category, 0) for category in categories]
        figure.add_trace(
            go.Scatterpolar(
                r=values + values[:1],
                theta=categories + categories[:1],
                fill="toself",
                name=score.icp_name,
            )
        )
    figure.update_layout(
        polar={"radialaxis": {"range": [0, 100]}},
        margin={"l": 40, "r": 40, "t": 40, "b": 30},
        height=460,
        legend={"orientation": "h"},
    )
    return figure


def _render_company(report: AnalysisReport) -> None:
    left, right = st.columns((3, 2))
    with left:
        for label, field in profile_fields(report.analysis):
            _field(label, field)
            st.divider()
    with right:
        st.plotly_chart(_evidence_chart(report), use_container_width=True)
        st.markdown("**Evidence notes**")
        if not report.analysis.evidence_notes:
            _show("No evidence notes were returned.")
        for note in report.analysis.evidence_notes:
            st.caption(EVIDENCE_LABELS[note.evidence_type])
            _show(note.statement)
            for url in note.source_urls:
                _show(url)


def _render_icp(icp: ICPSegment, fit: int) -> None:
    st.caption(f"Fit score {fit} · Model confidence {icp.confidence_score}")
    st.markdown("**Why this segment**")
    _show(icp.why_relevant)
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Firmographics**")
        _show(f"Industry: {icp.industry}")
        _bullets(icp.sub_industries)
        _show(f"Company size: {icp.company_size}")
        _show(f"Employees: {icp.employee_range}")
        _show(f"Revenue range: {icp.estimated_revenue_range or 'Not supported by the website'}")
        _show("Geographic markets")
        _bullets(icp.geographic_markets)
        _show(f"Business model: {icp.business_model}")
        st.markdown("**Technology requirements**")
        _bullets(icp.technology_requirements)
    with columns[1]:
        st.markdown("**Problems and reasons to buy**")
        _bullets(icp.core_business_problems)
        _bullets(icp.reasons_to_buy)
        st.markdown("**Buying triggers**")
        st.caption("Hypotheses to validate with live signals. Not observed intent.")
        _bullets(icp.buying_triggers)
        st.markdown("**Disqualifying characteristics**")
        _bullets(icp.disqualifying_characteristics)

    st.markdown("**Prospecting Filters**")
    if icp.platform_filters:
        ap_tab, li_tab, cl_tab, std_tab = st.tabs(["Apollo.io", "LinkedIn Sales Navigator", "Clay", "Standard Criteria"])
        with ap_tab:
            st.caption("Search criteria optimized for Apollo:")
            _bullets(icp.platform_filters.apollo_filters)
        with li_tab:
            st.caption("Search criteria for Sales Navigator:")
            _bullets(icp.platform_filters.linkedin_sales_navigator_filters)
        with cl_tab:
            st.caption("Enrichment and qualification workflow in Clay:")
            _bullets(icp.platform_filters.clay_filters)
        with std_tab:
            st.markdown(f"**Job Titles:** {', '.join(icp.platform_filters.job_titles) or 'Standard buying roles'}")
            st.markdown(f"**Seniority:** {', '.join(icp.platform_filters.seniority) or 'Directors, VPs, C-Suite'}")
            st.markdown(f"**Company Size:** {', '.join(icp.platform_filters.company_size) or icp.employee_range}")
            st.markdown(f"**Industry:** {', '.join(icp.platform_filters.industry) or icp.industry}")
            st.markdown(f"**Geography:** {', '.join(icp.platform_filters.geography) or 'Target regions'}")
            st.markdown(f"**Technology:** {', '.join(icp.platform_filters.technology_filters) or 'None specified'}")
    else:
        _bullets(icp.prospecting_filters)

    st.markdown("**Evidence**")
    _bullets(icp.evidence)
    st.markdown("**Assumptions to validate**")
    _bullets(icp.assumptions)


def _render_persona(persona: BuyerPersona) -> None:
    status = "Hypothesis" if persona.is_hypothesis else "Supported by website wording"
    st.caption(
        f"{ROLE_LABELS.get(persona.role_type, persona.role_type.value)} · "
        f"{persona.department} · {persona.seniority} · {status}"
    )
    st.markdown("**Authority**")
    _show(persona.decision_making_authority)
    columns = st.columns(2)
    with columns[0]:
        st.markdown("**Responsibilities**")
        _bullets(persona.responsibilities)
        st.markdown("**Pain points**")
        _bullets(persona.pain_points)
        st.markdown("**Goals and KPIs**")
        _bullets(persona.goals_and_kpis)
    with columns[1]:
        st.markdown("**Buying motivations**")
        _bullets(persona.buying_motivations)
        st.markdown("**Objections**")
        _bullets(persona.common_objections)
        st.markdown("**Channels**")
        _bullets(persona.preferred_channels)
    st.markdown("**Messaging**")
    _bullets(persona.messaging_recommendations)
    st.markdown("**Why this role**")
    _show(persona.evidence_basis)


def _render_report(report: AnalysisReport) -> None:
    st.info(report.disclaimer)
    for warning in report.warnings:
        st.warning(warning)

    explicit = sum(
        1 for _label, field in profile_fields(report.analysis) if field.evidence_type == EvidenceType.explicit
    )
    st.subheader(report.analysis.company_name.text or "Unknown company")
    st.caption(
        f"{report.analysis.industry.text} · Analyzed {report.created_at} · Model {report.model}"
    )
    metrics = st.columns(4)
    metrics[0].metric("Pages read", len(report.extraction.pages))
    metrics[1].metric("Website facts", f"{explicit}/10")
    metrics[2].metric("Top fit score", report.scores[0].overall if report.scores else "—")
    metrics[3].metric("Personas", len(report.personas))

    if report.scores:
        top = report.scores[0]
        segment = _segment(report, top.icp_name)
        with st.container(border=True):
            st.markdown("**Recommended first segment**")
            _show(segment.name)
            _show(segment.why_relevant)
            st.caption(top.summary)

    downloads = st.columns(2)
    downloads[0].download_button(
        "Download JSON",
        data=report.model_dump_json(indent=2),
        file_name=f"{_slug(report)}-icp.json",
        mime="application/json",
    )
    downloads[1].download_button(
        "Download ICP CSV",
        data=_icp_frame(report).to_csv(index=False).encode("utf-8"),
        file_name=f"{_slug(report)}-icps.csv",
        mime="text/csv",
    )

    company_tab, icp_tab, persona_tab, score_tab, source_tab = st.tabs(
        ["Company", "ICPs", "Personas", "Scores", "Sources"]
    )
    with company_tab:
        _render_company(report)
    with icp_tab:
        st.plotly_chart(_score_chart(report), use_container_width=True)
        st.dataframe(_icp_frame(report), use_container_width=True, hide_index=True)
        fit = {score.icp_name: score.overall for score in report.scores}
        for icp in report.icps:
            with st.expander(icp.name, expanded=icp.name == report.scores[0].icp_name):
                _render_icp(icp, fit.get(icp.name, 0))
    with persona_tab:
        st.dataframe(_persona_frame(report), use_container_width=True, hide_index=True)
        for icp in report.icps:
            st.markdown(f"**{_safe_inline(icp.name)}**")
            matched = [persona for persona in report.personas if persona.icp_name == icp.name]
            if not matched:
                _show("No personas for this segment.")
                continue
            for persona in matched:
                with st.expander(f"{ROLE_LABELS.get(persona.role_type, 'Role')}: {persona.job_title}"):
                    _render_persona(persona)
    with score_tab:
        st.plotly_chart(_radar(report), use_container_width=True)
        st.markdown("**Rubric**")
        st.caption(
            "Fit score is calculated locally. It is a weighted audit of the draft, not a prediction of revenue."
        )
        for name, weight in WEIGHTS.items():
            st.text(f"{name}: {int(weight * 100)}%")
        rows = []
        for score in report.scores:
            for component in score.components:
                rows.append(
                    {
                        "ICP": score.icp_name,
                        "Input": component.name,
                        "Score": component.score,
                        "Weight": component.weight,
                        "Why": component.reason,
                    }
                )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    with source_tab:
        facts = report.extraction.explicit_facts
        st.markdown("**Explicit extracts**")
        st.caption("These strings were taken from the HTML. They are not model conclusions.")
        _show(f"Website name: {facts.company_name or 'Not found'}")
        st.markdown("**Descriptions**")
        _bullets(facts.meta_descriptions)
        st.markdown("**Headings**")
        _bullets(facts.headings)
        st.markdown("**Pricing snippets**")
        _bullets(facts.pricing_snippets)
        st.markdown("**Structured data**")
        _bullets(facts.structured_data)
        st.markdown("**Fetched pages**")
        for page in report.extraction.pages:
            with st.expander(f"{page.kind}: {page.final_url}"):
                _show(page.title)
                _show(page.text[:4000])


def _sidebar() -> None:
    settings = get_settings()
    st.sidebar.header("ICP Finder")
    if settings.has_api_key:
        st.sidebar.success("NVIDIA Build key loaded")
    elif not settings.env_file_exists:
        st.sidebar.error("Missing .env — copy .env.example to .env")
    else:
        st.sidebar.warning("Add a real NVIDIA_API_KEY to .env")
    st.sidebar.caption(f"Model: {settings.nvidia_model}")

    if st.sidebar.button("Test NVIDIA Connection", use_container_width=True):
        if not settings.has_api_key:
            st.sidebar.error("Add NVIDIA_API_KEY to .env first.")
        else:
            try:
                from services.nvidia_client import generate_response

                generate_response([{"role": "user", "content": "Respond with OK."}], max_tokens=10)
                st.sidebar.success("NVIDIA API connected successfully!")
            except Exception as exc:
                st.sidebar.error(f"Connection test failed: {exc}")

    st.sidebar.caption("Saved analyses stay in the local SQLite database.")
    records = list_analyses()
    if not records:
        st.sidebar.caption("No saved analyses yet.")
        return
    labels = [
        f"{str(record['created_at'])[:16]} · {record['company_name'] or 'Unknown'}"
        for record in records
    ]
    choice = st.sidebar.selectbox(
        "History", options=range(len(records)), format_func=lambda index: labels[index]
    )
    col_open, col_del = st.sidebar.columns(2)
    if col_open.button("Open", use_container_width=True):
        analysis_id = int(records[choice]["id"])
        loaded = get_report(analysis_id)
        if loaded is None:
            st.sidebar.error("That analysis could not be opened.")
        else:
            st.session_state["report"] = loaded
            st.session_state["report_id"] = analysis_id

    if col_del.button("Delete", use_container_width=True):
        deleted_id = int(records[choice]["id"])
        delete_analysis(deleted_id)
        if st.session_state.get("report_id") == deleted_id:
            st.session_state.pop("report", None)
            st.session_state.pop("report_id", None)
        st.sidebar.success("Analysis deleted.")
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="ICP Finder", page_icon="◎", layout="wide")
    st.title("ICP Finder")
    st.caption(
        "Read a public company website, separate stated facts from hypotheses, and draft ICPs a team can test."
    )
    _sidebar()

    settings = get_settings()
    if not settings.has_api_key:
        st.warning(
            "**Setup required:** create `icp-finder/.env` from `.env.example` and paste your NVIDIA Build API key. "
            "Get a key at [build.nvidia.com](https://build.nvidia.com/). "
            "Revoke any key that was ever committed to git."
        )

    with st.form("analyze"):
        url = st.text_input("Company website", placeholder="https://example.com")
        submitted = st.form_submit_button(
            "Analyze website",
            type="primary",
            disabled=not settings.has_api_key,
        )

    if submitted:
        with st.status("Analyzing the website...", expanded=True) as status:
            try:
                def progress(message: str) -> None:
                    status.write(message)

                report = build_report(url, progress)
                try:
                    st.session_state["report_id"] = save_report(report)
                except Exception:
                    logger.exception("Could not save the analysis")
                    st.session_state.pop("report_id", None)
                    st.warning("The analysis is shown below, but it could not be saved locally.")
                st.session_state["report"] = report
                status.update(label="Analysis complete", state="complete")
            except (ValidationError, ExtractionError, AIAnalysisError) as exc:
                status.update(label="Analysis stopped", state="error")
                st.error(str(exc))
            except Exception:
                logger.exception("Unexpected analysis failure")
                status.update(label="Analysis stopped", state="error")
                st.error("The analysis failed before it could finish. The terminal has the error detail.")

    report = st.session_state.get("report")
    if report is None:
        st.markdown("**What you get**")
        st.markdown(
            "- What the company appears to sell, with website facts marked separately from inferences.\n"
            "- Three ICP segments, each with evidence, assumptions, and a confidence score.\n"
            "- Decision-maker, influencer, and end-user personas for those segments.\n"
            "- Practical prospecting search filters for Apollo, LinkedIn Sales Navigator, and Clay.\n"
            "- An explainable fit score derived from the extracted evidence."
        )
        return
    _render_report(report)


if __name__ == "__main__":
    main()

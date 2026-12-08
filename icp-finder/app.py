"""FastAPI entrypoint for Vercel (and local API). Streamlit UI lives in streamlit_app.py."""

from __future__ import annotations

import html
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# On Vercel the filesystem is ephemeral — keep SQLite under /tmp.
if os.getenv("VERCEL") and not os.getenv("DATABASE_PATH"):
    os.environ["DATABASE_PATH"] = "/tmp/icp_finder.sqlite"

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse

from config import get_settings
from database.db import save_report
from models.schemas import EvidenceType, RoleType, profile_fields
from pipeline import build_report
from services.ai_analyzer import AIAnalysisError
from services.website_extractor import ExtractionError
from utils.validators import ValidationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("icp_finder.api")

app = FastAPI(title="ICP Finder", version="1.0.0")

EVIDENCE_LABELS = {
    EvidenceType.explicit: "Website fact",
    EvidenceType.hypothesis: "Hypothesis",
    EvidenceType.not_found: "Not found",
}
ROLE_LABELS = {
    RoleType.decision_maker: "Decision maker",
    RoleType.influencer: "Influencer",
    RoleType.end_user: "End user",
}


def _esc(value: object) -> str:
    return html.escape(str(value or "").strip() or "—")


def _page(body: str, *, title: str = "ICP Finder") -> str:
    settings = get_settings()
    key_note = "API key loaded" if settings.has_api_key else "Add NVIDIA_API_KEY in Vercel env vars"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{_esc(title)}</title>
  <style>
    :root {{
      --ink: #1a1f1c;
      --muted: #5c675f;
      --line: #d7ddd8;
      --bg: #f4f6f3;
      --panel: #ffffff;
      --accent: #1f6f6a;
      --warn: #8a4b12;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(1200px 500px at 10% -10%, #dfeee8 0%, transparent 55%),
        radial-gradient(900px 400px at 100% 0%, #e8e4d8 0%, transparent 50%),
        var(--bg);
      line-height: 1.5;
    }}
    main {{ max-width: 880px; margin: 0 auto; padding: 2.5rem 1.25rem 4rem; }}
    h1 {{ font-size: 2rem; margin: 0 0 0.35rem; letter-spacing: -0.03em; }}
    .lede {{ color: var(--muted); margin: 0 0 1.5rem; max-width: 40rem; }}
    .meta {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 1.25rem; }}
    form {{
      display: flex; gap: 0.6rem; flex-wrap: wrap;
      background: var(--panel); border: 1px solid var(--line);
      padding: 0.85rem; margin-bottom: 1.5rem;
    }}
    input[type=url] {{
      flex: 1 1 280px; border: 1px solid var(--line); padding: 0.75rem 0.9rem;
      font: inherit; background: #fafbfa;
    }}
    button {{
      border: 0; background: var(--accent); color: white; font: inherit;
      font-weight: 600; padding: 0.75rem 1.1rem; cursor: pointer;
    }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
    .card {{
      background: var(--panel); border: 1px solid var(--line);
      padding: 1.1rem 1.2rem; margin: 0.9rem 0;
    }}
    .card h2, .card h3 {{ margin: 0 0 0.55rem; font-size: 1.05rem; }}
    .pill {{
      display: inline-block; font-size: 0.75rem; padding: 0.15rem 0.45rem;
      border: 1px solid var(--line); color: var(--muted); margin-right: 0.35rem;
    }}
    .error {{ border-color: #c45c4a; color: #7a2e22; }}
    .warn {{ color: var(--warn); }}
    ul {{ margin: 0.3rem 0 0.6rem 1.1rem; padding: 0; }}
    a {{ color: var(--accent); }}
    .score {{ font-size: 1.6rem; font-weight: 700; color: var(--accent); }}
  </style>
</head>
<body>
  <main>
    <h1>ICP Finder</h1>
    <p class="lede">Paste a public company website. Get a draft Ideal Customer Profile with facts separated from guesses.</p>
    <p class="meta">{_esc(key_note)} · Model: {_esc(settings.nvidia_model)}</p>
    {body}
  </main>
</body>
</html>"""


def _form(url_value: str = "", *, disabled: bool = False) -> str:
    disabled_attr = "disabled" if disabled else ""
    return f"""
    <form method="post" action="/analyze">
      <input type="url" name="url" required placeholder="https://example.com"
             value="{_esc(url_value)}" {disabled_attr} />
      <button type="submit" {disabled_attr}>Analyze website</button>
    </form>
    <p class="meta">This can take 1–3 minutes. Only public http/https sites. Local Streamlit UI: <code>streamlit run streamlit_app.py</code></p>
    """


def _source_links(urls: list[str] | None) -> str:
    if not urls:
        return ""
    links = " · ".join(f'<a href="{_esc(u)}">{_esc(u)}</a>' for u in urls[:3] if u)
    return f" · {links}" if links else ""


def _bullets_html(items: list[str]) -> str:
    if not items:
        return "<p class='meta'>None listed.</p>"
    return "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in items) + "</ul>"


def _render_report_html(report) -> str:
    analysis = report.analysis
    parts: list[str] = [
        _form(report.input_url),
        f'<div class="card"><h2>{_esc(analysis.company_name.text)}</h2>',
        f'<p>{_esc(analysis.company_description.text)}</p>',
        f'<p class="meta">Analyzed {_esc(report.created_at)} · {_esc(report.input_url)}</p></div>',
    ]
    if report.warnings:
        warns = "".join(f"<li>{_esc(w)}</li>" for w in report.warnings)
        parts.append(f'<div class="card warn"><h3>Warnings</h3><ul>{warns}</ul></div>')

    parts.append('<div class="card"><h2>Company profile</h2>')
    for label, field in profile_fields(analysis):
        et = EVIDENCE_LABELS.get(field.evidence_type, str(field.evidence_type))
        source = _source_links(getattr(field, "source_urls", None))
        value = ", ".join(field.items) if hasattr(field, "items") else field.text
        parts.append(
            f'<p><strong>{_esc(label)}</strong> '
            f'<span class="pill">{_esc(et)}</span><br>{_esc(value)}{source}</p>'
        )
    parts.append("</div>")

    score_by_name = {s.icp_name: s for s in report.scores}
    for icp in report.icps:
        score = score_by_name.get(icp.name)
        overall = f"{score.overall}" if score else "—"
        who = (
            f"{icp.industry} · {icp.company_size} · {icp.employee_range}"
            + (f" · {icp.estimated_revenue_range}" if icp.estimated_revenue_range else "")
        )
        parts.append(
            f'<div class="card"><h2>{_esc(icp.name)}</h2>'
            f'<p class="score">Fit {overall}/100</p>'
            f'<p>{_esc(icp.why_relevant)}</p>'
            f'<p><strong>Who</strong><br>{_esc(who)}</p>'
            f'<p><strong>Business model</strong><br>{_esc(icp.business_model)}</p>'
        )
        if icp.reasons_to_buy:
            parts.append("<p><strong>Why buy</strong></p>")
            parts.append(_bullets_html(icp.reasons_to_buy))
        if icp.core_business_problems:
            parts.append("<p><strong>Problems</strong></p>")
            parts.append(_bullets_html(icp.core_business_problems))
        if icp.evidence:
            parts.append("<p><strong>Evidence</strong></p>")
            parts.append(_bullets_html(icp.evidence))
        if icp.assumptions:
            parts.append("<p><strong>Assumptions</strong></p>")
            parts.append(_bullets_html(icp.assumptions))
        if icp.platform_filters:
            pf = icp.platform_filters
            parts.append("<p><strong>Prospecting filters</strong></p>")
            for title, items in (
                ("Apollo", pf.apollo_filters),
                ("LinkedIn Sales Navigator", pf.linkedin_sales_navigator_filters),
                ("Clay", pf.clay_filters),
            ):
                if items:
                    parts.append(f"<p>{_esc(title)}</p>")
                    parts.append(_bullets_html(items))
        personas = [p for p in report.personas if p.icp_name == icp.name]
        if personas:
            parts.append("<p><strong>Personas</strong></p>")
            for persona in personas:
                role = ROLE_LABELS.get(persona.role_type, str(persona.role_type))
                parts.append(
                    f"<p><span class='pill'>{_esc(role)}</span> "
                    f"<strong>{_esc(persona.job_title)}</strong> "
                    f"({_esc(persona.department)} / {_esc(persona.seniority)})<br>"
                    f"{_esc(persona.evidence_basis)}</p>"
                )
        if score and score.summary:
            parts.append(f"<p class='meta'>{_esc(score.summary)}</p>")
        parts.append("</div>")

    parts.append(
        f'<div class="card"><h3>Disclaimer</h3><p class="meta">{_esc(report.disclaimer)}</p></div>'
    )
    return "".join(parts)


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "ok": True,
        "has_api_key": settings.has_api_key,
        "model": settings.nvidia_model,
    }


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    settings = get_settings()
    body = _form(disabled=not settings.has_api_key)
    if not settings.has_api_key:
        body = (
            '<div class="card error"><p>Set <code>NVIDIA_API_KEY</code> in Vercel '
            "Project → Settings → Environment Variables, then redeploy.</p></div>"
            + body
        )
    return HTMLResponse(_page(body))


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(url: str = Form(...)) -> HTMLResponse:
    settings = get_settings()
    if not settings.has_api_key:
        body = (
            '<div class="card error"><p>Missing NVIDIA_API_KEY.</p></div>'
            + _form(url, disabled=True)
        )
        return HTMLResponse(_page(body), status_code=503)
    try:
        report = build_report(url)
        try:
            save_report(report)
        except Exception:
            logger.exception("Could not save analysis")
        return HTMLResponse(_page(_render_report_html(report), title=f"ICP — {report.analysis.company_name.text}"))
    except (ValidationError, ExtractionError, AIAnalysisError) as exc:
        body = f'<div class="card error"><p>{_esc(exc)}</p></div>' + _form(url)
        return HTMLResponse(_page(body), status_code=400)
    except Exception as exc:
        logger.exception("Unexpected analysis failure")
        body = (
            '<div class="card error"><p>Analysis failed before it finished.</p>'
            f'<p class="meta">{_esc(type(exc).__name__)}: {_esc(exc)}</p></div>'
            + _form(url)
        )
        return HTMLResponse(_page(body), status_code=500)


@app.post("/api/analyze")
async def analyze_json(request: Request) -> JSONResponse:
    settings = get_settings()
    if not settings.has_api_key:
        return JSONResponse({"error": "NVIDIA_API_KEY is not configured"}, status_code=503)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Expected JSON body with url"}, status_code=400)
    url = str(payload.get("url", "")).strip()
    if not url:
        return JSONResponse({"error": "url is required"}, status_code=400)
    try:
        report = build_report(url)
        try:
            save_report(report)
        except Exception:
            logger.exception("Could not save analysis")
        return JSONResponse(report.model_dump(mode="json"))
    except (ValidationError, ExtractionError, AIAnalysisError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        logger.exception("Unexpected analysis failure")
        return JSONResponse({"error": "Analysis failed"}, status_code=500)

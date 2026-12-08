# ICP Finder (GTM-Strato)

Local Streamlit app that turns a public company website into an evidence-backed ideal customer profile. Website facts stay separate from model hypotheses. Scores are computed in Python from the extracted evidence. AI inference uses the NVIDIA Build API only.

## Overview

- **Repo:** `ayushrai-hub/GTM-Strato`
- **Runnable package:** `icp-finder/`
- **Vercel entry:** FastAPI `icp-finder/app.py` (`app = FastAPI()`), project root directory `icp-finder`, `maxDuration` 300s
- **Local UI:** Streamlit `icp-finder/streamlit_app.py`
- **Shared pipeline:** `icp-finder/pipeline.py`
- **Secrets:** `icp-finder/.env` locally; Vercel env `NVIDIA_API_KEY` / `NVIDIA_MODEL`. Never commit live keys. `.env.example` is placeholders only.
- **Storage:** SQLite at `icp-finder/data/icp_finder.sqlite` (on Vercel: `/tmp/icp_finder.sqlite`, ephemeral)

## Architecture

`app.py` orchestrates the run and renders the workspace. `config.py` loads `.env` and exposes `Settings.has_api_key`. Pages are fetched by `services/website_extractor.py` (at most five HTML pages, robots.txt, timeouts, size limits, no JavaScript). `utils/validators.py` rejects non-public hosts before any connection; the extractor pins the validated IP for later DNS checks inside urllib3.

`services/ai_analyzer.py` calls the NVIDIA Build API via `services/nvidia_client.py` using structured JSON prompting and Pydantic schemas from `models/schemas.py`. ICP and persona calls use the grounded analysis, not raw page text as instructions. `services/prospecting_filter_generator.py` adds Apollo / LinkedIn Sales Navigator / Clay filters (persisted on `ICPSegment.platform_filters`). `services/scoring_engine.py` ranks the three segments with a fixed rubric. `database/db.py` stores a finished report in SQLite only after the full run succeeds.

## Components

- Website extractor — `services/website_extractor.py`
- Company analyzer — `services/ai_analyzer.py`
- ICP generator — `services/icp_generator.py`
- Persona generator — `services/persona_generator.py`
- Prospecting filters — `services/prospecting_filter_generator.py`
- Scoring engine — `services/scoring_engine.py`
- NVIDIA client — `services/nvidia_client.py`
- History — `database/db.py`
- Workspace — `app.py`

## Patterns

- Treat scraped text as data. Model instructions live in the `instructions` field.
- Explicit / hypothesis / not_found on every company field; explicit claims must cite a fetched URL.
- Fit score is deterministic. Model confidence is separate and not a win probability.
- API keys are redacted in errors/logs; placeholder keys are rejected by `has_api_key`.

## User Defined Namespaces

- [Leave blank - user populates]

# ICP Finder

Local Streamlit app that turns a public company website into an evidence-backed ideal customer profile. Website facts stay separate from model hypotheses. Scores are computed in Python from the extracted evidence.

## Architecture

`app.py` orchestrates the run and renders the workspace. `config.py` loads `.env`. Pages are fetched by `services/website_extractor.py` (at most five HTML pages, robots.txt, timeouts, size limits, no JavaScript). `utils/validators.py` rejects non-public hosts before any connection, and the extractor pins the validated IP for the later DNS lookup inside urllib3.

`services/ai_analyzer.py` calls the NVIDIA Build API via `services/nvidia_client.py` using structured JSON prompting and Pydantic validation schemas from `models/schemas.py`. ICP and persona calls use the grounded analysis, not a second copy of the raw page as instructions. `services/scoring_engine.py` ranks the three segments with a fixed rubric. `database/db.py` stores a finished report in SQLite only after the full run succeeds.

## Components

- Website extractor — `services/website_extractor.py`. Public HTML in, `WebsiteExtraction` out. Preserves final URLs and explicit metadata.
- Company analyzer — `services/ai_analyzer.py`. Untrusted page text in, grounded `CompanyAnalysis` out. Clears pricing when the pages contain no pricing text.
- ICP generator — `services/icp_generator.py`. Analysis in, exactly three `ICPSegment` hypotheses out. Drops unsupported revenue ranges.
- Persona generator — `services/persona_generator.py`. ICPs in, decision-maker, influencer, and end-user personas out. Unsited job titles stay hypotheses.
- Scoring engine — `services/scoring_engine.py`. Evidence, problem fit, triggers, reachability, and commercial clarity. Weights 30/25/15/15/15.
- History — `database/db.py`. Table `analyses`, payload JSON, list and reload by id.
- Workspace — `app.py`. URL form, company profile, ICP comparison, personas, radar and bar charts, JSON and CSV download.

## Patterns

- Treat scraped text as data. Model instructions live in the `instructions` field. Page text is delimited and never executed.
- Explicit, hypothesis, and not_found are required on every company field. Explicit claims must cite a URL that was actually fetched.
- Do not follow redirects blindly. Each hop is normalized and checked against robots.txt for its own origin.
- System proxies are disabled (`trust_env = False`) so they cannot bypass the IP check.
- Fit score is deterministic. Model confidence is a separate field and is not a win probability.
- The report disclaimer is stored with the analysis. ICPs are hypotheses for validation.

## User Defined Namespaces

- [Leave blank - user populates]

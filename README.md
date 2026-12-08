# GTM-Strato — ICP Finder

Paste a company website. Get a draft Ideal Customer Profile you can actually check.

This is a research starting point for sales/marketing. It is not finished market research, not customer interviews, and not a win-rate tool.

---

## What exists

A local Streamlit app in `icp-finder/` that:

1. Reads up to 5 public pages from a company site
2. Separates **website facts** from **model guesses**
3. Drafts **3 ICP segments**, buyer personas, and prospecting filters (Apollo / LinkedIn Sales Navigator / Clay)
4. Scores those segments with a **local Python rubric** (not another opaque AI score)
5. Saves finished runs in a local SQLite file so you can reopen them

---

## Why it exists

GTM teams need an ICP fast. Doing that by hand from a website is slow, and AI tools often mix “what the site said” with “what the model invented.”

This project exists to make that split visible: facts stay facts, hypotheses stay labeled, scores are explainable.

---

## How a run works

```text
You paste a public https URL
        ↓
URL checks (public only — no localhost, no private IPs)
        ↓
Fetch up to 5 HTML pages (robots.txt, timeouts, size limits, no JavaScript)
        ↓
NVIDIA Build API drafts:
  - company profile
  - 3 ICP segments
  - personas
  - prospecting filters
        ↓
Local scoring (Evidence 30% · Problem fit 25% · Triggers 15% · Reach 15% · Commercial 15%)
        ↓
Save to SQLite and show the report in the UI
```

| Piece | File |
|-------|------|
| UI + orchestration | `icp-finder/app.py` |
| Settings / `.env` | `icp-finder/config.py` |
| URL safety | `icp-finder/utils/validators.py` |
| Website fetch | `icp-finder/services/website_extractor.py` |
| NVIDIA calls | `icp-finder/services/nvidia_client.py` |
| Company / ICP / personas / filters | `icp-finder/services/*.py` |
| Fit score | `icp-finder/services/scoring_engine.py` |
| History | `icp-finder/database/db.py` |

---

## What we are fixing

| Issue | Status |
|-------|--------|
| **API key leaked in git** | A real `NVIDIA_API_KEY` was committed in `icp-finder/.env.example` on `main`. That key must be **revoked**. Use a **new** key in local `.env` only. Never put real keys in `.env.example`. |
| Placeholder / missing key UX | App blocks Analyze until a real key is in `.env`. Sidebar shows clear setup state. |
| Prospecting filters dropped on reload | Filters now persist with the report (no longer stripped on save). |
| Flaky UI tests | AppTest timeouts raised; invalid-URL test sets a fake key so the form can submit. |
| Deploy story | **Vercel** runs the FastAPI app in `icp-finder/app.py` (HTML + `/api/analyze`). Local rich UI is still Streamlit via `streamlit_app.py`. |

---

## Setup (local)

Need: Python 3.11+, and an NVIDIA Build API key from [build.nvidia.com](https://build.nvidia.com/) (sign in → pick a model → **Get API Key**).

```bash
cd icp-finder
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt
cp .env.example .env
```

Edit `icp-finder/.env`:

```bash
NVIDIA_API_KEY=nvapi-YOUR-NEW-KEY
NVIDIA_MODEL=nvidia/nemotron-3.5-bolt-e4b
```

Start:

**Streamlit (local workspace):**

```bash
streamlit run streamlit_app.py
# or: ./run.sh
```

Open http://localhost:8501.

**FastAPI (same code Vercel runs):**

```bash
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000.

### Deploy on Vercel

- Project root directory: `icp-finder`
- Entrypoint: `app.py` exports FastAPI `app`
- Set env vars: `NVIDIA_API_KEY`, optional `NVIDIA_MODEL`
- `vercel.json` sets `maxDuration` to 300s (analysis can take a while)

---

## How to read a result

| Label | Meaning |
|-------|---------|
| Website fact | Found on a fetched page; URL cited |
| Hypothesis | Model inference — still needs a human |
| Not found | Pages did not contain it |
| Model confidence | How directly the site supports that segment — **not** a win rate |
| Fit score | Local 0–100 from the rubric above |
| Prospecting filters | Search criteria for Apollo, LinkedIn Sales Navigator, Clay |

---

## Tests

```bash
cd icp-finder
source .venv/bin/activate
pytest tests/ -v --ignore=tests/test_nvidia_integration.py
```

Live NVIDIA tests (needs a real key):

```bash
pytest tests/test_nvidia_integration.py -v
```

---

## Safety limits

- Public `http`/`https` on ports 80/443 only
- Private / loopback / link-local / reserved IPs rejected (including after redirects)
- System HTTP proxies ignored so they cannot skip IP checks
- `robots.txt` respected; no JavaScript execution
- Response size and time limited
- API keys redacted in logs/errors; never shown in the UI
- `.env` is gitignored — do not commit it

---

## Loom / demo notes

For a short walkthrough: what problem → paste a public URL → show facts vs hypotheses → show 3 ICPs + score → show prospecting filters.

Demo on the Vercel URL (FastAPI UI) or local Streamlit for history/charts.

---

## Disclaimer

Output is AI draft grounded in public website text. Check assumptions before you change targeting, messaging, or spend.

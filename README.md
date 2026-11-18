# GTM-Strato — ICP Finder

ICP Finder reads a public company website and drafts an ideal customer profile a go-to-market team can test. It keeps text found on the site separate from model hypotheses, then scores candidate segments with a local rubric.

The output is a starting point for discovery. It is not verified market research.

## AI Infrastructure: NVIDIA Build API

All AI inference operations in this product are powered exclusively by the **NVIDIA Build API** (`https://integrate.api.nvidia.com/v1`).

### How to Obtain and Configure an NVIDIA Build API Key

1. Visit [NVIDIA NIM / Build](https://build.nvidia.com/) and sign in with your NVIDIA account.
2. Select any model (e.g. `nvidia/nemotron-3.5-bolt-e4b`) and click **Get API Key**.
3. Generate your API key (starting with `nvapi-...`).
4. Set the key and desired model in your `.env` file or export them in your shell:

```bash
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_MODEL=nvidia/nemotron-3.5-bolt-e4b
```

## Setup and Running

Python 3.11 or newer:

```bash
cd icp-finder
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your NVIDIA_API_KEY
```

Start the Streamlit application:

```bash
streamlit run app.py
```

Enter a public `http` or `https` URL. The app reads up to five pages, queries NVIDIA Build for a company profile, three distinct ICPs, buyer personas, and platform prospecting filters (Apollo, LinkedIn Sales Navigator, Clay), then saves the run in `data/icp_finder.sqlite`.

## How to Read a Result

- **Website fact** — the field is supported by a page that was fetched, and the report cites that URL.
- **Hypothesis** — the model inferred it. It still needs human verification.
- **Not found** — the pages did not contain it. Pricing is forced to this state when no pricing text was extracted.
- **Model confidence** — how directly the model thinks the website supports that segment. It is not a win rate.
- **Fit score** — a deterministic local 0–100 score: Evidence (30%), Problem Fit (25%), Buying Triggers (15%), Reachability (15%), and Commercial Clarity (15%).
- **Prospecting Filters** — search filters tailored for Apollo.io, LinkedIn Sales Navigator, and Clay.

## Automated Testing

Run all unit and integration tests using pytest:

```bash
pytest tests/ -v
```

To run real NVIDIA Build API integration tests:

```bash
pytest tests/test_nvidia_integration.py -v
```

## Limits and Safety

- Only public `http` and `https` URLs on ports 80 and 443 are fetched.
- DNS answers are checked before each request, including after redirects. Private, loopback, link-local, and reserved addresses are rejected.
- System HTTP proxies are ignored so a proxy cannot bypass IP verification.
- `robots.txt` is respected.
- JavaScript on the page is never executed.
- Responses are size-limited and time-limited.
- Website text is delivered as delimited untrusted data to the model.
- API keys are never logged, displayed in the UI, or committed to source control.

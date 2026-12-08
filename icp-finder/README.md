# ICP Finder (app package)

- **Vercel / API:** `app.py` (FastAPI — exports `app`)
- **Local Streamlit UI:** `streamlit_app.py`
- **Shared pipeline:** `pipeline.py`

Full story: [../README.md](../README.md)

## Quick start (Streamlit)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
cp .env.example .env
# Put NVIDIA_API_KEY in .env (never commit it)
streamlit run streamlit_app.py
# or: ./run.sh
```

## FastAPI (Vercel entrypoint)

```bash
uvicorn app:app --reload --port 8000
```

Vercel project root should be `icp-finder`. Set `NVIDIA_API_KEY` in Vercel env vars.

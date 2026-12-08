# ICP Finder (app package)

Runnable Streamlit app for **GTM-Strato**.

Full story (what / why / flow / fixes): [../README.md](../README.md)

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Put a NEW NVIDIA_API_KEY in .env (never commit it)
streamlit run app.py
```

Or: `./run.sh`

App: http://localhost:8501

Get a key: https://build.nvidia.com/ → model → Get API Key

If an old key was ever committed to git, revoke it and use a new one.

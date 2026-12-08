# CaseScout

Research tool that finds and organizes real court cases from public sources for attorney review.

> **Not legal advice:** CaseScout is a research tool that surfaces real cases for a licensed attorney to evaluate; it does not provide legal advice.

## Development setup

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in API keys
pre-commit install
pytest -m "not ml and not live"
```

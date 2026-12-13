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

Run `pytest -m live` for live tests; they require a CourtListener API token.

## Building the local corpus

The real ingest (bge embeddings + Chroma) needs the `[ml]` extra, which CI does not install:

```bash
pip install -e ".[ml]"
python -m casescout.ingest --dry-run             # print the search plan; no network
python -m casescout.ingest --limit 20            # ingest up to 20 clusters (budgeted, resumable)
python -m casescout.ingest --seeds my_seeds.toml # custom operator seeds (see src/casescout/ingest/seeds.toml)
```

Without `[ml]`, set `CASESCOUT_EMBEDDER=hashing CASESCOUT_VECTOR_STORE=memory` for a lexical-only
demo run (vectors are not persisted). Runs stop cleanly when the daily CourtListener budget is used
up; run again later to resume.

## Configuration

Use `.env.example` as a template. Put secrets in `.env`, which Git ignores; never commit it.

- `COURTLISTENER_API_TOKEN`: [CourtListener API token](https://www.courtlistener.com/profile/api-token/).
- `GOVINFO_API_KEY`: [govinfo API key](https://www.govinfo.gov/api-signup), used starting in Step 3.
- `ANTHROPIC_API_KEY`: API key for the default analysis provider.
- `OPENAI_API_KEY`: API key if using the alternative analysis provider.
- `CASESCOUT_LLM_PROVIDER`: Analysis provider.
- `CASESCOUT_LLM_MODEL`: Analysis model.
- `CASESCOUT_EMBEDDING_MODEL`: Model used to embed text for retrieval.
- `CASESCOUT_DATA_DIR`: Local data directory.
- `CASESCOUT_LOG_LEVEL`: Logging level.
- `CASESCOUT_HF_CACHE_PATH`: Hugging Face model cache (default `data/hf_cache`).
- `CASESCOUT_EMBEDDER`: `bge` (default) or `hashing` (stdlib-only, for tests and demos).
- `CASESCOUT_VECTOR_STORE`: `chroma` (default, persistent) or `memory` (not persisted).
- `CASESCOUT_METADATA_DB_PATH`, `CASESCOUT_CHROMA_PATH`: Override the corpus SQLite and Chroma locations.
- `CASESCOUT_REMOTE_SEARCH_ENABLED`: Live CourtListener search at query time is off by default (`false`).
- `CASESCOUT_ENABLE_COMPARE`: Registers `POST /compare` (CaseScout vs a naive RAG baseline, failure counts only). Off by default; the route is a 404 when off.
- `CASESCOUT_BASELINE_TOP_K`, `CASESCOUT_BASELINE_MAX_TOKENS`: The baseline's retrieval size (10) and output cap (2048).
- `CASESCOUT_CL_PER_MINUTE`: CourtListener requests allowed per minute.
- `CASESCOUT_CL_PER_HOUR`: CourtListener requests allowed per hour.
- `CASESCOUT_CL_PER_DAY`: CourtListener requests allowed per day.
- `CASESCOUT_CL_QUERY_RESERVE`: Daily CourtListener requests reserved for queries.
- `CASESCOUT_CL_LOOKUP_PER_MINUTE`: Citations allowed per minute for Citation Lookup.
- `CASESCOUT_CL_QUERY_MAX_WAIT`: Maximum wait for query-time budget, in seconds.
- `CASESCOUT_HTTP_CACHE_PATH`: Override the HTTP cache SQLite path.
- `CASESCOUT_API_BUDGET_PATH`: Override the API budget SQLite path.
- `CASESCOUT_HTTP_MAX_RESPONSE_BYTES`: Decoded response size limit, in bytes.
- `CASESCOUT_HTTP_MAX_OPINION_BYTES`: Decoded opinion response size limit, in bytes.
- `CASESCOUT_HTTP_CACHE_MAX_BYTES`: HTTP cache quota, in bytes.

## Data sources & attribution

Case law comes from [CourtListener](https://www.courtlistener.com/), a service of Free Law Project.
CaseScout's analysis is not produced, endorsed, or verified by Free Law Project. Verify results
against primary sources.

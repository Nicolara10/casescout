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

## Privacy and egress: two separate claims

CaseScout keeps two statements apart, because only one of them is a guarantee about where text goes.

1. **Sources (strong, enforced and tested).** With `CASESCOUT_LOCAL_ONLY_SOURCES=true` (the
   default), *answering a question makes no network request to CourtListener, govinfo, or any other
   case-law or statute source.* Query-time source clients are cache-only (their network layer
   refuses to send), the app refuses to start if this is combined with remote search or inbound
   expansion, and federal statute text is read from a local store. Building the corpus (ingest)
   still uses the network; it is driven by your seeds and by what the corpus cites, never by a
   matter.
2. **Model provider (disclosure, not a guarantee of confidentiality).** *Your description and
   excerpts of opinions are sent to the model provider you configure*
   (`CASESCOUT_LLM_PROVIDER`). CaseScout turns off the provider SDK's own logging and tracing, so
   this app does not write that text to logs or export it as telemetry, and it silences the HTTP
   libraries' loggers. The provider's own retention terms apply, and local-only sources does not
   change this. The destination is pinned: the prompt goes only to `https://api.anthropic.com`
   (an explicit base URL; `ANTHROPIC_BASE_URL`, ambient proxy variables and HTTP redirects are
   never honoured). Do not read local-only sources as "your text never leaves this machine".

If you run the API under a server or proxy, leave raw request URLs out of its access log (for
uvicorn, `--no-access-log`): the page no longer puts your description in a URL, but a default access
log records whatever URL a client sends. Do not use the page with scripting disabled for anything but
reading it; it needs JavaScript to run a search.

The serving process loads the embedding model offline, so provision it first with an ingest run
(`python -m casescout.ingest`, which may download it); it then never contacts Hugging Face.

Statutes in local-only mode come from the local store. Fill it after ingesting opinions:

```bash
python -m casescout.ingest statutes --limit 200   # stores the U.S. Code sections your corpus cites
```

After upgrading the statute parser (a new `parser` stamp, e.g. v2 to v3) re-run that command: older
stored statutes read as absent until they are fetched again.

Attribution (which text counts as the court's own writing) is versioned. After upgrading,
recompute it from the stored text. This makes no network request and does not re-embed:

```bash
python -m casescout.ingest reattribute   # recompute attribution, clear affected stance-cache rows
```

Until it runs, opinions stored by an older version show no passage (they fail closed).

Each statute is shown with its edition and the date it is current through; when govinfo gave no
such date the response says the currency is unknown.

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
- `CASESCOUT_LOCAL_ONLY_SOURCES`: On by default (`true`). Answering a question contacts no case-law or statute source; see "Privacy and egress" above. Must be `false` to enable the next option (the app refuses to start otherwise).
- `CASESCOUT_REMOTE_SEARCH_ENABLED`: Live CourtListener search at query time is off by default (`false`). Only vocabulary phrases and the public court list are sent, never dates the model derived.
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

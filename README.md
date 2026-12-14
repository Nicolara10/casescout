# CaseScout

A Florida and federal legal-precedent research assistant. You describe a situation and say which
side you are on; CaseScout returns two lists of **real, stored court cases**: ones that may help you,
and ones the opposing side may cite. Each case shows an exact excerpt from the court's own opinion,
a labelled model assessment of which side the excerpt appears to favor, and a binding-status note
for the court you select. It is agentic retrieval-augmented generation (RAG) built so that the model
can rank and label cases but can never put an invented case, citation, or quote in front of you.

> **Not legal advice.** CaseScout is a research tool that surfaces real cases for a licensed
> attorney to evaluate; it does not provide legal advice. Every response and the page itself carry
> this disclaimer. Verify every authority before relying on it.

**Status.** Built and tested end to end **offline** (a scripted model over a synthetic corpus).
It has **never been run against a real model provider, real case law, or a real matter**, and its
binding-doctrine tables are **pending review by a Florida attorney**. Read
[`docs/PRE_LIVE_CHECKLIST.md`](docs/PRE_LIVE_CHECKLIST.md) before real use.

## Scope and limits

| In scope | Not in scope |
| --- | --- |
| Case law from `scotus`, `ca11`, `flnd`, `flmd`, `flsd`, `fla`, `fladistctapp`, plus `ca5` **filed before 1981-10-01** | Any other court (including Florida circuit and county courts) |
| U.S. Code text (federal statutes) via govinfo, for sections your corpus cites | Florida statute text; a citator; legal conclusions or drafting |
| A single user on one machine, using the CourtListener free tier | Multi-user or hosted deployment; there is **no authentication** |

Limits to know about:

* **The corpus is only what you ingest.** The free CourtListener tier allows about 100 ingest calls a
  day, so the corpus is small and grows slowly. An empty list means "nothing in *your* corpus", not
  "no such precedent exists".
* **Many opinions show no passage.** A passage is shown only from a writing the source filed as its own
  court-authored record. Post-2018 scraped opinions and all unpublished Florida DCA and 11th Circuit
  opinions arrive as one undifferentiated record, so they are listed but show no excerpt (the response
  says passages were withheld).
* **Good-law is a heuristic, not a citator.** Check Shepard's or KeyCite.
* **The model's stance is an opinion.** See the safety model below.

## Safety model

**1. Two egress claims, kept separate.** Only the first is a guarantee about where text goes.

1. **Sources (strong, enforced and tested).** With `CASESCOUT_LOCAL_ONLY_SOURCES=true` (the
   default), *answering a question makes no network request to CourtListener, govinfo, or any other
   case-law or statute source.* Query-time source clients are cache-only (their network layer refuses
   to send), the app refuses to start if this is combined with remote search or inbound expansion, and
   federal statute text is read from a local store. Building the corpus (ingest) still uses the
   network; it is driven by your seeds and by what the corpus cites, never by a matter.
2. **Model provider (disclosure, not a guarantee of confidentiality).** *Your description and
   excerpts of opinions are sent to the model provider you configure*
   (`CASESCOUT_LLM_PROVIDER`). CaseScout turns off the provider SDK's own logging and tracing, so
   this app does not write that text to logs or export it as telemetry, and it silences the HTTP
   libraries' loggers. The provider's own retention terms apply, and local-only sources does not
   change this. The destination is pinned: the prompt goes only to `https://api.anthropic.com`
   (an explicit base URL; `ANTHROPIC_BASE_URL`, ambient proxy variables and HTTP redirects are
   never honoured). Do not read local-only sources as "your text never leaves this machine".

**2. Fail closed.** When the system is unsure it withholds rather than guesses:

* **No invented authority.** A case appears only if it is a stored case. A quote appears only if it
  occurs word for word inside a stored writing that the source typed as the court's own opinion (the
  check is on text, so it proves the words are there, not that the court adopted them). Model free
  text never reaches the response.
* **Never a dissent as the holding, as far as the source's labels are accurate.** A dissent,
  concurrence, syllabus, or unidentified writing is never shown as the court's holding: text is
  shown only from a record the source typed as the court's lead or unanimous opinion (a plurality only
  with a plurality label), and a record that cannot be proven is metadata-only. **This rests on the
  source's writing-type labels.** The labels on older records are machine-derived and have not yet
  been verified against real data (see [the pre-live checklist](docs/PRE_LIVE_CHECKLIST.md), item
  A4), so a mislabelled record is only as trustworthy as its label, although the word-for-word quote
  check still runs on top.
* **"Binding" only with a court you choose.** No binding, presumptively-followed, or persuasive label
  is stated unless you select your court from a list. A court the model merely inferred counts as
  not selected (the label is then "could not be determined").
* **Verified excerpt vs model assessment.** Code can prove one thing: the excerpt's text appears word
  for word in the court's opinion. It cannot prove the court *adopted* that proposition (courts quote
  arguments in order to reject them). So each card has two visibly separate parts: the **verified
  excerpt**, and a **model assessment (not verified)** of which side it appears to favor. The columns
  read "May help you (model-assessed)" and "Opposing side may cite (model-assessed)". Excerpts that
  look like a party's argument, a rejected position, or a hypothetical are flagged and ranked down,
  never silently dropped.
* **Uncertainty is a valid answer.** Empty lists, UNKNOWN and UNDETERMINED are normal outputs.

**3. The doctrine is pending review.** The binding tables encode a design reading of Florida and
federal stare decisis (*Pardo*, *Erie*, prior-panel, *Bonner*). They have **not** been checked by a
Florida attorney. Until they are, do not rely on a binding label.

## Install

Python 3.11 or newer.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Offline quickstart (no key, no network)

Everything here runs with no API key and makes no network request. The corpus is **synthetic** (every
case, name, and citation is invented) and the "model" is a script, so you see the real pipeline and the
real output shape, not real law.

```bash
# 1. One research query, end to end. Prints the verified-excerpt / model-assessment cards.
python scripts/demo.py
python scripts/demo.py --forum none          # no court selected: nothing is called "binding"
python scripts/demo.py --list                # other scenarios you can pick with --scenario
python scripts/demo.py --json                # the full ResearchResponse as JSON

# 2. The eval scorecard: 27 scenarios plus the "no dissent leaks" gate, written to data/evals/<stamp>/.
python -m casescout.evals
#   PASS 27/27 -> data/evals/<timestamp>   (then the attribution-gate summary; exit status 0)

# 3. The test suite (offline; CI runs exactly this).
pytest -m "not ml and not live"
```

The scorecard proves **invariants** hold on the synthetic corpus (no fabricated authority, no leaked
text, no dissent as a holding, no unselected-court binding). It does not measure model quality;
that needs a live run. See [`suites/README.md`](suites/README.md).

## Real use (needs credentials)

Not run in this repository's tests or demo. Do the [pre-live checklist](docs/PRE_LIVE_CHECKLIST.md)
first; step 3 below spends money and sends your text to the model provider.

```bash
pip install -e ".[ml]"                        # embedding model + Chroma (CI does not install these)
cp .env.example .env                          # then fill in the keys below; .env is git-ignored
```

* `COURTLISTENER_API_TOKEN`: a free [CourtListener API token](https://www.courtlistener.com/profile/api-token/) (ingest).
* `GOVINFO_API_KEY`: a free [govinfo / api.data.gov key](https://www.govinfo.gov/api-signup) (statute preload).
* `ANTHROPIC_API_KEY`: a **billed** API key (separate from any chat subscription). Set a spend limit in the provider console first.

```bash
# 1. Build the corpus (budgeted, resumable; run again later to continue).
python -m casescout.ingest --dry-run          # print the search plan; no network, no key needed
python -m casescout.ingest --limit 20         # ingest up to 20 clusters (needs the token)
python -m casescout.graph                     # the free local citation edges (no network)
python -m casescout.ingest statutes --limit 200   # store the U.S. Code sections your corpus cites

# 2. Serve it, on this machine only.
python -m casescout.serve                     # http://127.0.0.1:8000 (needs the key)
```

`python -m casescout.serve` binds `127.0.0.1` and has the access log **off** (uvicorn's default log
records the raw request URL). A non-loopback `--host` is **refused**: there is no authentication
yet, so the app must not be reachable beyond this machine. `--host localhost` is rewritten to
`127.0.0.1` (no name is resolved). Use `--port` to change the port.

Notes:

* The serving process loads the embedding model **offline**, so provision it first with an ingest
  run (`python -m casescout.ingest`, which may download it once); it then never contacts Hugging Face.
* The page needs JavaScript to run a search; do not use it with scripting disabled for anything but reading.
* After upgrading, recompute attribution from the stored text (no network, no re-embedding):
  `python -m casescout.ingest reattribute`. It works on a plain `[dev]` install: it needs no embedding
  model, and refreshes vector metadata only when a persisted Chroma collection exists and can be opened
  (otherwise it says so and still updates attribution; `--skip-vectors` always skips it). Until it
  runs, opinions stored by an older version show no passage (they fail closed). After a statute-parser upgrade, re-run `ingest statutes`; older stored
  statutes read as absent. Each statute shows its edition and the date it is current through, or says
  the currency is unknown.
* Without the `[ml]` extra you can ingest with `CASESCOUT_EMBEDDER=hashing CASESCOUT_VECTOR_STORE=memory`
  for a lexical-only run, but the memory vector store is not persisted, so it is a smoke test, not a corpus.
* Custom seeds: `python -m casescout.ingest --seeds my_seeds.toml` (see `src/casescout/ingest/seeds.toml`).

## Tests and the scorecard

```bash
pytest -m "not ml and not live"        # offline suite (the default CI run)
pytest -m ml                           # needs the [ml] extra: real bge + Chroma contract tests
pytest -m live                         # hits real APIs; needs the credentials above (billed)
python -m casescout.evals              # offline scorecard (exit 0 pass, 1 a scenario failed, 2 bad usage)
python -m casescout.evals --mode live  # real model over the synthetic corpus; billed; needs ANTHROPIC_API_KEY
pre-commit install && pre-commit run --all-files   # ruff + black
```

## Configuration

Use `.env.example` as a template. Put secrets in `.env`, which Git ignores; never commit it.

- `COURTLISTENER_API_TOKEN`, `GOVINFO_API_KEY`, `ANTHROPIC_API_KEY`: credentials (see above). `OPENAI_API_KEY` is read only if an alternative provider is added.
- `CASESCOUT_LLM_PROVIDER` (`anthropic`, or `fake` for an empty scripted provider used by tests), `CASESCOUT_LLM_MODEL`, `CASESCOUT_LLM_MAX_TOKENS`.
- `CASESCOUT_LOCAL_ONLY_SOURCES`: on by default (`true`). Answering a question contacts no case-law or statute source; see "Safety model". It must be `false` before the next option can be enabled (the app refuses to start otherwise).
- `CASESCOUT_REMOTE_SEARCH_ENABLED`: live CourtListener search at query time, off by default. Only vocabulary phrases and the public court list are sent, never dates or courts the model derived.
- `CASESCOUT_ENABLE_COMPARE`: registers `POST /compare` (CaseScout vs a naive RAG baseline; failure counts only). Off by default; the route is a 404 when off. `CASESCOUT_BASELINE_TOP_K`, `CASESCOUT_BASELINE_MAX_TOKENS` tune the baseline.
- `CASESCOUT_API_MAX_CONCURRENT_RESEARCH`: concurrent `/research` runs allowed (default 2; more get a 429).
- Per-request budgets: `CASESCOUT_MAX_ITERATIONS`, `CASESCOUT_REQUEST_LLM_CALLS_BUDGET`, `..._LLM_INPUT_TOKENS_BUDGET`, `..._LLM_OUTPUT_TOKENS_BUDGET`, `..._CL_CALLS_BUDGET`, `..._LOOKUP_CALLS_BUDGET`, `..._WALL_CLOCK_SECONDS`.
- `CASESCOUT_LLM_TIMEOUT_SECONDS`, `CASESCOUT_LLM_TRANSPORT_RETRIES`: model-client limits (see the checklist: these are not a hard spend cap).
- `CASESCOUT_EMBEDDING_MODEL`, `CASESCOUT_EMBEDDER` (`bge` default, or `hashing`), `CASESCOUT_VECTOR_STORE` (`chroma` default, or `memory`), `CASESCOUT_DATA_DIR`, `CASESCOUT_LOG_LEVEL`.
- `CASESCOUT_METADATA_DB_PATH`, `CASESCOUT_CHROMA_PATH`, `CASESCOUT_HF_CACHE_PATH`, `CASESCOUT_HTTP_CACHE_PATH`, `CASESCOUT_API_BUDGET_PATH`: override file locations (default under `CASESCOUT_DATA_DIR`).
- `CASESCOUT_CL_PER_MINUTE`, `_PER_HOUR`, `_PER_DAY`, `_QUERY_RESERVE`, `_LOOKUP_PER_MINUTE`, `_QUERY_MAX_WAIT`: CourtListener budget (free-tier defaults 5 / 50 / 125, with 25 a day reserved for queries). `CASESCOUT_GOVINFO_PER_HOUR`, `CASESCOUT_GOVINFO_WWW_PER_MINUTE`: govinfo budget.
- `CASESCOUT_HTTP_MAX_RESPONSE_BYTES`, `CASESCOUT_HTTP_MAX_OPINION_BYTES`, `CASESCOUT_HTTP_CACHE_MAX_BYTES`: response size limits and cache quota, in bytes. Compressed responses are refused, so the wire size equals the decoded size.

## How the code is laid out

A request flows plan, retrieve, expand, classify, rerank, verify, assemble; the model never sees a
tool, a free-text output field, or more than one case per call. The full design, the rules each layer
may and may not import, and the reasons behind them are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

| Package | What it does |
| --- | --- |
| `domain` | Pure types, court registry, vocabulary, the single attribution gate, fixed response templates |
| `sources` | CourtListener and govinfo clients behind a read-only allowlist, cache, and budget |
| `ingest`, `store` | Seeds to cleaned, per-writing attributed, chunked, embedded rows in SQLite (+ FTS5) and Chroma |
| `retrieval`, `graph` | Hybrid retrieval with hard filters; citation graph, expansion, good-law heuristic |
| `llm`, `analysis` | The model wrapper and the steps around it: issue extraction, stance, quote verification, binding, rank, the pure verifier |
| `agent` | The research loop, per-request budgets, self-check, assembly from stored data |
| `composition`, `api`, `serve`, `web/static` | Wiring, the FastAPI app and page, the loopback launcher |
| `evals` | Naive-RAG baseline, the offline harness, suites in `suites/` |

A plain-English, file-by-file walkthrough (a Word guide) is maintained alongside the project but is
not part of this repository.

## Data sources and attribution

Case law comes from [CourtListener](https://www.courtlistener.com/), a service of Free Law Project.
CaseScout's analysis is not produced, endorsed, or verified by Free Law Project. Federal statute text
comes from [govinfo](https://www.govinfo.gov/). Verify results against primary sources.

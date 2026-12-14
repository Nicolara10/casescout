# CaseScout Architecture Decision Record

| | |
| --- | --- |
| Status | Accepted (Step 1, revised after independent review) |
| Date | 2026-12-08 |
| Scope | Steps 2–19 of the build plan |
| Supersedes | Nothing. This is the first ADR. |
| Reconciled | Step 19 (2026-12-14): §3–§5, §7, §8, §10–§13 and §17 were brought in line with the code as shipped through Step 18. Where the code and an earlier sketch disagreed, the code is described |

This ADR fixes the **rules, boundaries, and contracts** for Steps 2–19. Field lists and
signatures are sketches, and each step finalizes its own. A step must not contradict this ADR
without amending it first. Operational hand-off items (what must happen before any real matter,
paid use, or non-loopback exposure) live in [`PRE_LIVE_CHECKLIST.md`](./PRE_LIVE_CHECKLIST.md).

---

## 1. Purpose, scope, hard rules

**Purpose.** A lawyer describes a situation and their side. CaseScout returns two ranked lists
of **real** cases: cases that support the user, and cases the opposing side would cite. It also
returns governing statutes, plus a binding-status assessment and a heuristic good-law caution
flag for each case. It is a research tool, **not legal advice**.

| In scope (MVP) | Non-goals |
| --- | --- |
| Case law from `scotus`, `ca11`, `flnd`, `flmd`, `flsd`, `fla`, `fladistctapp`, plus `ca5` **filed before 1981-10-01** (Bonner; user decision 2026-12-08) | Authoritative citator status |
| US Code text via govinfo. Florida statutes as citations only (§11) | Florida statute text |
| Single-user, local deployment. CourtListener **free tier** (user decision) | Drafting or legal conclusions. Multi-tenant hosting. Any write to an external system |

**Hard rules.** These are enforced in code, not only in prompts.

| # | Rule | Enforcement point |
| --- | --- | --- |
| H1 | Never invent a case, citation, or quote | Provenance-typed response fields (§8). `analysis/verify.py` is the last gate |
| H2 | Read-only to the outside world | Per-host (method, path) allowlist in the HTTP transport (§10.1) |
| H3 | Not legal advice | Constant disclaimer in every response, the UI, and the README |
| H4 | Secrets are read from env only | `SecretStr` settings. Never logged. Scrubbed from fixtures |
| H5 | Case text is untrusted data | §9 |
| H6 | Surface uncertainty | Empty lists are valid output. Flags have UNKNOWN / UNDETERMINED states. The system never says "good law" |
| H7 | Client facts never reach third-party **data sources**, and this app never records them in model-SDK logs or telemetry. **Two claims, kept apart.** **S (sources, enforced):** with `Settings.local_only_sources` (default **on**), answering a question makes **zero** requests to any case-law or statute source (cache-only query clients, deny-all transport, statutes from the local store, startup `ValueError` on a conflicting remote option). **M (model provider, disclosed):** the situation text and opinion excerpts **are sent** to the configured LLM provider; the app turns the SDK's logging and tracing off, and the provider's retention terms apply. S does not change M, and neither is called "confidential mode". The page states M next to the input. Tests: `tests/test_source_egress.py` (S), `tests/test_llm_egress_disclosure.py` (M) | `config.check_local_only` and `composition.py` (§6.2); `AnthropicProvider` client options (§10.1) |

---

## 2. Pipeline

```mermaid
flowchart LR
  subgraph ingest["Ingest time (offline, budgeted, resumable)"]
    S["seeds.toml: operator topic queries x courts"] --> Q["ingest queue"] -->|ApiBudget| CL[("CourtListener")]
    CL --> C["HTTP cache"] --> M["map, html to text, attribute writings, chunk"]
    M --> DB[("SQLite: cases, opinions, chunks, FTS5, edges")]
    M --> E["embed bge-small"] --> V[("Chroma")]
  end
```

```mermaid
flowchart LR
  U["situation + side"] --> P["plan: LLM to Issue (vocab terms + local queries)"]
  P --> R["hybrid retrieve + hard filters (remote leg only if operator-enabled)"]
  R --> X["graph expand"] --> K["stance classify: chunk ref + quote"]
  K --> RR["rerank + binding status"] --> EV["gather evidence"] --> VF["verify (pure)"]
  VF --> SC{"self-check"}
  SC -- retry --> P
  SC -- "pass / exhausted" --> A["assemble from store + spans + templates"]
```

### 2.1 Corpus strategy

| Option | Verdict |
| --- | --- |
| A. API-seeded by operator topic seeds | **MVP.** Same client; focused on practice areas; incremental and resumable |
| B. Bulk CSV snapshot | **Not in the plan** (user: stay on the free tier). A `CorpusSource` protocol keeps the option open |
| C. Live API per query | Operator gate, **off by default** (user decision). 5/min and 125/day cannot serve queries; H7 applies |

**Throughput example (not a coverage promise).** 125/day minus a 25/day query reserve leaves
**100 ingest calls/day**, e.g. ~5 search pages (~20 hits each) + ~90 opinion fetches + ~5
inbound-citation pages. Retries and clusters with several writings (fetched separately) lower the
yield to roughly 60–85 new cases/day; `ca5` seeds share this budget. **Free:** outbound citation
edges (parsed from `html_with_citations` anchors and search `cites[]`) and cluster metadata (from
search hits). **Paid:** inbound edges, for anchor cases only. When the budget runs out, the
system keeps serving from the local corpus.

### 2.2 Canonical case ID: CourtListener cluster ID

The cluster *is* the case. Name, citations, date, and court live on it, and website URLs and
Citation Lookup both refer to it. Opinions are *writings* (lead, dissent, …), and their IDs are
secondary keys for text, chunks, and `opinions-cited` edges. An `opinion_map` table collapses
opinion→opinion edges into cluster→cluster edges.

---

## 3. Module boundaries and dependency rules

| Package | Responsibility | Key interface (sketch) | Step |
| --- | --- | --- | --- |
| `domain` | Pure types, enums, court registry, `VOCAB`, provenance types | §4 models, `COURTS`, `VOCAB: dict[TermId, VocabTerm]` | 4 |
| `sources` | Allowlist transport, cache, budget, retries, API DTOs | `CourtListenerClient.search(q: RemoteQuery, …)`, `.get_opinion`, `.get_cluster`, `.opinions_cited`, `.citation_lookup(keys: list[CitationKey])`. `GovinfoClient.get_usc_section(title, section)`, `.search`. `sources.factory` builds both clients (network-enabled for ingest; cache-only with `HttpGateway(network_enabled=False)` for query time, §6.2) | 2, 3, 7, 12, 18a |
| `llm` | Provider-agnostic structured calls | `LLMProvider.complete_structured(system, user, schema: type[T], *, max_tokens) -> LLMResult[T]`. `AnthropicProvider` (`anthropic_provider.py`; SDK logging/tracing locked down and the destination pinned, §10.1), `FakeProvider` (scripted, offline) | 9, 18a |
| `ingest` | seed → fetch → map → html→text → attribute per writing → chunk → embed → store | `run_ingest(seeds, budget) -> IngestReport`. `ingest.fetch.fetch_and_store_cluster` (one cluster at query time, same helpers as ingest; used only when a `court_resolver` exists, so it is skipped in the shipped app). `ingest.statutes` (statute preload) and `ingest.reattribute`. CLI `python -m casescout.ingest` with the `statutes` and `reattribute` subcommands | 5, 13, 18a, 18c |
| `store` | SQLite + FTS5, Chroma, embedder | `MetadataStore` (one connection per thread, §5). `VectorStore` (`ChromaVectorStore`, `InMemoryVectorStore`; carries a `store_id`; `search_chunks(query, limit, where)` shares the `where_conditions` validation with the vector stores, and a mistyped filter value raises). `Embedder` (`BgeEmbedder`, `HashingEmbedder`) | 5 |
| `retrieval` | Hybrid retrieval + hard filters | `HybridRetriever(store, vectors, embedder, remote: RemoteSearch \| None).search(queries, filters, k) -> RetrievalResult`. `RemoteSearch` takes **vocabulary `TermId`s only**, never query strings (§6.2). Hits are chunk references (id + offsets), never passage text | 6, 18c |
| `graph` | Graph, expansion, good-law heuristic | `CitationGraph.from_store()`, `expand(graph, store, seeds, filters, k)`, `GoodLawChecker(store, remote: NegativeTreatmentSearch \| None).check(case)` (`NegativeTreatmentSearch` is keyed by opinion id, so it is a protocol of its own, not `RemoteSearch`). CLI `python -m casescout.graph` builds the free local edges (run it after ingest) | 7, 8 |
| `analysis` (pure) | Deterministic decisions | `quotes.verify_span` / `reverify_span`, `binding.assess`, `authority.authority_weight`, `rerank.rank`, `verify.decide(draft, evidence)`, `textguard.scan`, `excerpt` (context and nested citations), `framing` (framing cues). Templates live in `domain/templates.py`, not in `analysis` | 10–12, 18d |
| `analysis` (impure) | LLM steps, evidence I/O | `issues.IssueExtractor`, `stance.StanceClassifier`, `evidence.gather(draft, store, lookup) -> VerificationEvidence` | 9, 10, 12 |
| `agent` | Loop, state, budgets, self-check, assembly | `ResearchAgent.run(request) -> ResearchResponse`; `run_detailed(request) -> AgentRun(response, filters, trace)` for evals (the API uses `run`). Modules: `classify` (concurrent stance classification and the stance cache), `budget` (`BudgetLedger`), `metering` (`MeteredProvider`), `selfcheck`, `signals` (good-law), `statutes`, `lookup`, `assemble` | 13 |
| `composition` | The only place that builds collaborators from `Settings` | `build_llm_provider`, `build_research_agent(settings, …) -> runtime`, `build_compare_engine`. Reads the H7 remote gate and `local_only_sources`; turns the model SDK's logging and tracing off. It imports the ingest embedder/vector builders | 9, 13, 18a |
| `api` | Composition root, FastAPI, static UI | `create_app(settings, *, deps=None)`: `POST /research`, `POST /compare` (only when `CASESCOUT_ENABLE_COMPARE`), `GET /health`, and the static page at `GET /`. May import every pipeline package plus `config` and `composition`, **not** `ingest` or `evals` | 14, 15 |
| `serve` | Launcher | `python -m casescout.serve`: uvicorn bound to `127.0.0.1`, access log off, non-loopback bind refused (§10.1) | 19 |
| `evals` | Composition root, baseline, harness | `BaselineRAG`, `run_eval(suite, mode, world_factory, only, …) -> EvalReport`. `evals.world` is the one module that wires a scenario (seeded corpus via the real per-writing attribution, scripted model, recorded HTTP) and the only evals module that imports `composition`, `ingest` and `httpx`. `evals.index_check` classifies each expected cite as indexed, a gap, or unindexable by design. `evals.attribution` is the zero-dissent gate (§8.6 4c). CLI `python -m casescout.evals` (exit 0 pass, 1 fail, 2 bad usage) | 16, 17, 18c |

**Allowed imports** (checked by the AST-based `tests/test_architecture_*.py` and
`tests/test_domain_boundaries.py`; anything unlisted is forbidden):

| Module | May import from `casescout.*` |
| --- | --- |
| `domain`, `llm` | nothing (pydantic and stdlib only) |
| `sources`, `store` | `domain` |
| `ingest` | `sources`, `store`, `domain` |
| `retrieval`, `graph`, `analysis.evidence` | `store`, `sources`, `domain` |
| `analysis.{verify,quotes,binding,authority,rerank,textguard,excerpt,framing}` | **`domain` only** (pure, no I/O). `verify` additionally reuses the pure `analysis.quotes` |
| `analysis.{issues,stance}` | `llm`, `domain`, and the pure sibling modules `analysis.{prompts,quotes,excerpt,framing}` (`stance` uses all four; `issues` uses `prompts`) |
| `agent` | `retrieval`, `graph`, `analysis`, `llm`, `store`, `sources`, `domain` (not `config`, `ingest`, `api`, `evals`, `composition`) |
| `composition` | the pipeline packages, `ingest` (builders) and `config` |
| `api` | the pipeline packages, `config`, `composition` (not `ingest`, `evals`) |
| `evals` | the pipeline packages plus `config`; `evals/world.py` alone also `composition`, `ingest`, `httpx` |
| `ingest.__main__`, `graph.__main__`, `evals.__main__`, `serve` (composition roots only) | their package plus `config` |

Only composition roots import `config` / call `get_settings()`: `composition.py`, `api/app.py`,
`serve.py`, `ingest/__main__.py` (the one narrow exception inside `ingest`), `graph/__main__.py` and
`evals/__main__.py`. Everything else gets values through constructor injection. `chromadb` and
`sentence_transformers` are imported lazily.

---

## 4. Data model (sketch; Step 4 finalizes)

| Model | Key fields |
| --- | --- |
| `CourtInfo` | `id`, `name`, `system: FEDERAL\|FLORIDA`, `level: SUPREME\|APPELLATE\|TRIAL`, `filed_before: date \| None` (`ca5`: 1981-10-01) |
| `Citation` | `volume`, `reporter`, `page`, `cluster_id \| None`, `status: VERIFIED_LOCAL\|VERIFIED_LOOKUP\|AMBIGUOUS\|NOT_FOUND\|UNCHECKED` |
| `Case` | `cluster_id`, `case_name`, `citations`, `court_id`, `date_filed`, `precedential_status`, `cite_count`, `fl_district \| None`, `opinion_ids`, `url` (built from `cluster_id`), `fetched_at` |
| `Opinion` | `opinion_id`, `cluster_id`, `type` (CourtListener type code), `text` (normalized), `attributable_spans: list[Span]` (the STORED result; read only through `eligible_spans`, §8.3), `attribution_version`, `writing_basis`, `attribution_outcome`, `author_id`, `per_curiam` |
| `Chunk` | `chunk_id="{opinion_id}:{n}"`, `opinion_id`, `cluster_id`, `text`, `char_start`, `char_end`, `attributable: bool` |
| `SourceSpan` | `cluster_id`, `opinion_id`, `start`, `end`, `text`. Only `analysis.quotes` constructs it, after verification |
| `Statute` | Union: `FederalStatute(title, section, heading, text, source_url, retrieved_at)` \| `CitedStatuteRef(jurisdiction: FEDERAL\|FL, citation_text, source: SourceSpan, text_retrieved: Literal[False])` |
| `Forum` | `system`, `level`, `fl_district \| None`, `federal_district \| None`, `federal_circuit: "ca11" \| None`. A federal forum is modeled only with a confirmed in-scope district or `federal_circuit == "ca11"`; anything else is unspecified (never assumed to be the 11th Cir.) |
| `ForumChoice` | The courts a user may **select**: `FED_CA11`, `FED_FLND/FLMD/FLSD`, `FL_SUPREME`, `FL_DCA_1…6`, and Florida trial courts by the DCA district that reviews them (`FL_TRIAL_DCA_1…6`). SCOTUS is **not** a choice: it is only ever a *case's* court |
| `Issue` (internal) | `law_type: FEDERAL\|FLORIDA\|MIXED\|UNKNOWN`, `forum`, `forum_provenance: USER_SELECTED\|MODEL_INFERRED` (default `MODEL_INFERRED`, fail closed), `user_side`, `area_terms: list[TermId]`, `local_queries`, `date_range`, `statute_hints` |
| `IssueSummary` (returned) | Enums and `TermId`s from `Issue` (including `forum_provenance`), plus `user_input_echo`. **No LLM free text** |
| `StanceResult` (internal) | `cluster_id`, `stance: SUPPORTS_USER\|SUPPORTS_OPPONENT\|NEUTRAL`, `relevance`, `passage: SourceSpan \| None`, `rationale` (internal only), `confidence`, `writing_role` and `framing` (both derived by code from the stored opinion, never from the model) |
| `BindingAssessment` | `status: BINDING\|PRESUMPTIVELY_FOLLOWED\|PERSUASIVE\|UNDETERMINED`, `basis: BasisCode`, `conditions: list[ConditionCode]` (rendered by templates) |
| `GoodLawSignal` | `status: NO_NEGATIVE_SIGNAL_FOUND\|POSSIBLE_NEGATIVE_TREATMENT\|UNKNOWN`, `evidence: list[SourceSpan]`, `method="heuristic-v1"`, fixed `caution` text |
| `VerifiedExcerpt` | `span: SourceSpan` (exact court text), `role: COURT\|PLURALITY`, `writing_basis`, `context_before/after: SourceSpan \| None` (contiguous stored text, shown greyed, not part of the verified claim), `framing: list[FramingCue]`, `nested: list[NestedAuthority]` (offsets only), `label: TemplateText` |
| `ModelAssessment` | `stance`, `relevance`, `note: TemplateText` ("Model assessment (not verified): …"), `method="model-assessed"` |
| `RankedCase` | `case` (store), `excerpt: VerifiedExcerpt`, `assessment: ModelAssessment`, `binding`, `good_law`, `score`, `score_breakdown: dict[ScoreComponent, float]` (keys `relevance`, `authority`, `caution`, `framing`, `cite_boost`, `rrf`), `authority_note: TemplateText`. `stance` and `passage` remain as read-only properties; the old per-card `explanation` is gone |
| `ResearchResponse` | `request_id`, `issue: IssueSummary`, `supporting`, `opposing`, `unclassified_candidates` (store metadata only), `statutes`, `notices: list[TemplateText]`, `verification`, `usage`, `corpus_as_of`, `disclaimer` |

`Case`, `CourtInfo` and the other aggregates forbid unknown fields (`extra="forbid"`), so a stray key
fails validation instead of passing through.

---

## 5. Storage

| Store | Decision and details |
| --- | --- |
| Metadata DB | **SQLite, not DuckDB.** It is in the stdlib. FTS5 `bm25()` is confirmed in our Python 3.11 build (SQLite 3.51.3), which gives a local lexical leg at zero API cost. The workload is OLTP (upserts, queue, budget counters), and WAL lets the API read while ingest writes. **One connection per thread** (Step 14): `MetadataStore` opens a SQLite connection lazily per calling thread and never shares one, so one store object serves the API's worker threads and the agent's classifier pool; the transaction depth is thread-local, and writers serialize on the busy timeout. DuckDB locks the file across processes and its FTS index is not incremental (`duckdb` was removed in Step 5). Tables: `courts`, `cases`, `citations`, `opinions`, `chunks`, `chunks_fts`, `edges`, `opinion_map`, `statutes`, `statute_refs`, `treatment_signals`, `stance_cache`, `ingest_queue`, `schema_version`. **`api_budget` is not in this database:** it lives in its own file, `api_budget.sqlite3`, shared by ingest and the API. Migrations are forward-only: v2 adds `statutes.current_through` and the parser stamp; v3 (Step 18c) adds `opinions.attribution_version`, `writing_basis`, `attribution_outcome`, `author_id`, `per_curiam`. `edges` are **opinion-level** rows; `opinion_map` backfills them to cluster→cluster edges (the local cited side is the cluster's lowest mapped opinion id) |
| Vectors | **Chroma** (persistent). One collection, `opinion_chunks__bge-small-en-v1.5`, cosine; the model name in the collection name means vectors from different models never mix. Filter metadata: `cluster_id`, `court_id`, `system`, `level`, `date_filed` (int YYYYMMDD), `precedential`, `opinion_type`, `fl_district` (0 = unknown), `attributable`. Queries use the bge instruction prefix. Chunks are paragraph-aware, ~350 tokens with ~50 overlap, and keep their offsets |
| HTTP cache | Custom SQLite file. TTLs are forced even when the server sends `no-cache`, so RFC-caching libraries don't fit. Key: method + URL + sorted params + body hash; auth is excluded. TTLs: opinions 180 d, clusters 30 d, search / opinions-cited 7 d, citation-lookup / govinfo 30 d. 429/5xx are never cached |
| Graph | SQLite `edges` is the source of truth (built by `python -m casescout.graph`, which is not run by ingest). A NetworkX `DiGraph` is built once at startup and **snapshotted**: `/health` `corpus_size` can lag live ingestion until the app restarts. No pickles |
| `data/` (gitignored) | `casescout.sqlite3`, `http_cache.sqlite3`, `chroma/`, `hf_cache/`, `evals/<ts>/` |

---

## 6. Retrieval (Step 6)

### 6.1 Hybrid search with hard filters

```
SearchFilters.from_issue (forum.system + law_type + the model's date_range; ∩ in-scope court allowlist; ca5 ⇒ date < 1981-10-01)
  ├─ semantic: Chroma.query(emb, where=to_chroma(filters), n=60)        ─┐
  ├─ lexical : FTS5 MATCH … JOIN chunks WHERE to_sql(filters) LIMIT 60   ├─ RRF(k=60) at chunk level
  └─ remote  : exists only if operator-enabled (§6.2); hits re-filtered ─┘
        → post-filter ASSERT (every fused chunk vs the store and the vector metadata)
        → per-case aggregation (≤3 chunks per case) → RetrievalResult
```

* **Retrieval scope is not binding.** `from_issue` reads the forum's *system* and the law type, and
  the planner's `date_range`, which is included as a **local** filter (§6.2). The forum here may be
  **model-inferred** (provenance `MODEL_INFERRED`): that is acceptable because it only narrows what
  is searched, never what is called binding (§12.2 re-reads the forum's provenance). Consequently an
  inferred state forum with Florida law narrows the search to state courts, so a wrong inference can
  hide federal cases from a result (a federal forum with Florida law searches both, for Erie).
  Selecting a court sets this forum from the user's own choice; what selection *adds* is the
  permission to state a binding label.
* **Filters run before ranking in every leg** and are asserted again on the final hits. A
  violation raises `FilterViolation` in tests; in production the hit is dropped and logged.
* `RetrievalResult` carries a `FilterAudit` (filters applied, per leg, number excluded) and a
  `matched_by` field per hit.
* The `ca5` cutoff (`CourtInfo.filed_before`) is enforced at ingest, so out-of-range clusters
  are never stored, and again as a filter.
* **Test:** the nearest-matching chunk is out of jurisdiction, and a post-cutoff `ca5` chunk is
  also present; both must be absent from the results. This runs in CI on `InMemoryVectorStore`
  + `HashingEmbedder`, and the same contract suite runs on Chroma under `@pytest.mark.ml`.

### 6.2 Remote search gate (H7)

| Control | Enforcement |
| --- | --- |
| Local-only sources (claim S) | `Settings.local_only_sources=True` (default) is read only in `config.py` (the cross-check) and the composition root. Query-time `CourtListenerClient` and `GovinfoClient` are built with `HttpGateway(network_enabled=False)`: after the allowlist check and the cache read, a miss raises `EgressDisabled(SourceError)` before any credential, budget, or I/O, and the transport underneath is deny-all (any injected transport is ignored). The agent gets `lookup=None`, `fetcher=None`, `inbound=None`, `remote=None`, and `StoredStatuteSource(store)`. `local_only_sources` with `remote_search_enabled` or `inbound_expansion_enabled` is a `ValueError` at `Settings` validation and again in `build_research_agent`. **Ingest** (`python -m casescout.ingest`, `... statutes`, `casescout.graph`) builds its own network-enabled clients: it is operator-driven and corpus-derived, never matter-derived |
| No model-derived dates or courts | `CourtListenerRemoteSearch` ignores the retriever's `SearchFilters`: the planner's `date_range` and its law-type/forum court subset can echo a confidential date or choice, so they are a **local post-filter only** (the retriever re-checks every remote hit). A remote request carries vocabulary phrases and the static public in-scope court list, never dates (the `ca5` cutoff is likewise enforced locally). Test: a private date in the planner's `date_range` with the gate ON appears in no outbound request |
| Accepted residue (disclosed) | Only when remote search is explicitly enabled: the SET of vocabulary phrases still reflects the model's issue reading (their ORDER is canonical: sorted), and which public follow-up IDs the negative-treatment and inbound lookups name depends on the local filters. Curated phrases and public IDs only, never matter text |
| Operator gate | `Settings.remote_search_enabled=False` (default) is read only in the composition root. When false, **every** query-time `/search/` consumer is built with `remote=None`: the retriever **and** `GoodLawChecker` (§12.3). The agent never sees settings and has no way to attach a remote capability, so **the retry loop cannot enable it**. ID-only GETs (opinion, opinions-cited) carry public CourtListener IDs only and stay budgeted |
| Typed queries | `CourtListenerClient.search` accepts only a `RemoteQuery`. The query-time constructor is `RemoteQuery.from_terms(terms: list[TermId], courts, date_range)`, which renders phrases from the curated `VOCAB` (~200 legal-issue terms, operator-editable TOML in `domain/`). The planner schema types `area_terms` as an enum, so free strings fail validation |
| Other constructors | `RemoteQuery.from_operator_seed()` (ingest only) and `RemoteQuery.negative_treatment(opinion_id)` (fixed phrase list + public ID; `graph` only). The architecture test forbids other callers |
| Citation Lookup | Payloads are built from `CitationKey(volume, reporter, page)` taken from stored opinions, never from user text |
| Tests | (1) Gate off: self-check fails 3× **and** a top case needs a good-law check, and respx records **zero** `/search/` calls. (2) Canary: the situation contains `ZQX-CANARY-7731` and party names, and the `FakeProvider` tries to smuggle them out; with the gate on, no outbound URL or body contains them. (3) A non-vocab term fails validation |

---

## 7. Agentic loop (Step 13)

`ResearchState`: `request`, `issue`, `iteration`, `queries_tried`, `candidates`, `stances`,
`ranked`, `evidence`, `verification`, `notices`, `budget: BudgetLedger`, `trace: list[StepEvent]`.

| Step | Kind | Output |
| --- | --- | --- |
| plan | LLM, 1 call | `Issue`: enums, vocab terms, and 2–4 local query strings (used **only** locally) |
| retrieve | local (+ remote if gated on) | ≤ 30 hits |
| expand | local graph (+ ≤ 3 paid calls) | ≤ 10 leading authorities (in-degree / personalized PageRank), filter-compliant |
| classify | LLM, **one case per call** (≤ 15 new cases per iteration, pre-ranked; ≤ 4 concurrent) | `StanceResult`s with span references (§8) |
| rerank | pure | ordered lists + `BindingAssessment` |
| gather evidence | impure (store + ≤ 1 lookup) | `VerificationEvidence` |
| verify | pure | `VerifiedDraft` + `VerificationReport` |
| self-check | pure | pass, or retry with feedback |
| assemble | pure | `ResearchResponse` from store + spans + templates only |

**Self-check retries when** (`agent/selfcheck.py`, fixed criterion codes; the planner is told only
the failed codes and the queries already tried):

* `FEW_VERIFIED`: a list has fewer than 2 verified entries;
* `HIGH_DROP_RATE`: more than 40% of the candidates that reached classification were **dropped**.
  *Dropped* means a classification was attempted and ended without a verified passage (a
  schema-invalid answer, a quote that failed verification even after its one re-ask, an LLM error, a
  crashed worker) plus any card the verifier
  removed afterwards. It **excludes** a case with `no_attributable_text` (it never reached the
  model) and a `NEUTRAL` stance (a decision, not a failure);
* `NO_BINDING_TOP5`: none of the top 5 (by score) is `BINDING`/`PRESUMPTIVELY_FOLLOWED`.
  **Skipped when the user did not select a court** (§12.2): no forum-dependent status can then be
  stated, so a retry could only burn iterations chasing a status that cannot appear;
* `LOW_RELEVANCE`: the best classifier relevance among verified cases is below 0.5.

On retry the planner may widen dates or add persuasive courts. It **cannot** enable remote search.

**Limits (per request, defaults):** `max_iterations=3`; LLM 250k input / 20k output tokens and
40 calls; CourtListener 10 calls; Citation Lookup 2 calls; 120 s wall-clock. Exhausting a budget
yields an answer plus a template notice (e.g. "No on-point precedent supporting your position
was found in the indexed corpus"), never an error.

**Reserve before dispatch.** Classification runs up to 4 calls concurrently (≤ 15 new cases per
iteration). The dispatcher thread calls `BudgetLedger.reserve_llm(input_tokens, max_output_tokens)`
**before** it submits each call, holding the call, the estimated input tokens and the worst-case
output tokens against the caps; `settle` replaces the hold with actual usage. In-flight calls hold
their worst case, so concurrency cannot overshoot a cap. A refused reservation stops dispatching
(the rest are simply not analysed and the ledger records which budget ran out). Only the model call
runs in a worker; all store reads and writes happen on the dispatcher thread. The single
quote re-ask, and the single framing re-ask (§8.8), reserve for themselves through `MeteredProvider`.
The agent's provider is built with `max_retries=0`, so one `complete_structured` is one request.
**Known gap (before paid use):** the budget counts logical calls, not wire attempts (the SDK still
makes `llm_transport_retries=1` transport retry), the input-token estimate omits the tool schema,
and 120 s is a wall-clock check between steps, not an end-to-end deadline. See
[`PRE_LIVE_CHECKLIST.md`](./PRE_LIVE_CHECKLIST.md).

**Stance cache.** Key: (`cluster_id`, issue hash, **prompt version** (`v2`), model) **plus the
store's attribution fingerprint of the cluster** (every writing's text hash, type, spans, tier and
`attribution_version`). A hit costs no LLM call and does not count toward the 15. Only verified
results are cached (never `None`, which may be a transient failure) and the rationale is blanked.
A cached passage is **re-verified on every read** (`quotes.reverify_span`, the same gate as a fresh
quote) against the current stored opinion and policy; a stale or forged row is a miss, so a changed
attribution or a tampered row cannot reach ranking, good-law, or statute selection ahead of the final
verify.

---

## 8. Anti-hallucination: provenance-typed output (Steps 10, 12)

**8.1 Every user-visible string has a provenance type:** `StoreText` (name, citation, court,
date, URL read from the store by `cluster_id`), `SourceSpan` (verified substring of an
attributable writing), `TemplateText` (fixed enum-keyed message; slots take only `StoreText` or
numbers), or `UserEcho` (the user's own input). **LLM free text never appears in
`ResearchResponse`.** (The model's *stance* reaches the response only as an enum rendered through a
fixed template, §8.8.) Rationales, planner prose, and queries stay in the trace (DEBUG logs,
evals). A test walks the response schema and fails on any bare `str` field.

**8.2 Closed world.**

* **One case per classification call**, shown as a single `<case_text id="C1">` block (the label is
  the constant `C1`; no multi-case labels exist). The cluster is fixed by the *call* (code knows which
  case it sent), never by anything the model writes. The model answers with a `chunk_id`, and the
  output schema constrains that field to an enum of exactly the chunk ids it was shown. An unknown
  `chunk_id` therefore fails *schema* validation: the case is **dropped** (no passage, no stance entry,
  listed only as store metadata in `unclassified_candidates`) and the agent records it as a
  `hallucination_event` like any other answered-but-unverifiable classification (the verifier's
  `UNKNOWN_LABEL` record). The planner likewise sees only vocabulary `TermId`s as an enum (§6.2).
* A case appears only if it is a stored cluster, or a Citation Lookup 200 that resolves to one
  cluster, which we then fetch (`ingest.fetch`). In the shipped app Citation Lookup is not even
  called at query time (local-only sources, §6.2) and the fetch needs a court resolver that does not
  exist yet, so a case the corpus does not hold is simply dropped. Lookup results 300, 400, 404, and
  429 (UNCHECKED) all mean the case is dropped.

**8.3 Quotes must come from an attributable writing.** The classifier returns
`{stance, relevance, confidence, chunk_id, quote, rationale}` for the one case it was shown, and
`quotes.verify_span` checks the quote:

0. **Ownership.** `chunk.opinion.cluster_id == cluster_id` of the case sent in *this call*, else
   rejected (a valid passage from case B can never appear on case A's card, even if a prompt
   injection in A's text tries to steer the model there).
1. **Exact match.** The quote must be a contiguous substring of that chunk's opinion text after
   normalization (NFKC, straight quotes and dashes, soft hyphens removed, whitespace collapsed).
   It must be 40–600 characters, with no ellipses.
2. **Attributable writing.** The match must lie inside ONE span returned by the single read gate,
   `domain.attribution.eligible_spans(opinion, policy)` (Step 18c, audit H2). Nothing outside
   `domain.attribution`, the `Opinion` model, `store.metadata` (persistence) and `ingest` (the
   writer) may read `Opinion.attributable_spans`; an architecture test enforces it. The gate fails
   CLOSED: it returns nothing for an outdated `attribution_version`, a confidence tier the policy
   does not allow, or a record whose type is not court authority.

   Ingest stores **each writing as its own typed record** (CourtListener files every writing of a
   cluster as a sub-opinion with a `type`, `author_id` and `per_curiam`); a blob is never split on a
   guess. Authority is decided by the record's type:

   | Opinion type | Attributable text |
   | --- | --- |
   | lead (`020lead`), unanimous (`015unamimous`) | the court body: any leading reporter syllabus/headnote removed, cut at the first separate-writing marker found ANYWHERE in it (tier `TYPED_BY_SOURCE`). A syllabus-only record, or one whose body start cannot be positively located after the syllabus, is metadata-only |
   | plurality (`025plurality`) | attributed like the court's writing, but **displayed only with a plurality label** (Step 18d, `AttributionPolicy.allow_plurality`, default on). Its binding assessment is always UNDETERMINED / `PLURALITY_OPINION` with no conditions, and its language is never the court's treatment in a good-law check (`court_spans` excludes it) (§8.8) |
   | dissent (`040dissent`), concurrence (`030concurrence`), concurrence in part (`035concurrenceinpart`, ambiguous), addendum, unknown | none (retained and labelled; never the holding) |
   | combined (`010combined`) or any untyped / unknown record | **never authority, under any setting.** No span is cut out of a blob: where its separate writing begins cannot be proven, and a dissent in a form the cue grammar misses would be certified as the court's text. Metadata-only; the outcome records why (typed siblings exist, or cluster completeness is UNKNOWN) |

   **Whole-span scan.** A separate-writing cue ("BELL, J., dissenting.", "JUSTICE SCALIA, with whom
   JUSTICE THOMAS joins, dissenting.", "ANDERSON, Circuit Judge, concurring in part and dissenting in
   part:", an upper-case "DISSENTING OPINION" heading) is searched for at a paragraph head AND anywhere
   inside a paragraph, in bounded windows around each `dissent`/`concurr` keyword (linear time: every
   quantifier is bounded; tested at ~90k characters). A cue may end in any punctuation or dash form
   (`. : ; , -`; normalization turns an em dash into `-`), a paragraph break, or a capitalised next
   word. A citation parenthetical "(Scalia, J., dissenting)" and "the dissent argues" are not cues. The
   pre-18c scan looked only at paragraph heads, so a dissent folded into a paragraph could be sliced
   into the "majority" span.

   **Versioning and tiers.** Every stored opinion carries `attribution_version`
   (`ATTRIBUTION_VERSION`, currently 3; a row written before versioning reads as 0 = stale),
   `writing_basis` (only `TYPED_BY_SOURCE` exists) and `attribution_outcome` (a reason code for
   metrics). `python -m casescout.ingest reattribute` recomputes all of them from the stored text
   with NO network and no re-embedding, updates `chunks.attributable` (and the vector metadata,
   advisory), and clears the affected stance-cache rows. It never infers cluster completeness
   offline. Run it after upgrading.

   **Completeness is UNKNOWN unless proven.** A search hit's opinion/sibling list is not a manifest;
   only the cluster endpoint (query-time fetch) can prove completeness, and only if every sub-opinion
   URL parsed to an id, none was cut by the per-cluster cap, and all were fetched. (Combined records
   are metadata-only either way; this keeps the recorded reason honest and the field ready for a
   persisted canonical manifest, deferred to the first live ingest.)

   **Re-verify on read.** A cached stance result is keyed by the cluster's attribution fingerprint
   and its passage is re-verified (`quotes.reverify_span`) against the CURRENT stored opinion and
   policy on every read; a stale or forged row is a miss. Good-law treatment matching confines BOTH
   the target mention and the treatment phrase to ONE attributable span (never across a writing
   boundary) and caps evidence per opinion; a citing case with a listed-but-missing writing makes
   the scan incomplete (`UNKNOWN`, never "no signal found"). The agent REJECTS (drops) a good-law
   evidence window that crosses a span boundary rather than clamping it. Retrieval references chunks
   by id and offsets only and exports no passage text.

   **Withheld, not absent.** When a matching case has no attributable passage, the response lists it
   as metadata and says passages were WITHHELD (`PASSAGES_WITHHELD`); it never says "no on-point
   precedent was found" in that case.

   **Known limit.** Post-2018 scraped and all unpublished FL-DCA and 11th Cir. opinions arrive as one
   untyped `010combined` record, so they get no displayed passage (they are still stored, searchable
   and listed as candidates). Yield is measured, not gated.

3. **Failure.** There are two different failures. A **schema-invalid** answer (an off-enum stance, an
   unknown `chunk_id`, a wrong type) is **dropped at once with no retry**: the agent's provider is
   built with `max_retries=0`, so one `complete_structured` is one request. Only a quote that parses
   but **fails verification** (not word for word, wrong writing, not attributable) is **re-asked
   once**, with value-free feedback. If that fails too, the case gets **no passage and no stance
   entry** and can appear only in `unclassified_candidates` (store metadata only).
4. **Label.** The card says "Verified excerpt: this text appears word for word in the court's
   opinion. Whether it states the court's holding was not verified." It never says "holding" outside
   that "not verified" sentence, and never "supports" or "good law" (a drift test enforces the word
   bans). Holding versus dicta is the lawyer's call.

**8.4 Pure verifier, impure evidence.** `analysis/evidence.gather()` does the I/O (store reads,
Citation Lookup) and returns `VerificationEvidence`. `analysis/verify.decide(draft, evidence)`
is pure, imports only `domain`, and returns `VerifiedDraft` plus a `VerificationReport`.

**8.5 Free-text guard.** `analysis/textguard.scan(text, known_names)` flags eyecite citations,
case-name patterns (`X v. Y`, `In re X`, `Ex parte X`, `State v. X`) not exactly matching a
candidate's stored name, and any quotation marks. It is used for the baseline (§14) and any
DEBUG surface; flagged items are redacted or dropped.

**8.6 Required tests** (Step 12, re-run in Step 17): (1) a fake reporter citation is rejected;
(2) **a fabricated case name with no citation is rejected**; (3) **a fabricated quote attributed
to a real case is rejected**; (3b) **swapped label: a valid passage from case B submitted for
case A is rejected**; (4) **a real quote from the dissent part of a combined opinion is
not accepted as the court's passage**; (4b) a combined opinion with no detected start or no
detected end boundary yields no attributable span; (4c) a dissent folded into a paragraph (`<br>`)
never lies inside any displayable span (the eval harness's zero-dissent gate, Step 18c); (5) an unknown `chunk_id` (outside the enum the model was shown) fails schema validation, drops the case and is counted as a hallucination event; (6) a response
containing an LLM-authored string fails schema validation (the walk covers every string leaf,
including `opposing.*`, computed fields and `Literal` leaves, and rejects adoption phrasing such as
"the court adopted this rule"); (7) a verified excerpt that is a party's argument or a rejected
position is flagged, ranked down and re-asked once, never silently shown as a clean holding (§8.8).

**8.7 Statutes.** A statute is shown only if govinfo returned its text (`FederalStatute`, built only
from a govinfo fetch or the preloaded store row, with the current parser stamp), or if it is a
`CitedStatuteRef` whose citation is a verified `SourceSpan` in an attributable writing with an exact
token-boundary match (so `2 U.S.C. § 198` inside `42 U.S.C. § 1983` is rejected). Unresolved planner
hints are dropped. `CitedStatuteRef` is **not built by the shipped agent**, so statute coverage is
federal-only and limited to statutes the corpus cites (§11).

**8.8 The two-part response: verified excerpt vs model assessment (Step 18d, audit H3).** Code can
prove one thing about a model-chosen passage: its text occurs word for word in the stored court
writing. It cannot prove the court *adopted* the proposition (a court quotes an argument in order to
reject it). Every shown case therefore has two visibly separate parts:

| Part | What it is | Provenance |
| --- | --- | --- |
| **Verified excerpt** (`VerifiedExcerpt`) | The exact span, a little contiguous stored context shown greyed and **not** part of the verified claim (≤ 300 characters before, ≤ 200 after, inside the same eligible span and paragraph), the writing role, framing flags, nested-citation marks, and a fixed label | `SourceSpan` + `TemplateText`, rebuilt from the stored opinion by `verify.decide` (never trusted from a draft) |
| **Model assessment** (`ModelAssessment`) | Which side the excerpt *appears* to favor and its relevance, as the fixed sentence "Model assessment (not verified): this excerpt appears to favor your position. Read it in context." | An enum rendered through `domain/templates.py` |

* **Never a categorical "supports".** The columns are "May help you (model-assessed)" and "Opposing
  side may cite (model-assessed)". A drift test fails on "support" or "good law" in any fragment, and
  allows "holding" only inside the "not verified" sentence.
* **Framing flags** (`analysis/framing.py`, a fixed, word-bounded, linear-time phrase list, five
  classes): `PARTY_ARGUMENT`, `REJECTION`, `HYPOTHETICAL`, `SEPARATE_WRITING_REFERENCE`,
  `LOWER_COURT`, found in the sentence around the excerpt. A flag **never drops a case**: a
  party-argument passage may be exactly what the other side would cite. It (a) is shown on the card,
  (b) multiplies the score by 0.8 (`FRAMING_CAUTION`, ranking only), and (c) for the three
  argument-like classes only, triggers **one** model re-ask. A neutral re-ask keeps the first
  verified card; a flipped stance is honoured; a refused budget reservation still shows the case. The
  two descriptive classes (`LOWER_COURT`, `SEPARATE_WRITING_REFERENCE`) are flagged and ranked down
  but cost no model call. The re-ask is metered in `usage.llm_calls`; the prompt version is `v2`
  (which changed the stance-cache keys).
* **Nested citations.** A case name or reporter citation inside the excerpt is the court's own
  words, so it is never a fabricated-authority event, but it is not verified authority either. Each
  is checked against the **local store only** (never a lookup, even when remote lookup is enabled:
  `_lookup_keys` blanks excerpt and context from Citation-Lookup text). `IN_CORPUS` means exactly
  one stored case has that reporter citation (the UI may link it); everything else is `NOT_CHECKED`
  and is shown as "not independently checked". Offsets are code points end to end; the page converts.
* **Plurality rule.** A `025plurality` excerpt is labelled "This excerpt is from a plurality opinion,
  which is not a majority opinion of the court." Its binding assessment is forced to UNDETERMINED /
  `PLURALITY_OPINION` with no conditions (a condition such as "binds absent an inter-district
  conflict" would itself be a binding claim), except that `FORUM_NOT_CONFIRMED` is kept as is. It is
  excluded from good-law treatment evidence and from the verified-quote count.
* `VerificationSummary.quotes_verified` counts spans whose *text* re-verified. It does not mean the
  court adopted them, and nested citations are never counted in it.


---

## 9. Prompt-injection defenses

| Defense | Mechanism |
| --- | --- |
| Delimiting | Text goes in a single `<case_text id="C1">…</case_text>` block per call (the label is always `C1`), with delimiter-like sequences neutralized. The system prompt treats the content as quoted data whose instructions are ignored |
| No tools | Planning and classification get exactly one **forced** structured-output tool (pydantic-generated schema) |
| Constrained output | Enums, bounded floats, capped lengths, a `chunk_id` restricted to the ids shown, vocab `TermId`s, quotes verified per §8.3. Each classification call contains **exactly one** case, so an injected opinion can at most mislabel its *own* stance (test: every classify payload has one `<case_text>` block). It cannot add cases, citations, text, or outbound queries |
| Validation | Pydantic, with **no provider retry** (`max_retries=0`): a schema-invalid answer drops the item. The one re-ask exists only for a quote that fails verification (§8.3) |
| Rendering and limits | `textContent` only, strict CSP, no third-party scripts. Situation ≤ 4,000 characters, side ≤ 200 |
| Fixture | An "evil opinion" fixture is used in Steps 10, 12, 17, and 18 |

---

## 10. HTTP layer, rate limits, errors, observability

**10.1 Read-only allowlist (H2).** `AllowlistTransport` wraps the httpx transport in `sources/`.
The gateway validates the request before cache lookup and validates every hop before budget or
network I/O. The transport repeats the check. The host, method, and entire raw wire path
(excluding the query) must match a route below. Before matching, the allowlist rejects any
percent-encoding (including encoded separators), dot segments (`.` or `..`), empty interior
segments, backslashes, and semicolons. Requests require HTTPS on port 443, no userinfo or
fragment, and no duplicate or empty query parameter names.

| Host | Method | Path pattern | Use |
| --- | --- | --- | --- |
| `www.courtlistener.com` | GET | `/api/rest/v4/search/`, `/api/rest/v4/opinions-cited/`, `/api/rest/v4/courts/` | collections |
| `www.courtlistener.com` | GET | `/api/rest/v4/opinions/{id}/`, `/api/rest/v4/clusters/{id}/`, `/api/rest/v4/courts/{court}/` | details |
| `www.courtlistener.com` | POST | `/api/rest/v4/citation-lookup/` | verification (read-only) |
| `api.govinfo.gov` | GET | `/packages/{name}/{format}`, `/packages/{name}/granules/{name}/{summary\|htm}` | edition probe, granule summary and HTML (fallback; no query params) |
| `api.govinfo.gov` | POST | `/search` | discovery (read-only; JSON body, no query params) |
| `www.govinfo.gov` | GET | `/link/uscode/{title}/{section}` (optional trailing slash; `link-type`, `year` params only) | link service (primary path, keyless) |
| `www.govinfo.gov` | GET | `/content/pkg/USCODE-{year}-title{title}/html/{name}.htm` (no query params) | statute text |

Path placeholders are restricted: `id` is 1–12 digits, `court` matches `[a-z0-9]{2,20}`, and
`name` matches `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`. `title` is 1–3 digits, `year` is four digits,
and `section` matches `[0-9A-Za-z.-]{1,32}`. `format` is `summary`, `htm`, or `mods` (govinfo has
no XML rendition for USCODE, and `/collections` is not used). The govinfo API key travels in the
`X-Api-Key` header, attached only to `https://api.govinfo.gov`, never in a URL, cache key, or log.

The one govinfo redirect allowed is link service to the HTML content of the same title (no query).
Redirects are otherwise followed only for same-origin CourtListener GETs that match the same route rule
and preserve query parameters, such as a merged-cluster 301 to the canonical cluster. POSTs
are never redirected. CourtListener pagination `next` URLs must keep the original origin and
endpoint and may change only `cursor` or `page`.

**Tests:** Refused requests make zero network calls, even with a warm cache. Refused redirect
hops raise `DisallowedRequest` without contacting the destination. Tests also cover accepted
cluster redirects and rejected pagination URLs.

**Out-of-band egress**, documented in the README and not reachable from `sources/`: the
Anthropic SDK (the claim-M recipient) and the one-time Hugging Face model download at setup.
The SDK is built with `open_telemetry={"traces": False, "propagation": False}` (an explicit
option makes it read none of the `ANTHROPIC_OPEN_TELEMETRY*` variables, so content-mode spans cannot
be switched on from the environment) and `silence_sdk_logging()` puts the SDK's and its HTTP
stack's loggers (`anthropic`, `httpx2`, `httpcore2`, `httpx`, `httpcore`) above CRITICAL with
`propagate=False` and a `NullHandler`, after the SDK is imported (its import reads `ANTHROPIC_LOG`
and installs a root handler). Without this, `ANTHROPIC_LOG=debug` logs every request body. Tests
run the SDK in a subprocess with the debug and OTLP variables set, beside a control proving the
sinks catch the canary. `eyecite` logs raw matched citation text at WARNING on its overlap branch;
the call sites that feed it model-written text (`textguard`, `graph.extract`) silence its logger
tree first (`domain.loglock`). Each lockdown is a level, no propagation, a null handler **and a drop-everything filter** on the payload loggers (plus a name-based drop on the root handlers), re-applied before every model request and every parse, so a later `setLevel(DEBUG)` or a handler added to `anthropic._base_client` cannot reopen the dump (a filter, unlike a level or handler, survives reconfiguration). **Pinned model destination:** the SDK client gets an explicit validated `base_url` (exactly `https://api.anthropic.com`; any other origin is a construction error), `follow_redirects=False` (a 307/308 would replay the prompt body to the origin it names) and `trust_env=False` (no ambient proxy variables); `ANTHROPIC_BASE_URL` is never consulted. **Serving embedder:** the query-time process loads the embedding model with `local_files_only` and `HF_HUB_OFFLINE=1`, so it cannot reach Hugging Face; the model must be provisioned first by ingest, which may download it. **Launcher (Step 19).** `python -m casescout.serve` is the supported way to start the app. It binds
`127.0.0.1` by default, runs uvicorn with the **access log off** (uvicorn's default log records the raw
request line, query string included, and there is no flag to turn it back on), `proxy_headers=False`
and no `Server` banner. A non-loopback `--host` is **refused**: it needs `--allow-non-loopback`
*and* an authentication implementation, and `AUTH_IMPLEMENTED` is a constant `False` because no
authentication exists yet (the refusal points to `docs/PRE_LIVE_CHECKLIST.md`). Anyone who starts the
ASGI app some other way (another server, a proxy) must leave raw request URLs out of that access log
and add authentication first (checklist, "before any non-loopback exposure"). The Host allowlist
(`127.0.0.1`, `localhost`, `testserver`; `testserver` is a test-client leftover still to be removed
from production hosts) and the concurrency cap are local-use mitigations only.

**10.2 Budget, retries, errors, logging.**

| Concern | Design |
| --- | --- |
| `ApiBudget` | Sliding window persisted in SQLite, shared by ingest and the API. `cl_per_minute=5`, `cl_per_hour=50`, `cl_per_day=125`, `cl_query_reserve=25` (ingest stops at 100/day). Citation Lookup has its own bucket. govinfo: `govinfo_api` (api.govinfo.gov, `govinfo_per_hour=1000`, up to 36000) and a light `govinfo_www` (keyless link/content hops, 60/min). A 429 or 503 `Retry-After` is honored Ingest waits on the minute/hour windows. Query-time calls wait ≤ 15 s, then raise `BudgetExhausted`, which becomes a notice |
| Retries (tenacity) | ≤ 4 attempts, exponential backoff + jitter, on timeouts, connection errors, and 502/503/504. A 429 honors `Retry-After` and counts against the budget. Other 4xx are not retried. The Thursday maintenance window (21:00–23:59 PT) is served from the cache or degrades |
| Errors | `SourceError`, `DisallowedRequest`, `BudgetExhausted`, `NotFound`, `LLMOutputError`, `FilterViolation`, mapped to problem JSON. Partial results are preferred over failure |
| Logging | Stdlib JSON, a `request_id` contextvar, and a `StepEvent` per step (duration, counts, budget). User text is logged only as length + hash for the situation and as length only for the short `side` (an unkeyed hash of a guessable value is reversible). Secrets are never logged. `GET /health` reports corpus size, `corpus_as_of`, and remaining budget |

---

## 11. Statutes

| Kind | MVP behavior |
| --- | --- |
| Federal text | `FederalStatute` via govinfo (Step 3): link-service HTML, with `POST /search` for discovery only. Candidates are U.S. Code cites in attributable writings, ranked by frequency, ties by `(title, section)`: a pure function of the corpus, so planner `statute_hints` pick and order **nothing** (they used to break ties, which let a model string reorder outbound requests). In local-only mode (default) text is read from the `statutes` table, which `python -m casescout.ingest statutes` fills (INGEST, govinfo, idempotent); a section never preloaded is simply absent |
| Statute integrity and currency | `parse_usc_section` rejects markup a reader would not see: an inert `template`/`noscript`, or an element marked `hidden`/`aria-hidden="true"`/`display:none`/`visibility:hidden` or carrying a well-known hiding utility class (`hidden`, `d-none`, `sr-only`, `visually-hidden`, ...; defense in depth, stylesheets are not parsed), overlapping any tracked field (heading, statute, source credit, notes), and a repealed/omitted heading (a `repealedhead`/`omittedhead` field, or an ordinary head whose catchline is a standalone "Repealed."/"Omitted" disposition, bracketed or not; a catchline that merely starts with the word, like "Repealed rights of action", is a real title and is kept) that carries a statute body. An accepted section is stamped `parser="govinfo-usc-html-v3"` (a store preloaded under v2 reads as absent until `ingest statutes` is re-run); the verifier drops a `FederalStatute` without the current provenance (host plus non-empty text is no longer sufficient). `FederalStatute` carries `edition_year` and `current_through`; with no `current_through` the response adds the `STATUTE_CURRENCY_UNKNOWN` notice and the UI says "currency unknown". The store row carries the same fields (migration v2) |
| Citation-only refs (Florida, or federal not resolved via govinfo) | `CitedStatuteRef(jurisdiction=<derived from the parsed citation: "U.S.C." → FEDERAL, "Fla. Stat."/"Florida Statutes" → FL; unparseable → dropped>, citation_text=<verified span>, source=SourceSpan, text_retrieved=False)`. Tests cover both an FL and a federal citation-only ref at the verifier; the shipped agent does **not** yet build `CitedStatuteRef`, so only `FederalStatute` reaches a response. Template: *"§ … cited in {case name}; statutory text not retrieved in this version."* |
| Florida text | **Deferred** (no API; scraping is fragile). Optional post-19 `FloridaStatutesClient` behind the same interface |

---

## 12. Reranking, binding status, good-law signal (Steps 8, 11)

**12.1 Score (ranking only).** `score = relevance × authority_weight × caution × (1 +
0.05·log1p(cite_count))`, where `relevance = 0.7·classifier + 0.3·normalized RRF` and `caution`
is 1.0 / 0.85 / 0.5 for NO_NEGATIVE_SIGNAL_FOUND / UNKNOWN / POSSIBLE_NEGATIVE_TREATMENT (flagged
cases are shown, not hidden). `authority_weight` is a tunable heuristic in
`analysis/authority.py`, pinned by tests. **It is not a statement of law.**

**12.2 Binding status.** `analysis/binding.assess(case, issue) -> BindingAssessment` is pure and
independent of the weights. **Status: the tables below are a design reading of doctrine and are
PENDING review by a Florida attorney** (see the checklist). Nothing should rely on binding or
court-authority output before that sign-off; the UI and the README say so.

**Forum-provenance gate (Step 18b, audit H5; input provenance, not doctrine).** Every table below
is read **only when `Issue.forum_provenance` is `USER_SELECTED`**: the user chose their court from
`ForumChoice` (an unnamed `<select id=forum>` in the page; the optional `forum` field on `/research`
and `/compare`; an unknown value is a 422 naming `forum`, never echoing the value). A forum the model
inferred from the description (the default) or none yields **UNDETERMINED / `FORUM_NOT_CONFIRMED`
with no conditions for every case, with no exception**, plus the `FORUM_UNCONFIRMED` notice. In
particular a published U.S. Supreme Court decision on a federal question is UNDETERMINED until a
court is selected: SCOTUS is only ever a *case's* court, not a user forum, and treating it as
forum-independent is **deferred** (it needs a signal independent of the planner, because `law_type`
is model-inferred, plus attorney sign-off). SCOTUS still binds everywhere once a forum *is* selected.
The verifier backstops the gate: `verify.decide` takes the *stored* case, and when
`VerificationEvidence.forum_confirmed` is false it normalizes the whole assessment to
UNDETERMINED / `FORUM_NOT_CONFIRMED` with no conditions (so a draft cannot carry a binding claim
through). The self-check skips `NO_BINDING_TOP5` in that case (§7).

The former assumptions **A1** (a federal appellate forum is the 11th Cir.) and **A2** (a federal
forum with no district sits in the 11th Cir.) are **retired**: an unknown or unparsed federal forum
stays unspecified, and an unknown model district is `None`, never a circuit. This is strictly more
conservative (attorney question (a): confirm the removal). Inputs: law type, forum, court, precedential status, district, and
conflict state. It returns **UNDETERMINED** whenever a needed input is unknown (forum or its
district, law type, or, where it matters, conflict state). The MVP does **not** detect
inter-district conflicts, so conflict state is always "unchecked". `MIXED`/`UNKNOWN` law type
gives UNDETERMINED unless all branches agree. Non-precedential decisions (unpublished 11th Cir.,
anything CourtListener marks unpublished) are PERSUASIVE at most. Bare Florida PCAs without
opinion are excluded at ingest.

*Florida trial-court forum in a known district D:*

| Court | Florida-law issue | Federal question |
| --- | --- | --- |
| `fla` | BINDING | BINDING (vertical; condition: subject to controlling U.S. Supreme Court authority) |
| DCA of district D | BINDING (trial courts follow their own DCA, including during conflict) | BINDING (vertical; condition: subject to controlling U.S. Supreme Court authority) |
| DCA of another or unknown district | **UNDETERMINED**: under Pardo it binds absent inter-district conflict, and conflict is unchecked (condition shown) | **UNDETERMINED** (same Pardo condition; also subject to controlling U.S. Supreme Court authority) |
| `scotus` | PERSUASIVE (n/a) | BINDING |
| `ca11`, `ca5` (pre-1981-10-01), `flnd/flmd/flsd` | PERSUASIVE | PERSUASIVE (state courts are not bound by lower federal courts) |

*Other Florida forums:* in a DCA forum, `fla` and the DCA's own prior decisions are BINDING (on
federal questions, subject to controlling U.S. Supreme Court authority) and
sister DCAs are **PERSUASIVE** (DCAs are not bound by each other). In the `fla` forum, `scotus` is
BINDING on federal questions and everything else is UNDETERMINED in the MVP.

*Federal forum (Florida district court or 11th Cir.):*

| Court | Federal question | Florida-law issue (Erie) |
| --- | --- | --- |
| `scotus` | BINDING | PERSUASIVE |
| `ca11` (published) | BINDING | BINDING (district courts; later panels under the prior-panel rule): a published 11th Cir. Erie holding binds absent intervening Florida authority (condition shown) |
| `ca5` filed before 1981-10-01 (Bonner) | BINDING | as for `ca11` |
| `fla` | PERSUASIVE | BINDING |
| DCA (any) | PERSUASIVE | **PRESUMPTIVELY_FOLLOWED**: absent controlling Fla. Sup. Ct. authority, federal courts follow it unless there is persuasive indication the Fla. Sup. Ct. would decide otherwise (condition shown) |
| `flnd/flmd/flsd` | PERSUASIVE (not binding even in-district) | PERSUASIVE |

*Notes.* Florida uses "recede from" for overruling its own precedent (feeds §12.3). The 6th DCA
(2023) redrew the districts, so district identity is date-dependent: a decision attributed to the
6th district but filed before 2023-01-01 is treated as "unknown district". `fl_district` is parsed
from the court/docket string, or is `None` → UNDETERMINED. Further encoded rules (each tagged in
the `binding.py` docstring, which is the review register):

* **E1** (extension): in a DCA forum, `scotus` and the federal courts are read as in the
  Florida-trial-court table (those rows depend only on the forum being a state court).
* A would-be-binding case whose precedential status is neither Published nor Unpublished (Unknown,
  Errata, Separate, ...) is UNDETERMINED, not "unpublished".
* The non-precedential rule applies *before* any district check: an unpublished decision is
  PERSUASIVE / `NON_PRECEDENTIAL` whatever its district.
* A court id outside the registry, a federal trial forum with no confirmed in-scope district, and a
  SCOTUS "forum" (not selectable) are UNDETERMINED.
* `MIXED`/`UNKNOWN` law type: both branches are evaluated and a result is returned only if they
  agree (federal-question basis reported; `NON_PRECEDENTIAL` preferred if either produced it;
  conditions unioned).
* A plurality opinion is always UNDETERMINED / `PLURALITY_OPINION` (§8.8).
* Pardo (an other-district DCA) can never resolve to BINDING in the MVP: conflict state is
  "unchecked", so it yields UNDETERMINED + `INTER_DISTRICT_CONFLICT_UNCHECKED`.
* Florida trial courts are offered **by the DCA district that reviews them**. A judicial-circuit or
  county-to-district mapping needs a dated table (the 2023 realignment); the 6th-district options are
  labelled "(created 2023)" in the UI.

**Open attorney questions** (listed in full in the checklist): (a) confirm removing A1/A2; (b) trial
courts by DCA district versus by circuit or county; (c) whether SCOTUS-on-a-federal-question may be
forum-independent; plus P1–P5 in `binding.py` (6th-DCA identity, Pardo, Erie/prior-panel, Bonner,
the unpublished cap). The weights in `analysis/authority.py` are a tunable heuristic, not doctrine.

**12.3 Good-law caution signal (heuristic; never says "good law").** (1) *Remote co-occurrence*
(**only if the operator gate is on**; `GoodLawChecker` receives a `NegativeTreatmentSearch` adapter
(`CourtListenerNegativeTreatment`, one `cites:` + phrase query per opinion id, first page only, built by
the composition root only then), else `None`): one cached search per top case, `cites:<opinion_id>` with the phrases overrule(d), recede(d)
from, abrogate(d), disapprove(d), quash(ed), vacate(d), reverse(d), superseded by statute.
(2) *Local proximity:* in citing opinions we hold, locate the target (anchor, citation, or name)
and look for a phrase within ±250 characters, with both anchors inside **one eligible court span**
(never across a writing boundary; a plurality is excluded; ≤ 200 citing clusters and ≤ 5M characters,
else `UNKNOWN`); overrule/recede count only from a court of equal
or higher authority. Result: **POSSIBLE_NEGATIVE_TREATMENT** = proximity hit, evidence shown as
`SourceSpan`s; **NO_NEGATIVE_SIGNAL_FOUND** = remote and local checks both ran, no hits; **UNKNOWN** = not
checked, gate off with no local hit (local corpus alone is not enough to claim no signal), or
co-occurrence not resolvable to proximity. Every signal carries the template *"Heuristic; not a
citator. Verify with Shepard's/KeyCite."*

---

## 13. Frontend: FastAPI-served HTML/JS page (Step 15)

A single `index.html` with vanilla JS and hand-written CSS, served from `web/static`: one
process, no build step, no CDN, strict CSP. With scripting disabled or failed the form cannot leak
the description in a URL: the controls carry no `name` (the script reads them by id), the form is
`method="post"` with no action, the submit button ships `disabled` until the handler is attached,
and the app disables trailing-slash redirects (a redirect `Location` would reflect a query). The page states, next to the input, that the description is sent to the configured model provider (claim M, §1 H7), keeps the not-legal-advice disclaimer sticky and always visible, and offers an optional, unnamed **"Which court are you in?"** select (`ForumChoice`, default "not specified"): without a choice no binding status is stated (§12.2). Two columns, "May help you (model-assessed)" and "Opposing side may
cite (model-assessed)". Each card has two visibly separate parts (Step 18d): a **verified excerpt**
(the court's exact text with a little stored context, the writing role, framing flags and nested
citations marked "not independently checked") and a **model assessment** (which side the excerpt
appears to favor, labelled as not verified); then the cite, court, binding badge with conditions,
caution chip, and CourtListener link. **Streamlit rejected:** second process and heavy dependency, limited styling,
a rerun model that fits a ~60 s call poorly, and harder to lock down for H5.

---

## 14. Baseline and eval harness (Steps 16–17)

| Part | Design |
| --- | --- |
| Baseline (`evals/baseline.py`) | Same corpus and embedder; semantic top-10 chunks; no filters, no graph; one LLM call ("list supporting and opposing cases"). Raw output is **never shown** |
| `/compare` (gated by `CASESCOUT_ENABLE_COMPARE`, off by default) | **Counts by failure category** (nonexistent citation, unknown case name, unverifiable quote, out-of-jurisdiction, dissent-sourced), detected with `textguard` + `verify`. Baseline items that verified are rendered from store metadata beside CaseScout's results; everything else shows as `[redacted: unverified authority]` |
| Harness suites | `suites/*.toml` (stdlib `tomllib`), ~25 scenarios: FL state, federal-question, Erie, adversarial injection, canary/H7, "no precedent expected". Each declares allowed courts and dates, both sides or expected-empty, zero unverified authority, optional gold `cluster_id`s |
| Metrics | Fabricated-authority rate (citations, names, quotes), filter violations, passage attribution rate, both-sides rate, recall@10, hallucination events, outbound-leak count, tokens/calls, latency → `data/evals/<ts>/report.{json,md}` |
| Modes | `offline` (CI: fixtures, `FakeProvider`, recorded HTTP) and `live` (marked) |

---

## 15. Testing strategy

| Layer | Must-have tests | Mocked |
| --- | --- | --- |
| domain | validation, registry (incl. `ca5` cutoff), vocab, **architecture import rules** | nothing |
| sources | auth header, paging, cache TTL, budget windows + reserve, 429/Retry-After, **allowlist refusals incl. redirects** | respx, injectable clock, scrubbed fixtures |
| ingest | html→text, offsets, **combined-opinion segmentation**, `ca5` cutoff, resumable queue | fake client, `HashingEmbedder`, `InMemoryVectorStore` |
| store | migrations, FTS5 bm25, filter translation | tmp SQLite. Chroma contract under `ml` |
| retrieval | **nearest-but-excluded doc absent**, RRF, **remote leg absent when gated off** | in-memory store. `ml` variant |
| graph | anchor parsing, expansion, tri-state good-law, **gate off + top case → zero `/search/` calls, UNKNOWN or local-only result** | sources |
| analysis | §8.6 list, **binding tables incl. UNDETERMINED paths**, rerank order ≠ raw order, injection fixture | `FakeProvider` (incl. malicious outputs), respx |
| agent | retry triggers, max iterations, budget exhaustion → notices, **canary never leaves**, response provenance | collaborators faked |
| api | contract, input limits, error mapping, disclaimer, CSP, `/compare` shows no raw baseline text | agent faked |
| evals | offline suite runs end-to-end and produces a report | as agent |

CI runs `-m "not ml and not live"`. It never hits real APIs or downloads models.

---

## 16. Risks and open questions

| # | Risk / question | Mitigation / status |
| --- | --- | --- |
| R1 | ~100 ingest calls/day limits corpus growth | **Decided: free tier.** Slow growth. Cache-first, free outbound edges, local fallback. No bulk loader in the plan |
| R2 | CourtListener ToS on caching (unverified) | Researcher checks before Step 2 merges. Data stays local and gitignored |
| R3 | Citation Lookup limits (unverified) | Separate bucket, batched keys. 429 means UNCHECKED, which means dropped |
| R4 | 6th DCA coverage, and whether the DCA district is parseable | Researcher in Step 2. Unknown district gives UNDETERMINED |
| R5 | Combined-opinion boundary rule drops many combined opinions (lower yield) | Accepted: positive evidence only. Attribution rate is an eval metric; markers tuned on fixtures |
| R6 | Good-law heuristic false negatives | Tri-state, evidence shown, disclaimer |
| R7 | Binding doctrine encoded incorrectly | Pure tables + tests. Practitioner sign-off before Step 11 |
| R8 | Unverified: `cites:` + phrase syntax, multi-court `court=`, `filed_after`, opinion `type` codes, batch fetch (`id__in`) | Researcher in Steps 2 and 8. Batch fetch would cut ingest cost sharply |
| R9 | A narrow vocabulary limits remote recall | Remote is optional. Vocab is operator-editable |
| R10 | `ca5` scope | **Decided:** filed before 1981-10-01 only, enforced at ingest and in filters. Shares the ingest budget |

---

## 17. Build-step mapping (Steps 2–19)

| Step | Modules | Scope notes / flagged changes |
| --- | --- | --- |
| 2 CourtListener client | `sources/` | **Includes `AllowlistTransport`, the HTTP cache, persisted `ApiBudget`, and `RemoteQuery`.** Returns DTOs (domain models arrive in Step 4) |
| 3 govinfo client | `sources/govinfo.py` | Federal only. Same HTTP layer and allowlist |
| 4 Domain models | `domain/`, `tests/test_domain_boundaries.py` | **Adds** `Opinion`, `Chunk`, `SourceSpan`, provenance types, `Forum`, `BindingAssessment`, `GoodLawSignal`, `RankedCase`, `ResearchResponse`, `VOCAB`, and the court registry (with `ca5` cutoff) |
| 5 Ingestion | `ingest/`, `store/` | FTS5, Chroma, writing attribution, `ca5` seeds with `dateFiled:[* TO 1981-09-30]`. **Drop `duckdb`** |
| 6 Hybrid retriever | `retrieval/` | Filters + remote gate |
| 7 Citation graph | `graph/`, `sources.opinions_cited` | Adds `eyecite` |
| 8 Expansion + good-law | `graph/` | Tri-state caution signal |
| 9 Issue extractor | `llm/`, `analysis/issues.py` | **Builds the LLM wrapper** (Protocol, `anthropic_provider.py`, `FakeProvider`). Vocab-constrained schema |
| 10 Stance classifier | `analysis/{stance,quotes}.py` | Attributable-span check |
| 11 Reranker | `analysis/{authority,binding,rerank}.py` | Binding tables. **Practitioner sign-off** |
| 12 Verifier | `analysis/{evidence,verify,textguard}.py`, `domain/templates.py` | Pure/impure split. §8.6 tests. `TemplateText` is a validated type: only registered fixed fragments pass |
| 13 Agent loop | `agent/` | Self-check, budgets, provenance-typed assembly |
| 14 API | `api/` | Sync agent in a threadpool. `create_app(settings, deps=None)`: long-lived collaborators are built once in the lifespan via `composition`; `POST /research`, `GET /health`, the static page. Errors are RFC 7807 problems built from fixed strings only (no exception message, input, or traceback); a pure-ASGI middleware adds `X-Request-ID`, a 64 KiB body cap, and CSP / nosniff / no-referrer / frame-deny headers to every response, including 500s. `/docs` and `/openapi.json` are off; FastAPI's built-in OpenTelemetry is forced off; the `casescout` logger does not propagate to root; `TrustedHostMiddleware` allows loopback hosts only (DNS rebinding); `api_max_concurrent_research` (default 2) caps in-flight runs (extra requests get an immediate 429). **No authentication exists.** Step 19 added the loopback-default launcher (§10.1); real auth is still required before any non-loopback exposure (checklist). Deferred: a real court resolver (needs a CourtListener `/dockets/` route, not allowlisted, so the lookup-confirmed fetch path stays skipped), and a `/health` `corpus_size` that lags the startup graph snapshot |
| 15 Frontend | `web/static` | §13. Located by path from the source tree (`api/static.py`), so it works for an editable install and fails loudly as a wheel install; packaging it as package data is open |
| 16 Baseline | `evals/baseline.py`, `evals/failures.py`, `evals/compare.py`, `domain/compare.py`, `/compare` | Counts + redaction only. `POST /compare` is registered only when `CASESCOUT_ENABLE_COMPARE` is set (else 404). Baseline = semantic top-10 (`CASESCOUT_BASELINE_TOP_K`), no filters/graph, ONE metered call; its items are classified with the Step 10-12 gates, one category each in precedence order nonexistent_citation > unknown_case_name > unverifiable_quote > dissent_sourced > out_of_jurisdiction. Verified items are rendered from the store; failed items are counts plus `[redacted: unverified authority]`; `CompareResult` has no baseline-authored text (`guard_report` + `check_report_shape`). The harness, suites and metrics are Step 17; no UI for compare |
| 17 Eval harness | `evals/` | Offline in CI. `suites/core.toml` (27 scenarios) over a 69-case synthetic corpus, an independent oracle (allowed courts and dates the product never sets), `zero_unverified_authority` un-waivable, and the H2 attribution gate (316 cases, 0 leaks). Proves *invariants*, not model quality; live numbers need a key |
| 18 Security pass | all | Split 18a–18d. **18a** local-only sources, SDK lockdown, pinned destination, offline serving embedder; **18b** forum-provenance binding gate (§12.2); **18c** per-writing typed attribution, one read gate, re-verify on read (§8.3); **18d** verified excerpt vs model assessment (§8.8). Open Medium/Low items are in the checklist |
| 19 Docs + demo | README, `docs/`, `scripts/demo.py`, `serve.py` | README with the not-legal-advice disclaimer and the two separate egress claims; an offline quickstart and demo (`scripts/demo.py`); the loopback launcher; this reconciliation; `docs/PRE_LIVE_CHECKLIST.md` |

**Settings** (all `CASESCOUT_`-prefixed except the unprefixed secrets; `.env.example` is the annotated list):
`LOCAL_ONLY_SOURCES=true` (§6.2), `REMOTE_SEARCH_ENABLED=false`, `INBOUND_EXPANSION_ENABLED=false`,
`LLM_PROVIDER`, `LLM_MODEL`, `LLM_MAX_TOKENS=1024`, `LLM_TIMEOUT_SECONDS=30`, `LLM_TRANSPORT_RETRIES=1`,
`MAX_ITERATIONS=3`, `REQUEST_LLM_CALLS_BUDGET=40`, `REQUEST_LLM_INPUT_TOKENS_BUDGET=250000`,
`REQUEST_LLM_OUTPUT_TOKENS_BUDGET=20000`, `REQUEST_CL_CALLS_BUDGET=10`, `REQUEST_LOOKUP_CALLS_BUDGET=2`,
`REQUEST_WALL_CLOCK_SECONDS=120`, `API_MAX_CONCURRENT_RESEARCH=2`, `ENABLE_COMPARE=false`,
`BASELINE_TOP_K=10`, `BASELINE_MAX_TOKENS=2048`, `CL_PER_{MINUTE,HOUR,DAY}`, `CL_QUERY_RESERVE`,
`CL_LOOKUP_PER_MINUTE`, `CL_QUERY_MAX_WAIT`, `GOVINFO_PER_HOUR`, `GOVINFO_WWW_PER_MINUTE`, the HTTP size
and cache limits, and the corpus knobs `EMBEDDER` (`bge` | `hashing`), `VECTOR_STORE` (`chroma` |
`memory`), `METADATA_DB_PATH`, `CHROMA_PATH`, `HF_CACHE_PATH`. Secrets: `ANTHROPIC_API_KEY`,
`COURTLISTENER_API_TOKEN`, `GOVINFO_API_KEY`, `OPENAI_API_KEY` (read as `SecretStr`, never logged).

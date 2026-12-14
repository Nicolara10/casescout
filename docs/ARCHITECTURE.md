# CaseScout Architecture Decision Record

| | |
| --- | --- |
| Status | Accepted (Step 1, revised after independent review) |
| Date | 2026-12-08 |
| Scope | Steps 2–19 of the build plan |
| Supersedes | Nothing. This is the first ADR. |

This ADR fixes the **rules, boundaries, and contracts** for Steps 2–19. Field lists and
signatures are sketches, and each step finalizes its own. A step must not contradict this ADR
without amending it first.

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
  R --> X["graph expand"] --> K["stance classify: labels + span refs"]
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
| `sources` | Allowlist transport, cache, budget, retries, API DTOs | `CourtListenerClient.search(q: RemoteQuery, …)`, `.get_opinion`, `.get_cluster`, `.opinions_cited`, `.citation_lookup(keys: list[CitationKey])`. `GovInfoClient.get_usc_section(title, section)`, `.search` | 2, 3, 7, 12 |
| `llm` | Provider-agnostic structured calls | `LLMProvider.complete_structured(system, user, schema: type[T], *, max_tokens) -> LLMResult[T]`. `AnthropicProvider` (`anthropic_provider.py`), `FakeProvider` | 9 |
| `ingest` | seed → fetch → map → html→text → attribute → chunk → embed → store | `run_ingest(seeds, budget) -> IngestReport`. CLI `python -m casescout.ingest` | 5 |
| `store` | SQLite + FTS5, Chroma, embedder | `MetadataStore`. `VectorStore` (`ChromaVectorStore`, `InMemoryVectorStore`). `Embedder` (`BgeEmbedder`, `HashingEmbedder`) | 5 |
| `retrieval` | Hybrid retrieval + hard filters | `HybridRetriever(store, vectors, embedder, remote: RemoteSearch \| None).search(queries, filters, k) -> RetrievalResult` | 6 |
| `graph` | Graph, expansion, good-law heuristic | `CitationGraph.from_store()`, `expand(seeds, filters, k)`, `GoodLawChecker(store, remote: RemoteSearch \| None).check(case)` | 7, 8 |
| `analysis` (pure) | Deterministic decisions | `quotes.verify_span`, `binding.assess`, `authority.weight`, `rerank.rank`, `verify.decide(draft, evidence)`, `textguard.scan`, `templates` | 10–12 |
| `analysis` (impure) | LLM steps, evidence I/O | `issues.IssueExtractor`, `stance.StanceClassifier`, `evidence.gather(draft, store, lookup) -> VerificationEvidence` | 9, 10, 12 |
| `agent` | Loop, state, budgets, self-check, assembly | `ResearchAgent.run(request) -> ResearchResponse` | 13 |
| `api` | Composition root, FastAPI, static UI | `create_app(settings)`: `POST /research`, `GET /health`, `GET /` | 14, 15 |
| `evals` | Composition root, baseline, harness | `BaselineRAG`, `run_eval(suite) -> EvalReport` | 16, 17 |

**Allowed imports** (checked by `tests/test_architecture.py`, AST-based, added in Step 4; anything
unlisted is forbidden):

| Module | May import from `casescout.*` |
| --- | --- |
| `domain`, `llm` | nothing (pydantic and stdlib only) |
| `sources`, `store` | `domain` |
| `ingest` | `sources`, `store`, `domain` |
| `retrieval`, `graph`, `analysis.evidence` | `store`, `sources`, `domain` |
| `analysis.{verify,quotes,binding,authority,rerank,textguard,templates}` | **`domain` only** (pure, no I/O) |
| `analysis.{issues,stance}` | `llm`, `domain` |
| `agent` | `retrieval`, `graph`, `analysis`, `llm`, `store`, `sources`, `domain` |
| `api`, `evals` | all of the above, plus `config` |
| `ingest.__main__` (composition root only) | `ingest`, `sources`, `store`, `domain`, `config` |

Only composition roots import `config` / call `get_settings()`: `api/app.py`,
`ingest/__main__.py` (the one narrow exception inside `ingest`), and `evals/__main__.py`. Everything else gets values through constructor injection. `chromadb` and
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
| `Forum` | `system`, `level`, `fl_district \| None`, `federal_district \| None` |
| `Issue` (internal) | `law_type: FEDERAL\|FLORIDA\|MIXED\|UNKNOWN`, `forum`, `user_side`, `area_terms: list[TermId]`, `local_queries`, `date_range`, `statute_hints` |
| `IssueSummary` (returned) | Enums and `TermId`s from `Issue`, plus `user_input_echo`. **No LLM free text** |
| `StanceResult` (internal) | `cluster_id`, `stance: SUPPORTS_USER\|SUPPORTS_OPPONENT\|NEUTRAL`, `relevance`, `passage: SourceSpan \| None`, `rationale` (internal only), `confidence` |
| `BindingAssessment` | `status: BINDING\|PRESUMPTIVELY_FOLLOWED\|PERSUASIVE\|UNDETERMINED`, `basis: BasisCode`, `conditions: list[ConditionCode]` (rendered by templates) |
| `GoodLawSignal` | `status: NO_NEGATIVE_SIGNAL_FOUND\|POSSIBLE_NEGATIVE_TREATMENT\|UNKNOWN`, `evidence: list[SourceSpan]`, `method="heuristic-v1"` |
| `RankedCase` | `case` (store), `stance`, `passage: SourceSpan`, `binding`, `good_law`, `score`, `score_breakdown`, `explanation: TemplateText` |
| `ResearchResponse` | `request_id`, `issue: IssueSummary`, `supporting`, `opposing`, `unclassified_candidates` (store metadata only), `statutes`, `notices: list[TemplateText]`, `verification`, `usage`, `corpus_as_of`, `disclaimer` |

---

## 5. Storage

| Store | Decision and details |
| --- | --- |
| Metadata DB | **SQLite, not DuckDB.** It is in the stdlib. FTS5 `bm25()` is confirmed in our Python 3.11 build (SQLite 3.51.3), which gives a local lexical leg at zero API cost. The workload is OLTP (upserts, queue, budget counters), and WAL lets the API read while ingest writes. **One connection per thread** (Step 14): `MetadataStore` opens a SQLite connection lazily per calling thread and never shares one, so one store object serves the API's worker threads and the agent's classifier pool; the transaction depth is thread-local, and writers serialize on the busy timeout. DuckDB locks the file across processes and its FTS index is not incremental. **Remove `duckdb` in Step 5.** Tables: `courts`, `cases`, `citations`, `opinions`, `chunks`, `chunks_fts`, `edges`, `opinion_map`, `statutes`, `statute_refs`, `treatment_signals`, `stance_cache`, `ingest_queue`, `api_budget`, `schema_version`. Migrations are forward-only |
| Vectors | **Chroma** (persistent). One collection, `opinion_chunks__bge-small-en-v1.5`, cosine; the model name in the collection name means vectors from different models never mix. Filter metadata: `cluster_id`, `court_id`, `system`, `level`, `date_filed` (int YYYYMMDD), `precedential`, `opinion_type`, `fl_district` (0 = unknown), `attributable`. Queries use the bge instruction prefix. Chunks are paragraph-aware, ~350 tokens with ~50 overlap, and keep their offsets |
| HTTP cache | Custom SQLite file. TTLs are forced even when the server sends `no-cache`, so RFC-caching libraries don't fit. Key: method + URL + sorted params + body hash; auth is excluded. TTLs: opinions 180 d, clusters 30 d, search / opinions-cited 7 d, citation-lookup / govinfo 30 d. 429/5xx are never cached |
| Graph | SQLite `edges` is the source of truth. A NetworkX `DiGraph` is built at startup. No pickles |
| `data/` (gitignored) | `casescout.sqlite3`, `http_cache.sqlite3`, `chroma/`, `hf_cache/`, `evals/<ts>/` |

---

## 6. Retrieval (Step 6)

### 6.1 Hybrid search with hard filters

```
SearchFilters (from Issue.forum + law_type; ∩ in-scope court allowlist; ca5 ⇒ date < 1981-10-01)
  ├─ semantic: Chroma.query(emb, where=to_chroma(filters), n=60)        ─┐
  ├─ lexical : FTS5 MATCH … JOIN chunks WHERE to_sql(filters) LIMIT 60   ├─ RRF(k=60) → per-case
  └─ remote  : exists only if operator-enabled (§6.2); hits re-filtered ─┘  aggregation (≤3 chunks)
                                                  → post-filter ASSERT → RetrievalResult
```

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

**Self-check retries when** a list has fewer than 2 verified entries, more than 40% of
candidates were dropped, none of the top 5 is `BINDING`/`PRESUMPTIVELY_FOLLOWED`, or the best
relevance is below 0.5. On retry the planner gets the failed criteria and the queries already
tried; it may widen dates or add persuasive courts. It **cannot** enable remote search.

**Limits (per request, defaults):** `max_iterations=3`; LLM 250k input / 20k output tokens and
40 calls; CourtListener 10 calls; Citation Lookup 2 calls; 120 s wall-clock. Exhausting a budget
yields an answer plus a template notice (e.g. "No on-point precedent supporting your position
was found in the indexed corpus"), never an error. Stance results are cached by (`cluster_id`,
issue hash, prompt version, model).

---

## 8. Anti-hallucination: provenance-typed output (Steps 10, 12)

**8.1 Every user-visible string has a provenance type:** `StoreText` (name, citation, court,
date, URL read from the store by `cluster_id`), `SourceSpan` (verified substring of an
attributable writing), `TemplateText` (fixed enum-keyed message; slots take only `StoreText` or
numbers), or `UserEcho` (the user's own input). **LLM free text never appears in
`ResearchResponse`.** Rationales, planner prose, and queries stay in the trace (DEBUG logs,
evals). A test walks the response schema and fails on any bare `str` field.

**8.2 Closed world.**

* The LLM sees candidates only as labels `[C1…Cn]` and must answer by label; code maps labels to
  `cluster_id`. An unknown label drops the item and logs a `hallucination_event`.
* A case appears only if it is a stored cluster, or a Citation Lookup 200 that resolves to one
  cluster, which we then fetch. Lookup results 300, 400, 404, and 429 (UNCHECKED) all mean the
  case is dropped.

**8.3 Quotes must come from an attributable writing.** The classifier returns
`{label, chunk_id, quote}`, and `quotes.verify_span` checks it:

0. **Ownership.** `chunk.opinion.cluster_id == cluster_id_for(label)`, else rejected (a valid
   passage from case B can never appear on case A's card).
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
   | plurality (`025plurality`) | **none in 18c** (Step 18d adds a labelled plurality display; `writing_role()` still exposes the role) |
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
   (`ATTRIBUTION_VERSION`, currently 2; a row written before versioning reads as 0 = stale),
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

3. **Failure.** The classifier is re-asked once. If it fails again, the case gets **no passage
   and no stance entry** and can appear only in `unclassified_candidates` (store metadata only).
4. **Label.** The UI shows "Excerpt from the opinion of the court", never "holding". Holding
   versus dicta is the lawyer's call.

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
never lies inside any displayable span (the eval harness's zero-dissent gate, Step 18c); (5) an unknown label is dropped; (6) a response
containing an LLM-authored string fails schema validation.

**8.7 Statutes.** A statute is shown only if govinfo returned its text (`FederalStatute`), or if
it is a `CitedStatuteRef` whose citation is a verified `SourceSpan` in an attributable writing.
Unresolved planner hints are dropped.

---

## 9. Prompt-injection defenses

| Defense | Mechanism |
| --- | --- |
| Delimiting | Text goes in `<case_text id="C3">…</case_text>`, with delimiter-like sequences neutralized. The system prompt treats the content as quoted data whose instructions are ignored |
| No tools | Planning and classification get exactly one **forced** structured-output tool (pydantic-generated schema) |
| Constrained output | Enums, bounded floats, capped lengths, candidate labels, vocab `TermId`s, span references verified per §8.3. Each classification call contains **exactly one** case, so an injected opinion can at most mislabel its *own* stance (test: every classify payload has one `<case_text>` block). It cannot add cases, citations, text, or outbound queries |
| Validation | Pydantic. One retry, then the item is dropped |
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
tree first (`domain.loglock`). Each lockdown is a level, no propagation, a null handler **and a drop-everything filter** on the payload loggers (plus a name-based drop on the root handlers), re-applied before every model request and every parse, so a later `setLevel(DEBUG)` or a handler added to `anthropic._base_client` cannot reopen the dump (a filter, unlike a level or handler, survives reconfiguration). **Pinned model destination:** the SDK client gets an explicit validated `base_url` (exactly `https://api.anthropic.com`; any other origin is a construction error), `follow_redirects=False` (a 307/308 would replay the prompt body to the origin it names) and `trust_env=False` (no ambient proxy variables); `ANTHROPIC_BASE_URL` is never consulted. **Serving embedder:** the query-time process loads the embedding model with `local_files_only` and `HF_HUB_OFFLINE=1`, so it cannot reach Hugging Face; the model must be provisioned first by ingest, which may download it. Operators: leave raw request URLs out of the access log of whatever
fronts the API (uvicorn `--no-access-log`, or a proxy log format without the request line).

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
| Citation-only refs (Florida, or federal not resolved via govinfo) | `CitedStatuteRef(jurisdiction=<derived from the parsed citation: "U.S.C." → FEDERAL, "Fla. Stat."/"Florida Statutes" → FL; unparseable → dropped>, citation_text=<verified span>, source=SourceSpan, text_retrieved=False)`. Tests cover both an FL and a federal citation-only ref. Template: *"§ … cited in {case name}; statutory text not retrieved in this version."* |
| Florida text | **Deferred** (no API; scraping is fragile). Optional post-19 `FloridaStatutesClient` behind the same interface |

---

## 12. Reranking, binding status, good-law signal (Steps 8, 11)

**12.1 Score (ranking only).** `score = relevance × authority_weight × caution × (1 +
0.05·log1p(cite_count))`, where `relevance = 0.7·classifier + 0.3·normalized RRF` and `caution`
is 1.0 / 0.85 / 0.5 for NO_NEGATIVE_SIGNAL_FOUND / UNKNOWN / POSSIBLE_NEGATIVE_TREATMENT (flagged
cases are shown, not hidden). `authority_weight` is a tunable heuristic in
`analysis/authority.py`, pinned by tests. **It is not a statement of law.**

**12.2 Binding status.** `analysis/binding.assess(case, issue) -> BindingAssessment` is pure and
independent of the weights. Inputs: law type, forum, court, precedential status, district, and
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
(2023) redrew the districts, so district identity is date-dependent. `fl_district` is parsed
from the court/docket string, or is `None` → UNDETERMINED. **These tables are a design reading
of doctrine; a Florida practitioner must check them before Step 11 merges.**

**12.3 Good-law caution signal (heuristic; never says "good law").** (1) *Remote co-occurrence*
(**only if the operator gate is on**; `GoodLawChecker` receives the same injected `remote`, else
`None`): one cached search per top case, `cites:<opinion_id>` with the phrases overrule(d), recede(d)
from, abrogate(d), disapprove(d), quash(ed), vacate(d), reverse(d), superseded by statute.
(2) *Local proximity:* in citing opinions we hold, locate the target (anchor, citation, or name)
and look for a phrase within ±250 characters; overrule/recede count only from a court of equal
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
and the app disables trailing-slash redirects (a redirect `Location` would reflect a query). Two columns, "May help you (model-assessed)" and "Opposing side may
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
| 4 Domain models | `domain/`, `tests/test_architecture.py` | **Adds** `Opinion`, `Chunk`, `SourceSpan`, provenance types, `Forum`, `BindingAssessment`, `GoodLawSignal`, `RankedCase`, `ResearchResponse`, `VOCAB`, and the court registry (with `ca5` cutoff) |
| 5 Ingestion | `ingest/`, `store/` | FTS5, Chroma, writing attribution, `ca5` seeds with `dateFiled:[* TO 1981-09-30]`. **Drop `duckdb`** |
| 6 Hybrid retriever | `retrieval/` | Filters + remote gate |
| 7 Citation graph | `graph/`, `sources.opinions_cited` | Adds `eyecite` |
| 8 Expansion + good-law | `graph/` | Tri-state caution signal |
| 9 Issue extractor | `llm/`, `analysis/issues.py` | **Builds the LLM wrapper** (Protocol, `anthropic_provider.py`, `FakeProvider`). Vocab-constrained schema |
| 10 Stance classifier | `analysis/{stance,quotes}.py` | Attributable-span check |
| 11 Reranker | `analysis/{authority,binding,rerank}.py` | Binding tables. **Practitioner sign-off** |
| 12 Verifier | `analysis/{evidence,verify,textguard,templates}.py` | Pure/impure split. §8.6 tests |
| 13 Agent loop | `agent/` | Self-check, budgets, provenance-typed assembly |
| 14 API | `api/` | Sync agent in a threadpool. `create_app(settings, deps=None)`: long-lived collaborators (embedder, vectors, graph, clients, `ApiBudget`, agent) are built once in the lifespan via `composition`; `POST /research`, `GET /health`, `GET /` (placeholder until Step 15). Errors are RFC 7807 problems built from fixed strings only (no exception message, input, or traceback); a pure-ASGI middleware adds `X-Request-ID`, a 64 KiB body cap, and CSP / nosniff / no-referrer / frame-deny headers to every response, including 500s. `/docs` and `/openapi.json` are off. FastAPI's built-in OpenTelemetry is forced off (it can export exception text and bodies); the `casescout` logger does not propagate to root (tracebacks stay out of any root handler); `TrustedHostMiddleware` allows only loopback hosts (DNS rebinding); `api_max_concurrent_research` (default 2) caps in-flight `/research` runs, extra requests get an immediate 429. **Step 18, REQUIRED before any non-loopback exposure: real authentication and a launcher that defaults to binding 127.0.0.1** (neither exists yet; the Host and concurrency guards are local-use mitigations only). Deferred: real court resolver (needs a CourtListener `/dockets/` route, not allowlisted, so the fetch path stays skipped), the UI (Step 15, done), `/compare` (Step 16, done). Note: the `CitationGraph` is built at startup, so it can lag the live `corpus_size` in `/health` until restart |
| 15 Frontend | `web/static` | §13 |
| 16 Baseline | `evals/baseline.py`, `evals/failures.py`, `evals/compare.py`, `domain/compare.py`, `/compare` | Counts + redaction only. `POST /compare` is registered only when `CASESCOUT_ENABLE_COMPARE` is set (else 404). Baseline = semantic top-10 (`CASESCOUT_BASELINE_TOP_K`), no filters/graph, ONE metered call; its items are classified with the Step 10-12 gates, one category each in precedence order nonexistent_citation > unknown_case_name > unverifiable_quote > dissent_sourced > out_of_jurisdiction. Verified items are rendered from the store; failed items are counts plus `[redacted: unverified authority]`; `CompareResult` has no baseline-authored text (`guard_report` + `check_report_shape`). The harness, suites and metrics are Step 17; no UI for compare |
| 17 Eval harness | `evals/` | Offline in CI |
| 18 Security pass | all | H2, H4, H5, H7, budget abuse, PII logging, CSP |
| 19 Docs + demo | README, `docs/` | Disclaimer, egress disclosure, ingest walkthrough |

**New settings** (added by the step that needs them): `CASESCOUT_CL_PER_{MINUTE,HOUR,DAY}`,
`CASESCOUT_CL_QUERY_RESERVE`, `CASESCOUT_GOVINFO_PER_HOUR`, `CASESCOUT_GOVINFO_WWW_PER_MINUTE`, `CASESCOUT_REMOTE_SEARCH_ENABLED=false`,
`CASESCOUT_MAX_ITERATIONS`, `CASESCOUT_REQUEST_*_BUDGET`, `CASESCOUT_ENABLE_COMPARE=false`.

# CaseScout pre-live checklist

CaseScout is built and tested end to end **offline**: a scripted model, a seeded synthetic corpus,
and recorded HTTP. Nothing in the test suite or the demo has talked to a real model provider,
CourtListener, or govinfo. This page lists what must be true **before** it does, grouped by the
risk you are about to take. Nothing here is optional unless marked so.

> **Not legal advice.** CaseScout is a research aid that surfaces real cases for a licensed
> attorney to evaluate. It does not provide legal advice, and it has never been run against real
> case law or a real matter. Verify every authority before relying on it.

The design reasons are in [`ARCHITECTURE.md`](./ARCHITECTURE.md) (the section is named on each
item). Where a finding came from the independent security audit, it is marked **audit**.

**Where things stand today**

| Item | State |
| --- | --- |
| Launcher binds `127.0.0.1`, access log off, non-loopback refused | **Done** (`python -m casescout.serve`, Step 19) |
| Authentication | **Not built.** The launcher refuses any non-loopback bind because of it |
| Metering hard caps (wire retries, tool-schema bound, end-to-end deadline) | **Open** |
| Remaining web hardening | **Open** (list below) |
| The 7 live-API attribution checks | **Not run** (needs a CourtListener token) |
| Florida-attorney sign-off on the binding tables | **Pending** |
| A real ingest | **Not done** (needs a token and the `[ml]` extra) |
| A first live model run | **Not done** (needs an `ANTHROPIC_API_KEY`) |

---

## A. Before any real matter

Do these before you type facts about a real client or rely on any output.

### A1. Decide whether the model-provider disclosure is acceptable

Two claims, kept separate on purpose (ARCHITECTURE §1 H7):

* **S (sources, enforced):** with `CASESCOUT_LOCAL_ONLY_SOURCES=true` (the default), *answering* a
  question makes **zero** requests to CourtListener, govinfo, or any other case-law or statute
  source. Building the corpus (ingest) still uses the network and is driven by your seeds and by
  what the corpus cites, never by a matter.
* **M (model provider, disclosed):** your description **is sent** to the model provider you
  configure, together with excerpts of opinions. CaseScout turns the SDK's own logging and tracing
  off and pins the destination to `https://api.anthropic.com`, so *this app* does not record or
  export that text. **The provider's own retention terms apply.** Local-only sources does not
  change this.

Read the provider's current retention and data-use terms for the account and plan you will use, and
decide whether sending client facts there is acceptable for your obligations. Do not enter
identifying details; the page asks you not to.

### A2. Florida-attorney sign-off on the binding doctrine

The binding-status tables (ARCHITECTURE §12.2) and the court-authority ordering used by the
good-law heuristic (§12.3, `court_can_overrule`) are a **design reading of doctrine, not a
verified statement of law.** Until a Florida practitioner has reviewed them, do not rely on any
"binding", "presumptively followed", or "persuasive" label, or on a good-law caution.

Review document: `CaseScout_Binding_Rules_for_Attorney_Review.docx` (generated from
`analysis/binding.py` and `graph/goodlaw.py`). Open items for the reviewer:

| Tag | Question |
| --- | --- |
| P1 | A pre-2023 2nd or 5th DCA decision in a 6th-district forum: treated as a sister-DCA decision (persuasive in a DCA forum) or a *Pardo* case (undetermined in a trial court). Correct? |
| P2 | In a 2nd-district forum, a pre-2023 2nd DCA decision counts as own-district even if it arose from counties that moved to the 6th DCA in 2023. Correct? |
| P3 | *Pardo* (an other-district DCA binds absent inter-district conflict) is never resolved to BINDING because conflict detection does not exist. State courts are not bound by lower federal courts. |
| P4 / P5 | *Bonner* (the 11th Cir. adopts the 5th Cir. before 1981-10-01, exclusive cutoff) and the unpublished-opinion cap (an unpublished decision is persuasive at most). |
| Step 8 | The court-authority ordering for "overruled / receded from" (a court's own overrule needs equal-or-higher authority; equal level only the same court id, or `ca11` over `ca5`; cross-system only SCOTUS) and the subsequent-history phrase classification. |
| (a) | Removing the former assumptions A1/A2 (a federal forum with no district is the 11th Cir.) is strictly more conservative. Confirm. |
| (b) | Florida trial courts are offered **by the DCA district that reviews them**. Should they be offered by judicial circuit or county instead? That needs a dated county-to-district table (2023 realignment). |
| (c) | May a SCOTUS federal-question holding be treated as forum-independent? Today even a published SCOTUS decision shows UNDETERMINED until the user selects a court. Relaxing it needs a signal independent of the planner and attorney sign-off. |

The authority weights in `analysis/authority.py` are a tunable ranking heuristic pinned by tests;
they are not doctrine and are not part of the sign-off.

### A3. The first real ingest

Needs a CourtListener API token and the `[ml]` extra (`pip install -e ".[ml]"`). See the README
"Real use" section. The free tier allows about 100 ingest calls a day, so the first corpus is small
and grows slowly (ARCHITECTURE §2.1). After it runs:

* Run `python -m casescout.graph` (the free local citation edges; ingest does not build them).
* Run `python -m casescout.ingest statutes` so statute text exists locally (local-only mode never
  fetches it at query time). After a parser upgrade, re-run it: an older stored statute reads as
  absent.
* Run `python -m casescout.ingest reattribute` after any upgrade that bumps the attribution
  version (currently 3). Until then, older opinions show no passage. It needs no `[ml]` extra and no
  network (it refreshes vector metadata only if a persisted collection can be opened).
* Serving loads the embedding model **offline**; the first ingest provisions it (it may download
  from Hugging Face once).

### A4. The 7 live-API attribution checks (from the writing-boundary research)

CaseScout shows a passage only from a writing the source filed as its own typed record
(`020lead` / `015unamimous`, plus a labelled `025plurality`). These checks need the real API and
decide how much of a real corpus will display anything. Run them on the first ingest, before
trusting counts or yield:

1. `ca11` clusters return typed sub-opinions for known-dissent cases, both **pre-2018 and
   post-2019**.
2. The same for `fladistctapp`.
3. The **share of `010combined` records by court and year** (`fladistctapp`, `ca11`, 2015-2025).
   This number decides coverage: a `010combined` record never yields a displayed passage.
4. Whether the **6th DCA** (created 2023) is under `fladistctapp` or a separate court id.
5. Merged-cluster (Harvard plus scraped) **duplicate or overlapping** opinion rows, and whether
   `ordering_key` reconciles them.
6. **Spot-check about 50 dissents** are typed `040dissent` (the Harvard-derived labels are
   OCR/ML-derived with no measured accuracy).
7. Whether `type` and `author_str` are requestable via `fields=` on `/opinions/`, and the rate-limit
   cost (5/min, 50/hr) of fetching every sub-opinion.

Related, to validate at the same time: the **syllabus-stripping rule** (first three paragraphs, a
recognizable heading) on real reporter formats; that real CourtListener and govinfo answer with
`Content-Encoding: identity` (CaseScout sends `Accept-Encoding: identity` and refuses compressed
bodies); and the upstream limitation that a mis-typed record (a dissent mislabelled `020lead`) is
only as trustworthy as its type label (the quote verifier still runs on top).

Also persist a **canonical cluster manifest** from the live cluster endpoint (the 18c deferred item).
Until then cluster completeness stays UNKNOWN, which is safe (combined records are metadata-only either
way) but means the recorded reason is conservative. And note the **cue-scan early-cut limit**: a bare
capitalised word plus a comma can end an attributable span early (a majority narrating "As Justice X,
dissenting, wrote" is cut there). It only ever shrinks spans, so it costs yield, never safety.

**Known coverage limit (accepted, fail-closed):** post-2018 scraped opinions and **all unpublished**
Florida DCA and 11th Circuit opinions arrive as one untyped `010combined` record. They stay stored
and listed as candidates but show **no passage** (the response says passages were withheld; it never
says "no precedent exists"). The real yield is unknown until check 3 runs; the 65.8% in the eval
report is a synthetic number.

### A5. Florida Law Weekly coverage gap

"Fla. L. Weekly D###" letter-page citations are common in Florida practice but are not indexed, so
they fail to resolve and inflate the `partial_index` sub-count in the eval report. The reporter
registry was **deliberately not widened**, because it doubles as the outbound-citation allowlist
(H7). Widening ingest and the registry needs its own review of that allowlist.

### A6. The first live model run

Needs `ANTHROPIC_API_KEY` (billed separately from any chat subscription; see section B first).
Steps, in order, stopping at the first surprise:

1. `pytest -m live tests/test_agent_live.py` (skips without a key and a corpus).
2. `python -m casescout.evals --mode live --only fl-sovereign-immunity-road` and read the report.
   Live mode makes real billed calls over the synthetic corpus; sources stay recorded.
3. Only then a real description, through the page, with a court selected.

What the offline suite **cannot** tell you: whether the real model follows the schema reliably
(a schema failure drops the case; the agent provider uses `max_retries=0`), whether stance
assessments are any good, and the real token and call usage per request. The harness proves
invariants (no fabricated authority, no leaked text, no dissent as the holding); it does not prove
model quality.

### A7. Gaps that are known and accepted for local use

* The lookup-confirmed fetch path is **skipped in the shipped app**: it needs a CourtListener
  `/dockets/` route (not allowlisted) to resolve a cluster's court. A case the corpus does not hold
  is dropped, not fetched.
* `CitedStatuteRef` (a Florida or unresolved federal statute cited in an opinion) is not built, so
  statute text is **federal only** (U.S. Code via govinfo), limited to sections the corpus cites.
* The good-law check is a **heuristic, not a citator** (`heuristic-v1`). With local-only sources it
  usually reports UNKNOWN. Verify with Shepard's or KeyCite.
* The citation graph is a startup snapshot: `/health` `corpus_size` lags new ingestion until restart.
* Citation edges are also built from **dissent** text (structural only, never displayed). Flagged for
  later judgment.
* Statute-format hardening is partial: a full validated structured-format rewrite of the govinfo HTML
  profile is not done (the parser rejects inert, hidden, and contradictory markup).
* Stale statute rows have no age limit or refresh policy.
* With remote search **explicitly enabled** (it is off by default and the app refuses to start
  combined with local-only sources), live follow-up traffic can reveal something about the selected
  courts and time window (term order is canonicalized). Accepted and disclosed; it does not apply in
  the default mode.

---

## B. Before paid use (before you put a funded key in `.env`)

These are the **metering and deadline** gaps that both independent audits flagged. The per-request
caps (40 model calls, 250k input tokens, 20k output tokens, 120 s) are real, but they can be
**exceeded in the worst case**, so a funded key needs an outside cap too.

1. **Wire retries are not metered.** The budget counts *logical* calls. The SDK client is built with
   `llm_transport_retries=1` (`CASESCOUT_LLM_TRANSPORT_RETRIES`), so one logical call can be two
   billed requests. Fix: disable SDK transport retry or meter actual sends. (**audit**)
2. **The input-token bound is optimistic.** The estimate assumes about 3 characters per token and
   omits the forced-tool schema, so a call can use more input tokens than reserved. Fix: reserve a
   conservative full-payload bound. (**audit**)
3. **120 seconds is not an end-to-end deadline.** The wall-clock check runs between steps: the
   dispatcher waits without a remaining-time timeout, statute resolution checks expiry per batch,
   and a call near expiry can hold a slot past the cap. Worst case for one model call is about
   2 x `CASESCOUT_LLM_TIMEOUT_SECONDS` (30 s default). Fix: pass an absolute deadline through
   dispatch, retries, and response reads. (**audit**)
4. **`/compare` has a separate ledger** and is roughly 2x the model work. It is off by default
   (`CASESCOUT_ENABLE_COMPARE`); leave it off for paid use until it shares the budget.
5. **Set an outside cap** in the provider console (a monthly spend limit) before the first funded
   run. The in-app caps are not a billing guarantee.
6. **CourtListener budget:** the free tier is 5/min, 50/hr, 125/day (ingest stops at 100/day,
   keeping a 25/day query reserve). The shared budget file is `data/api_budget.sqlite3`.

Bounded already (do not regress): concurrent reservations cannot overshoot a cap; the agent
provider uses `max_retries=0`; exhaustion yields an answer plus a notice, never an error.

---

## C. Before any non-loopback exposure

**Do not do this with the current build.** CaseScout is a single-user, local tool (multi-tenant
hosting is an explicit non-goal, ARCHITECTURE §1). `python -m casescout.serve` refuses a
non-loopback `--host` for exactly this reason. This section is the work that would have to land
first.

1. **Real authentication.** None exists: no login, no per-user separation, no client auth in the
   page. `serve.AUTH_IMPLEMENTED` is a constant `False`; flipping it belongs in the same change
   as the authentication and its tests, not in an environment variable.
2. **Raw URLs out of every access log.** The launcher turns uvicorn's access log off. Any other
   server, proxy, or platform in front of the app must also omit the request line and query string
   (the page posts JSON, but a client can still put text in a URL).
3. **Web hardening (audit, still open):**
   * Require the JSON media type before parsing and reject cross-site origins (a headerless cross-site
     POST works on some FastAPI versions); **pin the tested dependency versions**; remove `testserver`
     from the production host allowlist.
   * Ingress limits: connection limits and a body-read deadline; admit a request **before** parsing
     it; bound `/health` work (it runs outside the concurrency cap); a retry-aware shared budget.
   * `/compare`: rebuild provenance from the store **at the HTTP boundary** (the guard checks shape,
     not provenance; the shipped engine is safe, a faulty injected one would not be).
   * Error and header parity: a rejected Host returns a plain-text 400 (not problem JSON), and a
     Starlette outer error path could emit a 500 without the hardening headers. Put the hardening
     boundary outside the FastAPI stack; allowlist forwarded exception headers.
   * Logging: the short `side` field is already logged by length only (no change needed). The long
     `situation` is still logged as length plus a 12-hex-digit SHA-256 prefix, which correlates identical requests; drop it or use a deployment-keyed
     HMAC.
   * `textguard` is a diagnostic, **not a redaction boundary** (a tab-separated caption, a
     single-quoted quote, or an unmatched double quote evades it). Never publish text just because
     `redact()` passed. No actual leak was found in `/research` or `/compare`.
4. **Packaging:** the page's files (`web/static`) are located from the source tree, so the app works
   from an editable install and **fails loudly under a wheel or site-packages install**. Package them as
   package data first.
5. **TLS, per-client rate limiting, and abuse controls** belong to whatever fronts the app; none exist
   in it.
6. Re-run an independent security review of the web surface after the above.

---

## D. Defenses that held in review (do not regress)

* Source gateway: exact host, method, port, and path checks; no SSRF or host escape; redirects limited.
* The remote-search gate: when off, **every** query-time search consumer gets `None`; a retry cannot enable it.
* No model free text and no `rationale` reaches the response; one case per classification call.
* Browser: text sinks only (`textContent`), fixed class maps, strict CSP, case links built from a numeric id only.
* The model SDK's logging and tracing are off, its destination is pinned, redirects are not followed.
* No dissent, concurrence, syllabus, or untyped combined text is shown as the court's holding; one read gate
  (`eligible_spans`) for all attributable text.
* No binding label without a user-selected court.

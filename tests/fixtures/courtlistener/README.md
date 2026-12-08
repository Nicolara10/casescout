# CourtListener fixtures: SYNTHETIC

These files are **hand-built** to match the documented CourtListener REST v4 response shapes
(search, clusters, opinions, opinions-cited, citation-lookup). They are **not recorded responses**:
anonymous requests return 401, and no API token was available when Step 2 was written.

All names, IDs, citations, and text are obviously fake ("Example Plaintiff v. Example Defendant",
"999 F.9th 999"). Do not treat any value as a real case.

**TODO:** once a token is available, replace these with scrubbed recorded responses (remove the
token and any request headers) and re-check the DTOs in `src/casescout/sources/models.py` against
them, in particular the search `count` field, the `type` codes inside search hits, and the
`opinions-cited` URL-vs-ID fields.

Notes on shapes: search hits label opinions with *slugs* (`lead-opinion`, `dissent`, ...; upstream
`o_type_index_map` in `cl/search/constants.py`), while the opinions endpoint uses *codes*
(`020lead`, `040dissent`, ...). `next` URLs in these files are placeholders; tests rewrite them to
match the request, because the client only follows a `next` that preserves the original query.

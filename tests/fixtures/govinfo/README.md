# govinfo fixtures

Real responses captured from govinfo on 2026-12-08 (public federal data, no credentials in them).

| File | Source |
| --- | --- |
| `usc_42_1983.html`, `usc_28_1331.html`, `usc_15_78j-1.html` | `/content/pkg/USCODE-2024-title{N}/html/...htm` reached through `/link/uscode/{N}/{S}?link-type=html` (302) |
| `usc_42_1396a_trimmed.html` | 42 U.S.C. 1396a, **truncated** (first 40 statute lines + 30 note lines of a 920 KB original) with the field markers closed by hand; header, `documentid`/`currentthrough` and markup are unmodified |
| `granule_summary_42_1983.json` | `GET /packages/USCODE-2024-title42/granules/USCODE-2024-title42-chap21-subchapI-sec1983/summary` |
| `search_42_1983.json` | `POST /search` result for that granule |

The link service answers HTTP 400 for a section that does not exist (e.g. 42/999999).

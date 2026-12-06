# Shared fundamentals consumer contract

This is the consumer-side companion to the shared fundamentals producer specification in `Options-Selling`. It is intentionally documentation-only until a secure cross-repository delivery route is configured.

## Preserve the existing pipeline

The current `data_fetch.py` continues to load:
- cached Yahoo Finance price data;
- cached Yahoo Finance `fund_data`, including `debtToEquity`;
- fresh Yahoo Finance quarterly financials.

The current `/tmp/nifty500_cache` remains local to this repository's Actions runner/cache. It is not shared with `Options-Selling`. Do not replace it or change its cache key.

The current Contra/Momentum debt-to-equity checks and scoring remain exactly as they are. Official total borrowings must be exposed as a separate optional data layer, never mapped into `debtToEquity` or `de_ratio`.

## Expected optional input

File name: `shared_fundamentals_v1.csv`

The producer contract defines the full column list and evidence rules. The consumer should validate at minimum:
- schema version is `1`;
- symbol is non-empty and normalized to uppercase;
- snapshot date is present;
- status is one of `VERIFIED_ZERO`, `VERIFIED_NONZERO`, `PENDING_VERIFICATION`, `NOT_APPLICABLE_BANK`;
- source, publication date, reporting period, and provenance fields are present for verified values.

Keep the imported data in a separate mapping keyed by NSE symbol, for example `official_fundamentals[symbol]`. Do not mutate the existing `fund_data` dictionaries.

## Consumer semantics

| Status | Meaning to consumer |
|---|---|
| `VERIFIED_ZERO` | Official evidence confirms zero total borrowings |
| `VERIFIED_NONZERO` | Official evidence confirms positive total borrowings |
| `PENDING_VERIFICATION` | No conclusion; do not treat as zero or nonzero |
| `NOT_APPLICABLE_BANK` | Verified bank exemption under the Options-Selling rule |

`debt_to_equity` from Yahoo Finance is a distinct secondary metric. It may continue to support existing Swing-Trading rules, but it must not change the official borrowings status.

A missing file, malformed row, unknown schema version, or stale snapshot must disable only the optional shared-data layer. The existing screener must continue using its current inputs and clearly log that the shared layer was not loaded. Never silently substitute Yahoo data for official borrowings.

## Smallest code change after delivery is available

1. Add a standalone `shared_fundamentals.py` reader and focused tests.
2. Add one optional load call in `main.py` after `load_market_data(nifty500)`.
3. Keep the result separate from `fund_data`; initially expose it for reporting/audit only.
4. Do not alter `data_fetch.py`, `contra_screener.py`, `momentum_screener.py`, scoring thresholds, Sheets exports, or workflow cache behaviour.
5. Only consider a strategy-specific rule change after separate user approval and a point-in-time validation.

## Delivery prerequisite

This repository is public; `Options-Selling` is private. The current workflows do not have a shared cache or a preconfigured cross-repository credential. Do not add an unauthorised token, expose a private artifact, or assume a public data publication is acceptable. Automatic loading remains disabled until an explicitly authorised private delivery mechanism is configured.

## Current source limitations

The existing Yahoo Finance collector requests `debtToEquity` and quarterly financials; it does not establish official total borrowings. Existing cache files are pickle snapshots in `/tmp/nifty500_cache`, not a durable shared dataset. Therefore, the official shared layer is additive and currently unavailable; existing screening behaviour remains unchanged.

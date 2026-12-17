# BTC ST AI Prediction (paper only)

Consumes existing closed BTC spot 15m snapshots; no new exchange calls or order paths. Forecasts endpoint BUY probability of ST and ST-MA and price-up probability at +15 and +60 min. Baseline persistence, smoothed historical buckets, Gemini, and adaptive ensemble are stored separately. Evaluation uses exact horizon snapshots only; missing or flat-price results are not treated as losses. Historical outcomes available only after their timestamp. Gemini weights use rolling paired Brier scores (30 samples minimum, 20–80% bounds). No self-modifying source code or trading decisions.

Enable after reviewing and running tests:
- BTC_ST_AI_PREDICTION_ENABLED=1
- BTC_ST_GEMINI_DAILY_LIMIT=96 (module cap only; shared Gemini account quota may require a lower value)
- BTC_ST_GEMINI_MODEL (optional; default existing BTC_SCALP_GEMINI_MODEL or gemini-2.5-flash)
- Existing GEMINI_API_KEY and CRASH_REPORT_R2_* credentials, DATA_DIR persistent mount.

Private R2 prefix: btc-ai-trend-prediction/v1/daily/YYYY/MM/YYYY-MM-DD.parquet, ZSTD. Observations and immutable forecasts plus matured outcomes are retained; daily object is updated as outcomes mature. Local SQLite state is the working cache; an empty cache restores up to 30 days from R2 with checksums. Do not run multiple writers for this prefix. No public bucket/URL. Logs: FORECAST, GEMINI_USAGE, ARCHIVED, RESTORE, GEMINI_FALLBACK.

Run: python -m unittest test_btc_st_ai_prediction
Use a non-trading test environment for integration and credential verification before enabling on the live worker. No new Sheets tabs yet. R2 reads by ChatGPT require a separate authorized export/presigned link.

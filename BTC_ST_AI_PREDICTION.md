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

## V2 shadow evaluation (optional, independent)

Set `BTC_ST_AI_V2_ENABLED=1` in a non-trading test worker after review. Default is off; V1 remains unchanged, including its existing Sheets, Gemini budget, real trading policies and R2 format. V2 uses only the existing BTC closed spot 15m snapshots and the V1 predictions/research already generated, no new exchange requests or Gemini calls.

Forecast every fresh 15-minute close for 15/60-minute horizons. Each forecast is immutable. Thresholds are chosen by F1 using only complete mature windows from the trailing 14 days (minimum 96 samples, 8 observed flips, 8 alerts); otherwise the model abstains. Candidate scores are ATR-distance proximity and V1 opposite endpoint probability, not calibrated any-flip probabilities. Predict continuation as the complement of the early warning. Actual reversal means any intermediate closed ST or MA flip, including flip-back; windows are overlapping and counts are not unique reversal events. Report reversal recall, alert precision and continuation precision separately. No-lookahead gaps remain unresolved.

Price probability is a Brier-weighted blend of available V1 hybrid, Bayes 15-minute and horizon-specific Monte Carlo using common matured samples and shrinkage; the Bayes 15-minute value is only an input proxy for 60 minutes. No direct order signal. Virtual BEKLE for untrained/reversal warnings or price confidence within 5 percentage points of 50%; evaluate quiet windows by maximum absolute close-to-origin movement below 0.5%. This does not measure intrabar highs/lows or trading PnL. The 0.5% and 5-point thresholds are initial research parameters.

V2 results use separate SQLite tables and checksum-verified ZSTD Parquet prefix `btc-ai-trend-prediction/v2/daily/YYYY/MM/YYYY-MM-DD.parquet`. On first activation restore up to 30 days; V1 archive remains unchanged. Single writer only. Four-hour Telegram summary (when existing Telegram reporting is enabled) and 15-minute logs; the V1 sheet/dashboard is intentionally not modified. No integration with entry gates or any order execution.

Run `python -m unittest -v test_btc_st_ai_prediction test_btc_ai_prediction_v2` (requires pyarrow for Parquet test).

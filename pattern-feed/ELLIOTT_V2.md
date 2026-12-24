# Elliott V2–classic–1 (paper research)

BTCUSDT / ETHUSDT Binance spot closed OHLC only. Fixed 20-day study
starts 2026-12-25 02:15 TRT (2026-12-24 23:15 UTC), closes 2027-01-14
02:15 TRT. Each timeframe initializes from a fixed 320-bar pre-study
window. Cold process restarts replay that same window and all study
bars; subsequent requests pull only missing closed bars. No order calls.
The previous feed and indicator research remain unchanged.

- Confirm significant alternating pivots on a close reversal of 1.8 ATR,
  with at least 3 bars after the extreme. Confirmed extrema never move.
- The supported model is the textbook non-truncated impulse and simple
  zigzag-like ABC, not every Elliott variant. Wave 2 cannot break the
  origin, wave 4 cannot overlap wave 1, wave 3 cannot be the shortest
  completed impulse. Whole intervening wick ranges are checked.
- The fixed classical research profile requires wave-2 retracement 38.2–61.8%
  and wave-4 retracement 23.6–38.2%. These are experimental inclusion
  rules, not universal Elliott laws or probabilities.
  Prefer continuity with the last count, then longer confirmed structure,
  then Fibonacci fit. Alternative is visible but not traded or scored.
- A proposed wave 2 is observational only. For later candidate waves,
  issue at new pivot confirmation only if neither target nor forecast
  invalidation was touched since the pivot. One open forecast per pair/TF;
  never rescore or revise it on later closes. A new count needs a new
  confirmed pivot after resolution. Record the nearest band boundary as
  the test target and report structural and forecast invalidation separately.
- At issue, store MACD/RSI momentum, RSI divergence, candle direction and
  3-bar price break. Confirmed subgroup uses momentum OR divergence AND
  candle OR price break. The primary cohort is unchanged by these signals.
- 12 closed bars per timeframe (3h, 12h, 48h, 12d). Hit/fail is first
  touch; both in the same bar = ambiguous, timeout = miss. Open/ambiguous
  excluded from headline rate, counts visible. After 20 days, resolve
  existing test forecasts, do not issue new ones.
- Higher-timeframe current direction is context, not a forced fractal
  count or an input to backtested outcomes.
- /waves retains the legacy payload; each series has a version-tagged
  v2 object. Existing private R2 mirror archives the complete series,
  including v2, without restarting or changing the worker. V2 metrics
  are distinct from v1; archive container continues using elliott/v1/.

Reference videos (transcripts reviewed):
- https://youtu.be/CN3quZ4vKBY — use confirming price/momentum evidence,
  subjective counts, hindsight limitations.
- https://youtu.be/92YMKnBP2DE — classical impulse, Fib pullbacks,
  completed correction, distinguish reversal evidence from counts.
- https://youtu.be/tWTxqfWhU5k — standard rules, Fibonacci guidelines,
  correction and wave alternation.

This is a test of one deterministic interpretation, not proof of
predictive power or a forecast of investment returns.

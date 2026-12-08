# Bull Bounce – paper only
Enabled by default on the existing MRP worker; set `BULL_BOUNCE_PAPER_ENABLED=0` to disable.
No order/account APIs, no broker imports, no CoinBeacon calls.
- Use the existing fresh all-market futures WS ticker and validated USDT-M perpetual metadata.
- Rank 24h gain 10–20% by quote volume; at most 20 candidates and 10 concurrent pending/open simulations.
- Independent Binance public 5m WS; aggregate contiguous closed 5m bars to 15m; no changes to Crash subscriptions.
- Relative volume = rolling 24h base volume / mean base volume of the previous 50 completed UTC daily bars. ATR14 recorded, not a filter.
- 15m proxy for first pullback: consecutive >=2 green then 1–3 red 15m candles, and a later closed 5m green candle closing above prior red 5m high; pullback stays above impulse low. No entry above impulse high.
- One prospective paper fill at the next future 5m opening after discovery, no historical/retroactive signals. A fill below support is invalidated. TP 1%; record potential stop touch at pullback low separately; no active SL in this paper TP comparison. Track adverse excursion and upside; timeout 8h. Candle OHLC cannot determine intrabar order; same-bar potential stop/TP tagged.
- Shared low-priority `paper_get`; max one 51-daily/99-5m REST call initiated per minute (weight 1), only missing history. Defer under live priority or budget. No fabricated gaps/fills. Warmup can take longer or skip a symbol with insufficient data.
- Persist paper state and daily reference on DATA_DIR/bull_bounce/state.json. Publish dedicated Google Sheet "Bull Bounce" and gzip R2 records under bull-bounce/YYYY/MM/DD/. Publish at most every 15m, retry failures. Sheet timestamps UTC. Returns exclude fees/slippage/funding.
- Test: python -m unittest test_bull_bounce test_crash_paper_rest_priority test_crash_rest_budget -v

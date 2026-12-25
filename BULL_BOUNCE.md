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

## Unlimited parallel follow-up (v2)
- The original 8h detector, paper cap, signal filters and legacy sheet are unchanged. Each existing/new signal receives a separately persisted follow-up; a legacy invalid next opening is observed as a hypothetical entry, flagged separately. Never route an order.
- After the prospective 5m open, maintain the minimum price excursion until the first +1% TP touch without timeout. The TP candle low is included conservatively (intrabar order unknown). Missing candles pause advancement; fair low-priority paginated history repair, one request per 90 seconds maximum, never treating missing data as failure. Delisted/no-data rows remain unresolved.
- Legacy valid entries/TP reuse the previously observed cursor and MAE; old signals have unknown trend context. New signals use Binance spot closed BTC/ETH 15m and 1h bars at confirmation time, ST ATR10 x3 and STMA EMA100 +/- 0.5 ATR with the MRP trailing-band algorithm. Never substitute a current snapshot for an older signal.
- Records publish to a separate "Bull Bounce Takip" worksheet and typed daily ZSTD Parquet snapshots under private R2 bull-bounce-followup/v2/YYYY/MM/DD/records.parquet; original JSON remains. Sheet has 8/24/48/72h outcomes plus unlimited TP status, MAE, and data-gap markers. Unlimited TP/given-entry ratio is a to-date statistic, not a final success rate. Horizon rates exclude unchecked windows.
- Run: python -m unittest test_bull_bounce test_bull_bounce_followup.

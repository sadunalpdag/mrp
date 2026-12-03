# Bull Flag video-inspired paper comparison
New Binance futures Bull Flag discoveries on 15m and 1h are marked for an isolated
paper comparison; Bull Pennant, 4h/1d, existing entry offers and real orders are unchanged.
The observer is enabled by default within the existing Bull Pattern worker
(`BULL_FLAG_VIDEO_SHADOW_ENABLED=0` disables marking new discoveries).

At the 8h/24h follow-up, fetch up to 160 **pre-discovery** 15m candles with an
explicit time cutoff (maximum four extra historical requests per scan, after entry
notifications). Hourly setup candles use complete UTC hour groups. The independent
local candle model does not assert exact CoinBeacon geometry: 3+ consecutive green
candles, 2–4 consecutive red candles, max 50% retracement, rising pole volume,
lower pullback volume, EMA9 proximity of 0.5%, no top rejection or failed breakout.
EMA distance and candle-shape thresholds are research interpretations, not exact
video rules. The first/second pullback ordinal is unknown, not fabricated.

For both setup timeframes, a later **closed 15m** candle must close above the prior
high and setup trigger with increased volume. Paper fill is the next 15m open;
target +1%, stop at the setup's pullback low. Both hit within one candle is ambiguous.
Setup metrics and paper results are saved in the existing SQLite and R2 payload.
BULL_PATTERNS_LEARNING gains two summary columns (setup, 24h outcome). No account
balance, broker order, real entry gate, TP or leverage changes.

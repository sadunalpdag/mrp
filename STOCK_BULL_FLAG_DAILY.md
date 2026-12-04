# Daily stock Bull Flag paper research
Independent, disabled by default, does not submit real orders or change Crash Bounce/CB2.
Set STOCK_BULL_FLAG_PAPER_ENABLED=1 and TICKERDB_API_KEY (also accepts Tickerdb, TickerDB,
TICKERDB or tickerdb). Never store credentials in git.
Uses Binance Stocks market-data exchangeInfo with BINANCE_STOCKS_API_KEY or
existing BINANCE_API_KEY (may need Stocks market-data access). This is US equity
Stocks, not USD-M perpetual contracts. Missing/denied access defers the scan.
At 01:00–09:30 New York time before each actual NYSE session, retrieves the
previous session's daily TickerDB stock Bull Flags (immature/mature, no breakout).
TickerDB support/resistance are general asset levels, not guaranteed flag-channel
boundaries. Missing or invalid levels are skipped. Four independent limit-buy
simulations are S+(R-S)*{1,2,3,4}/8, excluding exact support. TP = 1% above actual
simulated fill; a gap below the planned limit uses opening price. Next calendar
day, check closed 5-minute Yahoo regular-session OHLC via yfinance (unofficial
Yahoo client; market data and Binance execution price may differ). No same-bar
TP is counted unless opening price or close establishes sequence; ambiguous
outcomes explicitly marked. No commission/slippage is applied. No partial data
is credited as a win; a missing session remains pending. No new entries are
created retroactively after market open. Open at end of session is recorded
with mark-to-market percent and is not a TP.
Persistent ledger /data/stock_bull_flag_paper.sqlite3; separate worksheet
STOCK_BULL_FLAG_DAILY in existing spreadsheet (STOCK_BULL_FLAG_SHEETS_ID
overrides BULL_FLAG_SHEETS_ID, CRASH_SHEETS_TARGET_ID or default). Sheet updates
only after successful scans/results; includes right-side daily summary. Existing
service-account Sheets permissions must allow worksheet creation. 

Normal paper mode uses Binance matching and logs Binance HTTP status separately. Set
STOCK_BULL_FLAG_TICKERDB_ONLY=1 for diagnostics only (no Binance calls or new paper
entries). Successful TickerDB snapshots are cached per source date and shown as
BINANCE PENDING until verified; no paper entries are invented when Binance fails.

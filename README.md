# HedgingLab | PCHIP normal

Python 3.12. Run the commands from the extracted directory. The CSV shipped here
is the training SOFR effective-date series. Supply the lab's market files via
the command line. On Windows:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m unittest discover -s tests -v

On Linux/macOS, substitute .venv/bin/python. Training:

    python -m experiments.benchmark_robustness.submission --config train --mode normal --verify-benchmark --excel TRAIN.xlsx --parquet TRAIN.parquet --sofr data/SOFR.csv --output-dir output/train

Expected score 443806178.109 USD² on all 297 sessions through 2021-02-26.
The verification tape is used only after trading decisions have been calculated.

Reserved test after release:

    python -m experiments.benchmark_robustness.submission --config test --mode normal --excel TEST.xlsx --parquet TEST.parquet --sofr TEST_SOFR.csv --output-dir output/test --one-page-pdf

The front Excel sheet is COJ21 for training and COZ22 for test, with date,
settlement, bid and ask columns. Parquet columns: date, option_ticker, expiration,
actual_underlying_ticker, strike, option_type (Put/Call), settlement_price,
underlying_settlement, time_to_expiry_days, option_bid, option_ask, underlying_bid,
underlying_ask. For the back future, prices come from the matching underlying
rows in the Parquet. SOFR columns: observation_date and SOFR (percent, effective
date). Include the preceding SOFR business day. The included series only covers
training. Supply the test SOFR data when they are released.

The test issue is 2021-04-06, October 2022 fixing month, COZ22/COF23, and the score
ends on 2022-10-31. The 21 fixings roll on 2022-10-28. Later market rows do not
enter the score. Scores include inception and execution vs settlement. Quotes
and settlement are interpreted as contemporaneous end-of-day snapshots.

The file output/test/hedging_score.pdf contains the required single page.
submission_daily.csv preserves inventory, daily P&L, and execution diagnostics.
submission.json gives the score and final inventory. Inspect fully_closed,
terminal_positions and terminal_open_options. Offsetting orders must have
executable quotes. Open inventory is marked through the cutoff. ICE settlements
published later never retroactively enter that score.

If applicable supply an ICE monthly Brent futures cash-index file with
--final-future-settlements ICE_index.csv. Columns: ticker, last_trade_date,
publication_date, cash_index. A necessary missing final settlement triggers
an explicit error if the future stays open after its last trade during the
scored window. The replay assumes standard ITM automatic assignment and absence
of early or discretionary exercise and EFP delivery. Some daily option marks
are inferred from same-expiry options when the settlement is unavailable.
Funding uses daily SOFR ACT/360, and the collar discount proxy is flat at the
last published overnight SOFR. Proxy futures are never opened voluntarily,
but a future delivered by assignment may be offset with a current quote.

The delivery engine and CLI support normal mode. Emergency, cap2 and other
experimental strategies and their tests are on research/hedging-experiments.
The normal option-risk diagnostics are retained for audit comparisons.
No depth is inferred from historical bid/ask quotes.

The Git layout is a flat extraction of the audited runtime. The original source
commit was c23884c502d7ee558b8b136a13aad366b7d1ec15. The audited distribution ZIP
has SHA-256 aa658ab8eb38cc2f843e01d087759b008ca2a33bb47b3a17fe15a18c4082babd.
Neither the nested archive nor a Git checkout is a runtime dependency.
The optional frozen tape can be placed at output/futures_overlay/benchmark_daily.csv
for a daily reconciliation with --verify-benchmark.

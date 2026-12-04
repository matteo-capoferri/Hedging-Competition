Experiment on the pinned c23884c strategy with the HedgingLab Annex B calendar.

From the repository root, use the same Python environment as the backtest. The
experiment uses COJ21 and COK21 only, with the original training files in the
parent of the repository. It writes diagnostics under output/futures_overlay.
The archived option path is reconstructed with its original runner if absent.

```
python -m experiments.futures_overlay.run
python -m experiments.futures_overlay.option_blackout
python -m experiments.futures_overlay.second_future
python -m unittest discover -s tests -q
```

The first command fixes the actual option book after trading, changes only the
front futures target and keeps the original second futures path. An alpha of
zero is the benchmark, reconciled against the pinned training result. Every
mode uses the same unshocked marks. Sticky strike freezes both leg IVs for the
collar and the IV for each held vanilla. Sticky moneyness transports each
vanilla with its own same-expiry smile anchored to its unshocked IV. Legacy uses
sticky moneyness for the collar and sticky strike for the vanilla. Proxy
underlying moves use the original causal price beta.

The second command removes executable option quotes on each fifth trading
session and reruns the original option strategy. Marks and calibration remain
available. Synthetic option disappearance and maturity extension in the first
command are frozen-book tests, separate from the execution replay.

The end-to-end runs use source code pinned by commit hash. The baseline CSV
hash and source option tape hash are in summary.json. The strategy and the
cost model used by the production backtest are unchanged by this experiment.



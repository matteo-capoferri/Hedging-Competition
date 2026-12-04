# Vega hedging experiments

From the repository, run the archived Annex B training path with the same
training Parquet, Excel and SOFR files as the futures experiment. The pinned
option replay is under output/robustness_audit/c23884c_18_2. The benchmark ledger
is under output/futures_overlay. Both are included in the benchmark bundles.
The diagnostic can be run with these commands.

    python -m experiments.vega_overlay.run
    python -m experiments.vega_overlay.run --execution-stress
    python -m unittest discover -s tests -q

Supplying --mode with a candidate name runs only that candidate and the benchmark. Repeat the flag to select more candidates.

The experiment writes separate ledgers for baseline, bucket_zero, bucket_delta,
market_quote and level_skew to output/vega_overlay. The reference collar,
calibration universe and option marking rules are fixed across policies.
The current checkout uses linear interpolation. The pinned replay uses its own
PCHIP implementation. The interpolation helper and tests cover both.
All caps use the baseline lots observed on the current session. Unit quantities
are lots; node or level vega is USD per unit decimal IV before report scaling.


The optional covariance coverage study can be reproduced with
python -m experiments.vega_overlay.covariance. It uses only prior sessions and
keeps realized prices of the test set outside the experiment.

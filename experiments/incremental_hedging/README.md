# Incremental hedging audit

From the repository root, with the original training files in the parent directory:

    python -m experiments.incremental_hedging.interpolation
    python -m experiments.incremental_hedging.greek_checks
    python -m experiments.incremental_hedging.run --execution-stress
    python -m experiments.incremental_hedging.linear_risk
    python -m experiments.incremental_hedging.pnl
    python -m experiments.incremental_hedging.profile_gamma
    python -m unittest discover -s tests -q

Use repeated --mode flags to limit the new replay to particular alternatives.
The archived comparator, its options tape, prior attribution and held tapes
are included in the audited bundle. The training input hashes are in the
manifest. None of the diagnostics selects or opens a new production strategy.
The PCHIP/options benchmark is validated at a per-day level before analysis.


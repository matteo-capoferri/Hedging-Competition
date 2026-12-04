"""Package the operational runner and the immutable PCHIP archive together."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "output/robustness_audit/c23884c.zip"
SOURCE_HASH = "58efd281f1eb582eeccb9d96a177abd560652c5cdee7a2029c13768b23930904"
FILES = (
    SOURCE, "data/SOFR.csv", "output/futures_overlay/benchmark_daily.csv", "tests/test_pchip_operational.py",
    *(f"experiments/futures_overlay/{n}.py" for n in ("archive", "market_risk", "attribution", "run")),
    *(f"experiments/benchmark_robustness/{n}.py" for n in (
        "submission", "operational", "lifecycle", "emergency", "protection", "check_operational",
        "operational_stress", "package_operational")),
)
README = """# HedgingLab PCHIP operational runner

The source archive is pinned and replayed from raw Excel, Parquet and SOFR only.
The benchmark CSV is a verification artifact and never generates orders.
Install the requirements and invoke these commands from the extracted directory.

    python -m unittest discover -s tests -q
    python -m experiments.benchmark_robustness.submission --config train --mode normal --verify-benchmark --excel PATH --parquet PATH --sofr data/SOFR.csv
    python -m experiments.benchmark_robustness.submission --config test --mode normal --excel PATH --parquet PATH --sofr PATH
    python -m experiments.benchmark_robustness.operational_stress

Normal mode always targets zero voluntary front futures. A clearing position
can remain after expiry when a real offset is unavailable. The score window
ends at the last October fixing on the test and the last February fixing on training.
Final open inventory is reported explicitly in submission.json and is marked to
market through the last scoring session. It is not treated as liquidated.

Emergency and cap2 are opt-in research comparisons. Emergency starts only on
evidence of a failed relevant order or an unfilled option expiry. It attempts
substitution before a gated futures adjustment. Cap2 is the low-lot comparison.
The original fixing calendar, collar pricing, and futures-style cash rules apply.

An optional --final-future-settlements CSV contains the official ICE columns
ticker,last_trade_date,publication_date,cash_index. The index is booked on its
publication date when the position is still open. Option auto-exercise is
assumed in the absence of member overrides or early assignment notices. No
proxy trade or mark is invented when a required settlement is not available.
Exchange data need to include actual option expiries and final futures
settlements where relevant. Early discretionary exercise and EFP delivery are
outside the replay assumptions. Raw proprietary market files are supplied by the team.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    if sha256((ROOT / SOURCE).read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Pinned PCHIP source archive SHA-256 differs")
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive, "w", ZIP_DEFLATED) as out, ZipFile(ROOT / SOURCE) as pinned:
        for path in FILES:
            out.write(ROOT / path, path)
        out.writestr("requirements.txt", pinned.read("requirements.txt"))
        out.writestr("README.md", README)
        out.writestr("MANIFEST.json", json.dumps({
            path: sha256((ROOT / path).read_bytes()).hexdigest() for path in FILES
        }, indent=2))
    with ZipFile(args.archive) as out:
        if out.testzip() is not None:
            raise ValueError("Corrupt operational package")
    print(sha256(args.archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

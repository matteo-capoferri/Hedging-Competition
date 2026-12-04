from tempfile import gettempdir
from pathlib import Path
import hashlib,json,zipfile,shutil,tempfile
repo=Path.cwd()
p=repo/"output"/"benchmark_robustness"
temp=Path(gettempdir()) / "hedging_audit"
temp.mkdir(parents=True,exist_ok=True)
code=[
    "experiments/benchmark_robustness/submission.py",
    *(f"experiments/futures_overlay/{name}.py" for name in ("archive","market_risk","attribution","run")),
    "output/robustness_audit/c23884c.zip",
    "output/futures_overlay/benchmark_daily.csv",
    "data/SOFR.csv",
]
archive=repo/"output/robustness_audit/c23884c.zip"
assert hashlib.sha256(archive.read_bytes()).hexdigest()=="58efd281f1eb582eeccb9d96a177abd560652c5cdee7a2029c13768b23930904"
readme="""# Benchmark PCHIP for HedgingLab

Use the repository Python environment and extract this ZIP. The package pins the
Git archive and benchmark. Market Excel and Parquet files belong to the user.

Training replay:

    python -m experiments.benchmark_robustness.submission --config train --excel PATH --parquet PATH --sofr data/SOFR.csv

The Annex B allocation is 18+2 for the training case. The expected MSE is
443806178.1091356 USD² over 297 sessions and the reference tape is included for
day-by-day verification. Orders and funding are recomputed from raw inputs.

Reserved test, only when independent market files are supplied:

    python -m experiments.benchmark_robustness.submission --config test --excel PATH --parquet PATH --sofr PATH

The entry point has not consumed reserved observations. The underlying pinned
runner requires supported valuation data and cannot perform an option exercise
after a failed close on the expiry session. Such unsupported states need to be
reported, never scored using an invented settlement.
"""
pack=p/"PCHIP_Front_Zero_Submission.zip"
with zipfile.ZipFile(pack,"w",zipfile.ZIP_DEFLATED) as z:
    for name in code:
        z.write(repo/name,name)
    z.writestr("README.md",readme)
    with zipfile.ZipFile(archive) as source:
        if "requirements.txt" in source.namelist():
            z.writestr("requirements.txt",source.read("requirements.txt"))
    z.writestr("MANIFEST.json",json.dumps({n:hashlib.sha256((repo/n).read_bytes()).hexdigest() for n in code},indent=2))
with zipfile.ZipFile(pack) as z:
    assert z.testzip() is None
    local=Path(tempfile.mkdtemp(prefix="submission_smoke_",dir=temp))
    z.extractall(local)
dest=temp/f"PCHIP_Front_Zero_Submission_{hashlib.sha256(pack.read_bytes()).hexdigest()[:12]}.zip"
shutil.copy2(pack,dest)
(p/"submission_package.json").write_text(json.dumps({"zip":str(dest),"extract":str(local)},indent=2))
print(dest)


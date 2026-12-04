from tempfile import gettempdir
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import platform
import shutil
import subprocess

here=Path(__file__).resolve().parent
repo=here.parents[1]
target=Path(gettempdir()) / "hedging_audit"
target.mkdir(parents=True,exist_ok=True)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=repo)
def sha(path):
    with open(path,'rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()
tree=here/'working_tree_snapshot.zip'
files=git('ls-files','-z','--cached','--others','--exclude-standard').decode().split('\0')
with ZipFile(tree,'w',compression=ZIP_DEFLATED) as z:
    for f in sorted(set(files)-{''}):
        file=repo/f
        if file.is_file():
            z.write(file,f)
with ZipFile(tree) as z:
    assert z.testzip() is None
archived={q.stem:git('rev-parse',q.stem).decode().strip() for q in here.glob('???????.zip')}
items=['replay_git.py','paired.py','scenarios.py','missing_options.py','report_template.md','render_report.py','freeze.py',
       'metrics.json','paired_daily.csv','synthetic_scenarios.csv','synthetic_greeks.csv','Report_Robustezza_Hedging.md',
       'missing_option_quotes.json','missing_option_quotes_daily.csv']
paths={here/n:f'output/robustness_audit/{n}' for n in items}
paths.update({q:f'output/robustness_audit/{q.name}' for q in here.glob('second_moments_*.csv')})
paths.update({q:f'output/robustness_audit/{q.name}' for q in list(here.glob('???????.zip'))+[tree]})
for q in sorted(here.glob('*/replay.*')):
    if q.suffix in ('.csv','.json'):
        paths[q]=f'output/robustness_audit/{q.parent.name}/{q.name}'
for name in ['output/structural_audit_tmp/sticky_delta_overlay.csv','output/structural_audit_tmp/futures_ablation.csv',
             'output/structural_audit_tmp/audit.py','output/structural_audit_tmp/audit.json',
             'output/pnl_diagnostics/put_call/daily_backtest.csv','output/pnl_diagnostics/put_call/attribution_options.csv']:
    paths[repo/name]=name
readme=here/'REPRODUCIBILITY.md'
readme.write_text("""# Replication notes

The archived Git versions and working-tree snapshot record the source and verified training replays. The 10x version reported by the team was not present. The zero-front result here is an accounting counterfactual, with the original options and valuation path kept fixed.

1. Extract this bundle into the repository directory. Restore the source from working_tree_snapshot.zip in a separate clean checkout if needed. Keep the two original training market files directly above that directory. The roll calendar and initial strikes are recorded in the replay summaries.
2. Use the Python and dependency versions in MANIFEST.json. The two market data files are identified by their hashes and excluded from this bundle. The replay reads the COJ21 sheet only.
3. For each Git-native replica, extract the corresponding source ZIP to its named audit subdirectory. Run python output/robustness_audit/replay_git.py COMMIT from the repository root. Add aligned to the c23884c invocation for the 18+2 control. The threshold replicas use thresholds DAYS BAND as additional arguments.
4. The working-tree attributed tape and prior diagnostics are included. Run paired.py, scenarios.py, and missing_options.py from output/robustness_audit in that order. Run render_report.py to regenerate the report. The outputs already in this package identify the precise prior inputs used by the paired ledger.
5. The frozen archive hashes are SHA-256. MANIFEST.json records the HEAD, the available commits and the content digests. The daily replay timestamps are market sessions. Elapsed timings may vary.
""",encoding='utf-8')
paths[readme]='REPRODUCIBILITY.md'
for q in paths:
    assert q.is_file(),str(q)
inputs=[repo.parent/'COJ21_COZ22_historical_series.xlsx',repo.parent/'unpivoted_bid_offer_train_clean.parquet',repo/'data/SOFR.csv',repo.parent/'HedgingLab.pdf']
metadata=dict(head=git('rev-parse','HEAD').decode().strip(),
              origin_main=git('rev-parse','refs/remotes/origin/main').decode().strip(),
              archived_commits=archived,quote_set='TRAIN only, COJ21 and COK21, 2020-01-06 through 2021-02-26',
              python=platform.python_version(),
              packages={x:version(x) for x in ('numpy','pandas','scipy','pyarrow','openpyxl','matplotlib','pypdf')},
              input_sha256={q.name:sha(q) for q in inputs},sha256={name:sha(q) for q,name in paths.items()})
manifest=here/'MANIFEST.json'
manifest.write_text(json.dumps(metadata,indent=2),encoding='utf-8')
paths[manifest]='MANIFEST.json'
file=here/'Benchmark_Robustezza_Hedging.zip'
with ZipFile(file,'w',compression=ZIP_DEFLATED) as z:
    for q,name in paths.items():
        z.write(q,name)
with ZipFile(file) as z:
    assert z.testzip() is None
    for name,value in metadata['sha256'].items():
        assert hashlib.sha256(z.read(name)).hexdigest()==value,name
name='Benchmark_Robustezza_Hedging_'+sha(file)[:12]+'.zip'
shutil.copy2(file,target/name)
shutil.copy2(here/'Report_Robustezza_Hedging.md',target/'Report_Robustezza_Hedging.md')
print(target/name,sha(file))


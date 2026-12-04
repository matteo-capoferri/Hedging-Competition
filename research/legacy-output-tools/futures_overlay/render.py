from tempfile import gettempdir
from pathlib import Path
import hashlib, json, shutil
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

p=Path('output/futures_overlay')
a=Path('output/robustness_audit')
target=Path(gettempdir()) / "hedging_audit"
target.mkdir(parents=True,exist_ok=True)
j=json.loads((p/'summary.json').read_text())
bk=json.loads((p/'option_blackout.json').read_text())
sec=json.loads((p/'second_only_diagnostic.json').read_text())
metrics=j['metrics']
def fmt(x,n=2):
    return f'{x:,.{n}f}'.replace(',','@').replace('.',',').replace('@','.')
def pct(x):
    return fmt(x*100)+'%'
def m(x):
    return fmt(x/1e6)
def r(line):
    return '| '+' | '.join(str(v) for v in line)+' |'
def t(head, rows):
    return '\n'.join([r(head),r(['---']+['---:']*(len(head)-1)),*(r(row) for row in rows)])
def label(k):
    return k.replace('sticky_moneyness','SM').replace('sticky_strike','SS').replace('legacy','Legacy').replace('_',' ').replace('.00','')
diag=j['risk']
delta=t(['Convenzione','Delta front pre, bbl RMS','Delta secondo pre','Front post legacy','Secondo post legacy','Front post benchmark','Secondo post benchmark'],
        [(label(k),fmt(v['front']['pre_rms'],0),fmt(v['second']['pre_rms'],0),fmt(v['front']['post_legacy_rms'],0),
          fmt(v['second']['post_legacy_rms'],0),fmt(v['front']['post_baseline_rms'],0),fmt(v['second']['post_baseline_rms'],0))
        for k,v in diag.items()])
grid=t(['Convenzione α','MSE mln USD²','RMSE USD','Bias USD','Varianza mln USD²','Costi USD','Turnover front/secondo','Picco front/secondo','Delta front post RMS bbl','P&L cumulato USD'],
       [(label(k),m(v['mse']),fmt(v['rmse'],0),fmt(v['bias'],0),m(v['variance']),fmt(v['total_execution'],0),
         '/'.join(map(str,v['turnover'])),'/'.join(map(str,v['peak'])),fmt(v['delta_post_rms'][0],0),fmt(v['cumulative'],0))
        for k,v in metrics.items() if not k.endswith('0.00') or k=='sticky_moneyness_0.00'])
ks=['sticky_moneyness_0.25','sticky_strike_0.50','sticky_strike_1.00']
quarters=t(['Sottoperiodo','Benchmark MSE mln',*(label(k)+' risparmio' for k in ks)],
           [(q,m(v['mse_old']),*(pct(metrics[k]['quarter'][q]['fraction']) for k in ks))
             for q,v in metrics[ks[0]]['quarter'].items()])
walk=t(['Blocco dal','Benchmark MSE mln',*(label(k)+' risparmio' for k in ks)],
           [(q,m(v['mse_old']),*(pct(metrics[k]['walk_forward'][q]['fraction']) for k in ks))
             for q,v in metrics[ks[0]]['walk_forward'].items()])
pair=t(['Strategia','Vittorie paired su 297','IC 95% B=5','IC B=10','IC B=20'],
       [(label(k),v['paired']['wins'],*(' / '.join(m(x) for x in v['bootstrap'][str(b)]) for b in (5,10,20)))
         for k,v in metrics.items() if not k.endswith('0.00')])
pair+='\n\nGli intervalli sono espressi in milioni USD² di risparmio \(MSE_0-MSE_\alpha\).'
quotes=t(['Stress',*(label(k)+' risparmio' for k in ks)],
         [(l,*(pct(metrics[k]['execution_stress'][l]['paired']['fraction']) for k in ks))
           for l in metrics[ks[0]]['execution_stress']]+
         [('Blackout opzioni',*(pct(bk['strategies'][k]['fraction']) for k in ks))])
stress=pd.read_csv(p/'synthetic_stress.csv')
rows=[]
for scenario,g in stress.groupby('scenario'):
    values=[]
    for conv in ('sticky_moneyness','sticky_strike'):
        for alpha in (0.,.5,1.):
            x=g.loc[g.convention.eq(conv)&g.alpha.eq(alpha),'pnl']
            values.append(fmt(np.sqrt(np.mean(x*x)),0))
    rows.append([scenario,*values])
stable=t(['Scenario, RMS USD','SM 0','SM 0,50','SM 1','SS 0','SS 0,50','SS 1'],rows)
attr=j['attribution']['sticky_moneyness_0.00']
at=t(['Fattore','MSE isolato mln USD²','Contributo netto mln USD²'],
     [(k,m(attr['standalone'][k]),m(v)) for k,v in attr['net'].items()])
second=''
if 'sticky_moneyness_1.00' in sec:
    r2=pd.read_csv(p/'second_only_stress.csv')
    r2['relative']=(r2.benchmark*r2.benchmark-r2.second_only*r2.second_only)
    second='### Verifica separata del secondo future\n\n'
    second+='Il front resta zero. Sul secondo uso q = round((1−w) q_base − w D_coerente/1.000), con w=0,5 e 1, separatamente dalla griglia del front. La variante a metà usa meno lotti e riduce il turnover. Il P&L giornaliero e la matrice di attribuzione di questo candidato sono inclusi.\n\n'
    second+=t(['Convenzione e frazione','MSE mln USD²','Risparmio','IC 95% B=10 mln','Costi USD','Turnover','Picco lotti'],
        [(label(k),m(g['scores']['mse']),pct(g['paired']['fraction']),
          ' / '.join(m(x) for x in g['bootstrap']['10']),fmt(g['total_execution'],0),g['turnover'],g['peak']) for k,g in sec.items()])
    second+='\n\n'+t(['Sottoperiodo','SM pieno','SS pieno'],
        [(k,pct(v['fraction']),pct(sec['sticky_strike_1.00']['quarter'][k]['fraction']))
          for k,v in sec['sticky_moneyness_1.00']['quarter'].items()])
    second+='\n\n'+t(['Giorni residui','SM pieno','SS pieno'],
        [(k,pct(v['fraction']),pct(sec['sticky_strike_1.00']['maturity'][k]['fraction']))
          for k,v in sec['sticky_moneyness_1.00']['maturity'].items()])
    for k in ('sticky_moneyness_1.00','sticky_strike_1.00'):
        g=sec[k]
        gains=[(i,pct(x['paired']['fraction'])) for i,x in g['quote_stress'].items()]
        second+='\n\n'+label(k)+' sotto stress futures '+', '.join(i+' '+x for i,x in gains)+'.'
    if 'second_only' in bk:
        second+='\n\nSotto blackout delle opzioni, '+', '.join(label(k)+' '+pct(v['fraction'])
             for k,v in bk['second_only'].items())+'.'
    selected=r2.loc[r2.hedge.eq('sticky_moneyness') & r2.alpha.eq(.5)]
    second+='\n\n'+t(['Scenario','Convenzione pricing','RMS baseline USD','RMS secondo coerente, mezzo aggiustamento USD'],
        [(name,label(mark),fmt(np.sqrt(np.mean(g.benchmark**2)),0),fmt(np.sqrt(np.mean(g.second_only**2)),0))
        for (name,mark),g in selected.groupby(['scenario','valuation'])])
    second+='\n\nL’esperimento identifica il candidato più promettente per il rischio futures residuo. Mantengo l’allocazione benchmark come default. La correzione SM a metà è il candidato preferito perché il beneficio è distribuito su maturità e trimestri e permane nel blackout. Il test di allargamento del calendar spread e l’assenza di esperienza fuori campione con quella struttura impediscono di concludere che sia sempre preferibile.'
style=(p/'report_template.md').read_text(encoding='utf-8-sig')
for k,v in dict(DELTA=delta,GRID=grid,QUARTERS=quarters+'\n\n'+walk,PAIRS=pair,QUOTES=quotes,
                SECOND=second,STRESS=stable,ATTR=at).items():
    style=style.replace('@'+k+'@',v)
rep=p/'Report_Rischio_Futures.md'
rep.write_text(style,encoding='utf-8')

paths={q:str(q).replace('\\','/') for q in p.glob('*') if q.suffix in ('.csv','.json') and q.name!='manifest_futures.json'}
paths[rep]=rep.name
for base in ('experiments/futures_overlay','tests'):
    for q in Path(base).glob('*'):
        if (base.startswith('experiments') and q.suffix in ('.py','.md')) or q.name=='test_futures_overlay.py':
            paths[q]=str(q).replace('\\','/')
for q in (a/'c23884c.zip',a/'c23884c_18_2/replay.csv',a/'combined_front_ablation.json'):
    paths[q]=str(q).replace('\\','/')
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
pins=json.loads((a/'MANIFEST.json').read_text())['input_sha256']
assert sha(p/'benchmark_daily.csv')==j['benchmark_sha256']
assert sha(a/'c23884c_18_2/replay.csv')==j['option_book_sha256']
manifest=p/'manifest_futures.json'
keys={name:sha(q) for q,name in paths.items()}
manifest.write_text(json.dumps(dict(commit=j['source_commit'],calendar=j['roll'],put_strike=j['put_strike'],input_hashes=pins,files=keys),indent=2),encoding='utf-8')
paths[manifest]=str(manifest).replace('\\','/')
package=p/'Benchmark_Front_Zero.zip'
with ZipFile(package,'w',ZIP_DEFLATED) as z:
    for q,name in paths.items():
        z.write(q,name)
with ZipFile(package) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(name)).hexdigest()==digest for name,digest in keys.items())
dest=target/f'Benchmark_Front_Zero_{sha(package)[:12]}.zip'
shutil.copy2(package,dest)
shutil.copy2(rep,target/rep.name)
print(dest)


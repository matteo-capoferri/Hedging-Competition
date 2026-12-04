from tempfile import gettempdir
from pathlib import Path
import hashlib,json,shutil,sys
import zipfile

import numpy as np
import pandas as pd

p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("output/vega_overlay")
a=Path("output/robustness_audit")
j=json.loads((p/"summary.json").read_text())
d=pd.read_csv(p/"jacobians_daily.csv")
nodes=pd.read_csv(p/"effective_nodes.csv")
f=pd.read_csv(p/"observed_basis.csv")
strategies=j["strategies"]
names={"baseline":"Benchmark","bucket_zero":"Bucket, front zero","bucket_delta":"Bucket, delta coerente",
       "market_quote":"Market quote","level_skew":"Level + skew","market_quote_zero":"Market quote, front zero"}
def fmt(x,n=2):
    return f"{x:,.{n}f}".replace(",","@").replace(".",",").replace("@",".")
def m(x):
    return fmt(x/1e6)
def pct(x):
    return fmt(x*100)+"%" if x is not None else "—"
def row(items):
    return "| "+" | ".join(map(str,items))+" |"
def t(headers,items):
    return "\n".join([row(headers),row(["---"]+["---:"]*(len(headers)-1)),*(row(y) for y in items)])
def rms(x):
    return float(np.sqrt(np.nanmean(np.asarray(x)**2)))

nod=[]
for (c,key),g in nodes.groupby(["contract","leg"]):
    nod.append((c,key,g.date.nunique(),g.loc[g.extrapolated].date.nunique(),fmt(g.groupby("date").weight.size().median(),0),int((g.weight<0).sum())))
node=t(["Future","Gamba","Sedute","Sedute extrapolate","Nodi attivi mediani","Pesi negativi"],nod)
jac=(f"Su {int(d.parallel_error.notna().sum())} controlli completi, lo scarto massimo fra bucket e bump parallelo è {fmt(abs(d.parallel_error).max(),4)} USD/IV decimale. "
     f"Per lo skew è {fmt(abs(d.skew_error).max(),4)} USD per unità di pendenza. Ho verificato la Jacobiana prezzo con nuova inversione su {int(d.quote_error.notna().sum())} date. "
     f"Il 99° percentile dell'errore relativo è {fmt(100*d.quote_relative.quantile(.99),5)}%. "
     f"Il caso peggiore è {d.loc[d.quote_relative.idxmax(),'date']} ({pct(d.quote_relative.max())}). "
     "Sul suo nodo PCHIP il rapporto secante cambia con la scala del bump. A identico bump implicito di 10⁻⁶, la Jacobiana e la perturbazione della quotazione valgono circa 447.575 USD per USD/bbl. "
     "Riducendo a 10⁻⁷ il rapporto scende a circa 424.048. Il caso è segnalato come sensibilità numerica del limitatore, non come una legge di hedge.")
jac+="\n\n"+t(["Future","Delta a quote fisse RMS bbl","Delta formula chain RMS bbl","Scarto RMS bbl","Sedute FD valide"],
        [(leg,fmt(rms(d[f'delta_quote_{leg}']),0),fmt(rms(d.loc[d[f'delta_quote_{leg}'].notna(),f'quote_chain_{leg}']),0),
          fmt(rms(d[f'delta_quote_{leg}']-d[f'quote_chain_{leg}']),1),int(d[f'delta_quote_{leg}'].notna().sum()))
         for leg in ("front","second")])
basis=[]
for c,g in f.groupby("contract"):
    for period,u in [("intero",g),*(g.groupby(g.date.str[:4]))]:
        x,y=u.peer_change,u.own_change
        basis.append((c,period,len(u),fmt(rms(y)*100,3),fmt(rms(y-x)*100,3),fmt(x@y/(x@x),3),fmt(x.corr(y),3)))
bas=t(["Future","Periodo","Coppie","RMS propria, pp IV","RMS basis, pp IV","Beta diagnostico","Correlazione"],basis)
scr=t(["Strategia","MSE mln USD²","RMSE USD","Bias USD","Varianza mln USD²","P&L cumulato USD","Costi USD","Turnover opz.","Max lotti opz.","Picco future front/secondo"],
      [(names[k],m(v["mse"]),fmt(v["rmse"],0),fmt(v["bias"],0),m(v["variance"]),fmt(v["cumulative"],0),fmt(v["cost"],0),
        v["options_turnover"],v["peak_options"],"/".join(map(str,v["peak_futures"]))) for k,v in strategies.items()])
if j["failed"]:
    scr+="\n\n"+t(["Strategia senza score completo","Primo stato non supportato"],[(names[k],v) for k,v in j["failed"].items()])
scr+="\n\n"+t(["Strategia","Bucket RMS USD/pp","Level RMS USD/pp","Skew RMS USD/unità di pendenza","Delta front/secondo RMS bbl","Fallback","Bloccate"],
    [(names[k],fmt(v["bucket_rms_usd_per_point"],0),fmt(v["level_rms_usd_per_point"],0),fmt(v["skew_rms_usd_per_unit"],0),
      "/".join(fmt(s,0) if s is not None else "—" for s in v["post_delta_rms_bbl"]),v["fallback"],v["blocked"]) for k,v in strategies.items()])
temp=t(["Confronto con benchmark","Vittorie paired","IC 95% B=10 mln USD²","Risparmi trimestrali in ordine","Risparmi per blocco cronologico dopo 60 sedute"],
        [(names[k],v['paired']['wins']," / ".join(m(x) for x in v['bootstrap']['10']),
          " / ".join(pct(x['fraction']) for x in v['quarter'].values()),
          " / ".join(pct(x['fraction']) for x in v['walk_forward'].values()))
         for k,v in strategies.items() if k!="baseline"])
temp+="\n\nRisparmi calcolati come \(MSE_0-MSE\). 6.000 repliche per blocchi di 5, 10 e 20 sedute in summary.json. I parametri sono fissi e non vengono ricalibrati. La lettura walk-forward a blocchi consecutivi di 45 sedute misura la stabilità temporale interna di questa regola causale. Il beta delta dei proxy usa solo dati fino alla data di valutazione. Moneyness e scadenza dello strumento sono disponibili nella diagnostica dei nodi e nei book effettivi."
temp+="\n\n"+t(["Strategia","Quota della giornata peggiore","MSE benchmark senza union top 10","MSE strategia senza union top 10"],
        [(names[k],pct(max(v["largest_squared_days"].values())),m(v["exclude_worst"]["10"]["mse_old"]),
          m(v["exclude_worst"]["10"]["mse_new"])) for k,v in strategies.items()])
temp+="\n\n"+t(["Strategia","Giorni residui","Sedute","Variazione MSE"],[(names[k],label,g["n"],pct(-g["fraction"]))
    for k,v in strategies.items() if k!="baseline" for label,g in v["maturity"].items()])
marks=t(["Strategia","Gruppo comparabile","Sedute","MSE benchmark mln","MSE strategia mln","Variazione di MSE"],
    [(names[k],g,v["n"],m(v["mse_old"]),m(v["mse_new"]),pct(-v["fraction"]))
     for k,s in strategies.items() for g,v in s["common_mark_split"].items()])
marks+="\n\nIl sottoinsieme osservato richiede assenza di mark teorici nell'intero book di entrambe le versioni nella seduta. Gli altri casi possono contenere mark teorici e sono valutati a parte. La categorizzazione dipende anche dagli strumenti effettivamente negoziati. Lo score ufficiale usa l'intera serie."
st=pd.read_csv(p/"synthetic_stress.csv")
st=st.groupby(["scenario","mode"]).pnl.apply(rms).unstack()
stress=t(["Scenario RMS USD",*(names[k] for k in st.columns)],[(q,*[fmt(x,0) for x in v]) for q,v in st.iterrows()])
if j["execution_stresses"]:
    stress+="\n\n"+t(["Stress esecuzione","Strategia","MSE rif mln","MSE variante mln","Variazione","Bloccate"],
        [(s,names[k],m(p["mse_old"]),m(p["mse_new"]),pct(-p["fraction"]),z["blocked"][k])
         for s,z in j["execution_stresses"].items() for k,p in z["paired"].items()])
    for scenario,g in j["execution_stresses"].items():
        if g["failed"]:
            stress+="\n\n"+t(["Scenario","Replay interrotto","Motivo"],[(scenario,names[k],v) for k,v in g["failed"].items()])
decision=(p/"decision.md").read_text(encoding="utf-8-sig")
minmse=(p/"minmse.md").read_text(encoding="utf-8-sig")
report=(p/"report_template.md").read_text(encoding="utf-8-sig")
for key,value in dict(DECISION=decision,NODES=node,JAC=jac,BASIS=bas,SCORES=scr,TEMPORAL=temp,MARKS=marks,STRESS=stress,MINMSE=minmse).items():
    report=report.replace("@"+key+"@",value.rstrip())
assert not any(x.startswith("@") for x in report.splitlines())
rep=p/"Report_Vega_Hedging.md"
rep.write_text(report,encoding="utf-8")
files={q:str(q).replace("\\","/") for q in p.glob("*") if q.suffix in (".csv",".json") and q.name!="manifest_vega.json"}
files[rep]=rep.name
files[Path("output/vega_overlay/render.py")]="render_report.py"
for base in (Path("experiments/vega_overlay"),Path("experiments/futures_overlay")):
    files.update({q:str(q).replace("\\","/") for q in base.iterdir() if q.suffix in (".py",".md")})
for q in (a/"c23884c.zip",a/"c23884c_18_2"/"replay.csv",p.parent/"futures_overlay"/"benchmark_daily.csv",Path("tests/test_vega_overlay.py")):
    files[q]=str(q).replace("\\","/")
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
pins=json.loads((a/"MANIFEST.json").read_text())["input_sha256"]
keys={name:sha(q) for q,name in files.items()}
manifest=p/"manifest_vega.json"
manifest.write_text(json.dumps({"reference":"c23884c with Annex B 18+2","inputs":pins,"files":keys},indent=2))
files[manifest]=str(manifest).replace("\\","/")
package=p/"Vega_Hedging_Training.zip"
with zipfile.ZipFile(package,"w",zipfile.ZIP_DEFLATED) as z:
    for q,name in files.items():
        z.write(q,name)
with zipfile.ZipFile(package) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(name)).hexdigest()==digest for name,digest in keys.items())
target=Path(gettempdir()) / "hedging_audit"
target.mkdir(parents=True,exist_ok=True)
dest=target/f"Vega_Hedging_Training_{sha(package)[:12]}.zip"
shutil.copy2(package,dest)
shutil.copy2(rep,target/rep.name)
print(dest)


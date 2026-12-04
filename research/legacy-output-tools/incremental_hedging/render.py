from tempfile import gettempdir
from pathlib import Path
import hashlib,json,shutil
import zipfile

import numpy as np
import pandas as pd

p=Path("output/incremental_hedging")
a=Path("output/robustness_audit")
vega=Path("output/vega_overlay_executable")
fut=Path("output/futures_overlay")
j=json.loads((p/"incremental.json").read_text())
lin=json.loads((p/"interpolation.json").read_text())
greeks=json.loads((p/"greek_checks.json").read_text())
d=json.loads((p/"pnl_diagnostics.json").read_text())
names={"baseline":"Benchmark","delta_exact":"Delta esatto","delta_half_lot":"Delta entro mezzo lotto",
       "profile":"Replica delta-vega","joint":"Minimum-MSE congiunto","bucket_zero":"Bucket, front zero",
       "bucket_delta":"Bucket, delta coerente","market_quote":"Market quote","level_skew":"Level + skew"}


def fmt(x,n=2):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:,.{n}f}".replace(",","@").replace(".",",").replace("@",".")


def million(x):
    return fmt(x/1e6)


def pct(x):
    return fmt(x*100)+"%" if x is not None else "—"


def row(items):
    return "| "+" | ".join(map(str,items))+" |"


def table(headers,items):
    return "\n".join([row(headers),row(["---"]+["---:"]*(len(headers)-1)),*(row(y) for y in items)])


def rms(x):
    return float(np.sqrt(np.nanmean(np.asarray(x)**2)))


def spans(a):
    return " / ".join(million(x) for x in a)


def make_interp():
    result=table(["Convenzione hedge/mark collar","MSE mln USD²","RMSE USD","Bias USD","Varianza mln USD²","Costi USD","Turnover opz."],
       [(k.replace("_"," "),million(v["mse"]),fmt(v["rmse"],0),fmt(v["bias"],0),million(v["variance"]),fmt(v["costs"],0),
         v["options_turnover"]) for k,v in lin["variants"].items()])
    result+=("\n\nLa differenza dei mark lineare–PCHIP vale "+fmt(lin["mark_rms_usd"],0)+" USD RMS e "
             +fmt(lin["inception_linear_minus_pchip_usd"],0)+" USD all'emissione con strike congelati. I due confronti con mark PCHIP isolano le decisioni di hedge. "
             "La riga lineare su lineare è un controfattuale di pricing, con la stessa struttura ma un percorso di valore diverso. "
             "La differenza all'emissione non viene cancellata dallo scoring.")
    result+="\n\n"+table(["Interpolazione","Controlli","Errore max somma bucket","Errore max vega skew"],
                 [(k,len(v["checks"]),fmt(v["max_parallel_error"],6),fmt(v["max_skew_error"],6)) for k,v in greeks.items()])
    r=json.loads((p/"linear_risk_common_mark.json").read_text())
    result+=("\n\nIl libro selezionato con il lineare differisce in "+str(r["different_holding_days"])+" sedute. "
             "Valutato con la convenzione di rischio PCHIP comune, il delta residuo RMS è "+fmt(r["delta_front"],0)+"/"+fmt(r["delta_second"],0)
             +" bbl, il bucket vega RMS "+fmt(r["bucket_norm"],0)+" USD/pp e la gamma front RMS "+fmt(r["gamma_front"],0)
             +" USD/(USD/bbl)².")
    return result


def make_parity():
    h=pd.read_csv(p/"put_call_diagnostic.csv")
    old=json.loads((vega/"summary.json").read_text())["strategies"]
    result=table(["Strategia","Put netti medi","Call nette medie","Picco put/call lotti","Delta front naturale RMS bbl",
                  "Delta front post-hedge RMS bbl (convenzione replay)","Bucket vega RMS USD/pp",
                  "Gamma front/secondo/cross RMS","Costi opz. USD","Picco coppie sintetiche esatte"],
          [(names[k],fmt(g.net_put.mean(),1),fmt(g.net_call.mean(),1),f"{g.gross_put.max()}/{g.gross_call.max()}",
             fmt(rms(g.natural_delta_front),0),fmt(old[k]["post_delta_rms_bbl"][0],0),fmt(rms(g.bucket_norm),0),
             "/".join(fmt(rms(g[col]),0) for col in ("gamma_front","gamma_second","gamma_cross")),
             fmt(-g.option_execution.sum(),0),int(g.same_strike_synthetic_gross_lots.max())) for k,g in h.groupby("mode",sort=False)])
    q=d["raw_calibration_parity"]
    result+=("\n\nSulle "+str(q["pairs"])+" coppie di prezzi di calibrazione con stesso sottostante, strike e scadenza, "
            "lo scarto RMS osservato da C−P=F−K è "+fmt(q.get("rms_usd_per_bbl"),4)+" USD/bbl. Le gamma sono espresse "
            "in USD/(USD/bbl)², il delta naturale con sticky moneyness, il delta dopo hedge nella convenzione specifica del vecchio replay.")
    return result


def make_results():
    strategies=j["strategies"]
    result=table(["Strategia","MSE mln USD²","RMSE USD","Bias USD","Varianza mln USD²","Costi USD","Turnover opz.",
                  "Picco lotti opz. singolo/lordo","Delta front/secondo RMS bbl","Bucket vega RMS USD/pp","Variato in sedute"],
                 [(names[k],million(v["mse"]),fmt(v["rmse"],0),fmt(v["bias"],0),million(v["variance"]),fmt(v["costs"],0),
                   v["turnover_options"],str(v["peak_options"])+"/"+str(v["peak_options_gross"]),
                   "/".join(fmt(x,0) for x in v["delta_rms_bbl"]),fmt(v["vega_bucket_rms"],1),v["executed_days"])
                  for k,v in strategies.items()])
    result+="\n\n"+table(["Strategia","Fascia","Sedute","MSE rif mln","MSE variante mln","Risparmio"],
                   [(names[k],label,g["n"],million(g["mse_old"]),million(g["mse_new"]),pct(g["fraction"]))
                    for k,v in strategies.items() if k!="baseline" for label,g in {**v["by_maturity"],**v["by_mark"]}.items()])
    result+="\n\n"+table(["Strategia","Risparmio trimestri T1–T4 2020, T1 2021","Bootstrap B=10 mln USD²",
                           "MSE senza top 1 comune","MSE senza top 10 comune","Picco delta drift front/secondo"],
            [(names[k]," / ".join(pct(g["fraction"]) for g in v["by_quarter"].values()),
              spans(v["bootstrap"]["10"]),million(v["exclude_worst"]["1"]["mse_new"]),
              million(v["exclude_worst"]["10"]["mse_new"]),"/".join(fmt(u,0) for u in v["max_delta_drift_bbl"]))
             for k,v in strategies.items() if k!="baseline"])
    result+=("\n\nConfronti paired e bootstrap a blocchi di 5, 10 e 20 giorni in incremental.json. I parametri delle varianti non sono "
        "stimati dallo score. Le letture cronologiche di 45 sedute dopo le prime 60 usano la stessa regola causalmente, senza reset.")
    if j["execution_stresses"]:
        result+="\n\n"+table(["Stress esecuzione","Strategia","MSE benchmark mln","MSE variante mln","Risparmio","Sedute bloccate"],
                   [(label,names[k],million(v["mse_old"]),million(v["mse_new"]),pct(v["fraction"]),g["blocked"][k])
                    for label,g in j["execution_stresses"].items() for k,v in g["paired"].items()])
    return result


def make_comps():
    M=pd.read_csv(p/"pnl_second_moments_grouped.csv",index_col=0)
    pairs=[]
    for i,name in enumerate(M.index):
        for other in M.columns[i+1:]:
            pairs.append((name,other,2*M.at[name,other]))
    pairs.sort(key=lambda x:abs(x[2]),reverse=True)
    data=d["front_effect"]
    text=table(["Componente","MSE isolato mln USD²","Contributo netto mln USD²"],
     [(k,million(M.at[k,k]),million(v)) for k,v in d["contribution"].items()])
    text+="\n\n"+table(["Termine A","Termine B","2E[AB] mln USD²"],[(a,b,million(x)) for a,b,x in pairs[:10]])
    text+="\n\n"+table(["Effetto del vecchio front","Mln USD²"],[(k,million(v)) for k,v in data.items() if not k.endswith("rms")])
    text+="\n\n"+table(["Segmento","Gruppo","Sedute","Cross futures–IV mln USD²","Corr. futures–IV","MSE mln USD²"],
        [(k,g,v["n"],million(v["cross"]),fmt(v["unconditional_correlation"],3),million(v["total_mse"]))
         for k,gset in d["segments"].items() for g,v in gset.items()])
    return text


def make_projection():
    out=table(["Forza componente IV correlata","Corr. futures–IV","MSE mln USD²"],
        [(k,fmt(q["futures_iv_corr"],3),million(q["mse"])) for k,q in d["corr_stress"].items()])
    st=pd.read_csv(p/"synthetic_stress.csv").groupby(["scenario","mode"]).pnl.apply(rms).unstack()
    out+="\n\n"+table(["Scenario, RMS USD",*(names[k] for k in st.columns)],[(k,*[fmt(x,0) for x in v]) for k,v in st.iterrows()])
    pp=d["projection"]
    out+="\n\n"+table(["Proiezione ex post","MSE mln USD²","Risparmio teorico nel sottospazio"],
      [(label,million(pp[k]["mse"]),pct(pp[k]["relief"])) for k,label in (
        ("futures","Solo 2 futures"),("joint","Futures e vanilla disponibili"),
        ("mature_long","Congiunto oltre 270 giorni"),("exclude_worst_baseline_10","Congiunto senza top 10 baseline"))])
    out+="\n\n"+table(["Supporto","Cap teorico lotti per colonna","MSE mln USD²","Risparmio"],
       [(k.rsplit("_",1)[0],k.rsplit("_",1)[1],million(v["mse"]),pct(v["relief"])) for k,v in pp["bounded"].items()])
    out+=("\n\nPer futures uso \u0394F per lotto. Per ogni gamba vanilla uso il ticker benchmark detenuto al close precedente, "
          "condizionando alla doppia liquidità osservata e ai settlement reali su due sedute. Il profilo vale zero se non supportato. "
          "Supporti vanilla "+", ".join(f"{k} {v}" for k,v in pp["observed_support"].items())+
          " sedute. Le quantità stimate con tutti i dati e i cap sono continue, senza costi, e descrivono soltanto questo sottospazio. "
          "Il doppio requisito di liquidità è noto ex post. Non entra in una decisione di hedge.")
    out+="\n\n"+(p/"joint_decision.md").read_text(encoding="utf-8-sig").strip()
    return out


report=(p/"report_template.md").read_text(encoding="utf-8-sig")
decision=(p/"decision.md").read_text(encoding="utf-8-sig").strip()
for k,f in dict(DECISION=lambda:decision,INTERPOLATION=make_interp,PARITY=make_parity,
                 RESULTS=make_results,COMPENSATIONS=make_comps,PROJECTIONS=make_projection).items():
    report=report.replace("@"+k+"@",f())
assert not any(x.startswith("@") for x in report.splitlines())
rep=p/"Report_Hedging_Incrementale.md"
rep.write_text(report,encoding="utf-8")

files={q:str(q).replace("\\","/") for q in p.glob("*") if q.suffix in (".csv",".json") and q.name!="manifest_incremental.json"}
files[rep]=rep.name
files[p/"render.py"]="render_report.py"
for base in (Path("experiments/incremental_hedging"),Path("experiments/vega_overlay"),Path("experiments/futures_overlay")):
    files.update({q:str(q).replace("\\","/") for q in base.iterdir() if q.suffix in (".py",".md")})
for q in (a/"c23884c.zip",a/"c23884c_18_2"/"replay.csv",fut/"benchmark_daily.csv",fut/"manifest_futures.json",
          fut/"daily_delta.csv",fut/"attribution_sticky_moneyness_0.00.csv",Path("tests/test_incremental_hedging.py"),vega/"summary.json"):
    files[q]=str(q).replace("\\","/")
for q in vega.glob("held_*.csv"):
    files[q]=str(q).replace("\\","/")
for q in vega.glob("daily_*.csv"):
    files[q]=str(q).replace("\\","/")

def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()


keys={name:sha(q) for q,name in files.items()}
manifest=p/"manifest_incremental.json"
manifest.write_text(json.dumps({"reference":"c23884c with Annex B 18+2","inputs":json.loads((fut/"manifest_futures.json").read_text())["input_hashes"],
                                "files":keys},indent=2))
files[manifest]=str(manifest).replace("\\","/")
package=p/"Hedging_Incrementale_Training.zip"
with zipfile.ZipFile(package,"w",zipfile.ZIP_DEFLATED) as z:
    for q,name in files.items():
        z.write(q,name)
with zipfile.ZipFile(package) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(name)).hexdigest()==digest for name,digest in keys.items())
target=Path(gettempdir()) / "hedging_audit"
target.mkdir(parents=True,exist_ok=True)
dest=target/f"Hedging_Incrementale_Training_{sha(package)[:12]}.zip"
shutil.copy2(package,dest)
shutil.copy2(rep,target/rep.name)
print(dest)


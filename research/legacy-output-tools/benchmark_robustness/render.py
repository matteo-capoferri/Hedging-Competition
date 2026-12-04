from tempfile import gettempdir
from pathlib import Path
import hashlib,json,shutil,zipfile

import numpy as np
import pandas as pd

p=Path("output/benchmark_robustness")
fut=Path("output/futures_overlay")
a=Path("output/robustness_audit")

def read(name):
    return json.loads((p/name).read_text(encoding="utf-8-sig"))

c=read("coordinates.json")
d=read("contrast_summary.json")
re=read("protection.json")
sg=read("segments.json")
hx=read("front_hindsight.json")
sb=read("submission.json")
pkg=read("submission_package.json")


def fmt(x,n=2):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:,.{n}f}".replace(",","@").replace(".",",").replace("@",".")


def mm(x):
    return fmt(x/1e6)


def pct(x):
    return fmt(100*x)+"%" if x is not None else "—"


def md(items):
    return "| "+" | ".join(map(str,items))+" |"


def table(headers,items):
    return "\n".join([md(headers),md(["---"]+["---:"]*(len(headers)-1)),*(md(item) for item in items)])


def sub():
    return table(["Sedute","MSE mln USD²","RMSE USD","Costi USD","Errore riconciliazione USD","Scarto max da tape USD"],
        [(sb["n"],mm(sb["mse"]),fmt(sb["rmse"],0),fmt(sb["costs"],0),
          f'{sb["max_accounting_error"]:.2e}',f'{sb["frozen_max_daily_error"]:.2e}')])+(
        "\n\nHo estratto il pacchetto in una directory nuova e ho rieseguito il comando con i tre input esterni espliciti. "
        "Riproduce tutte le 297 righe di P&L senza usare il tape di verifica come input agli ordini.")


def fixedquote():
    x=d["fixed_quote_demo"]
    return (f"Esempio di controllo per una call con strike 50 e maturità 0,6 anni. Da F=50 a F=51 USD/bbl, "
            f"tenendo il premio a {fmt(x['mark'],4)}, l'IV scende dal 30% al {pct(x['iv1'])}. Il repricing in due passaggi "
            f"attribuisce +{fmt(x['reallocated_delta'],4)} USD/bbl al future e {fmt(x['reallocated_iv'],4)} all'IV. "
            "Il premio non si è mosso per costruzione e la somma è zero.")


def coords():
    labels={
      "cross_iv_futures":"Futures–IV, attribution originale",
      "cross_collarF_collarIV":"Futures collar × IV collar",
      "cross_optionF_optionIV":"Futures vanilla × IV vanilla",
      "cross_actualF_option_book":"Futures effettivamente detenuti × book vanilla",
      "cross_collar_option_book":"Valore collar × book vanilla intero",
      "cross_collar_observed_options":"Valore collar × vanilla con due settlement osservati",
      "cross_collar_modeled_options":"Valore collar × vanilla con un mark teorico almeno a un estremo",
      "cross_quote_F_and_observed_prices":"Delta collar a quote matched fisse più futures effettivi × prezzi opzione matched/osservati",
    }
    text=table(["Doppio contributo incrociato","Mln USD²"],
         [(label,mm(c["cross"][key])) for key,label in labels.items()])
    text+="\n\n"+table(["Cohort","Sedute","Futures × IV, mln","Futures detenuti × vanilla, mln",
                        "Collar × vanilla, mln","E[(collar+vanilla)²] mln","Copertura vega matched"],
         [(name,value["n"],mm(value["cross_iv_futures"]),mm(value["cross_actualF_option_book"]),
           mm(value["cross_collar_option_book"]),mm(d[label]["collar_plus_options_second"]),pct(value["observed_quote_coverage"]))
          for (name,value),label in zip(c["split"].items(),("all","fully_observed","model_present"))])
    es=c["reconciliation"]
    gg=c["cross"]["mixed_coordinate_terms"]
    text+=(f"\n\nLo scarto di riconciliazione è {es['instrument_space']:.2e} USD in coordinate strumenti e "
           f"{es['quote_coordinate_space']:.2e} USD in coordinate quote. La copertura matched media è {pct(c['average_matched_vega'])} "
           f"del vega assoluto delle righe di calibrazione. Questo denominatore non è la liquidità delle opzioni già detenute. "
           f"Il residuo quote del collar conserva un secondo momento di {mm(d['all']['quote_residual_second'])} milioni USD², "
           "inclusi effetto dei restanti nodi, trasporto dello smile, theta implicito e non linearità. "
           f"I prodotti collar futures × IV vanilla e vanilla futures × IV collar sono {mm(gg['collarF_optionIV'])} "
           f"e {mm(gg['optionF_collarIV'])} milioni USD². ")
    return text


def correlations():
    quarters=["2020Q1","2020Q2","2020Q3","2020Q4","2021Q1"]
    return table(["Fattore","Sedute","Corr. complessiva",*quarters],
       [(k,v["n"],fmt(v["corr"],3),*(fmt(v["quarters"].get(q,{}).get("corr"),3) for q in quarters))
        for k,v in c["empirical_surface_correlation"].items()])


def accounting():
    return table(["Componente IV correlata mantenuta","Correlazione dei P&L contabilizzati","MSE mln USD²"],
                 [(k,fmt(v["futures_iv_corr"],3),mm(v["mse"])) for k,v in d["statistical_attribution_stress"].items()])


def economic():
    x=pd.DataFrame(re["synthetic"])
    y=x.loc[x.cap.eq(0),["state","correlation","mse"]].set_index(["state","correlation"])
    u=x.loc[x.cap.eq(2)&x.multiple.eq(2.)].set_index(["state","correlation"])
    text=table(["Stato sintetico","Parametro relazionale","MSE benchmark mln","MSE cap 2 mln","Risparmio"],
          [(key[0],fmt(key[1],1),mm(y.loc[key,"mse"]),mm(v.mse),pct(1-v.mse/y.loc[key,"mse"]))
           for key,v in u.iterrows()])
    scales=pd.read_csv(p/"synthetic_shock_scale.csv")
    agg=scales.groupby(["extension","shock","correlation"])[["baseline_mse","policy_mse"]].mean()
    text+="\n\n"+table(["Giorni aggiunti","Scala shock","Parametro relazionale","MSE benchmark mln","MSE cap 2 mln","Risparmio"],
          [(key[0],key[1],fmt(key[2],1),mm(v.baseline_mse),mm(v.policy_mse),pct(1-v.policy_mse/v.baseline_mse))
           for key,v in agg.iterrows() if key[1]!="normal"])
    text+=("\n\nLa decisione è calcolata dalla griglia originale anche nei test di shock di ampiezza diversa. "
       "Il parametro relazionale è la correlazione della parte di scenari che associa il segno del prezzo a quello dell'IV, "
       "prima di includere i twist di spread. Non è un coefficiente empirico.")
    return text


def protection():
    y=re["execution"]
    base=y["ordinary"]["baseline"]
    maps=y["ordinary"]["strategies"]
    synth=pd.DataFrame(re["synthetic"])
    z=synth.loc[synth.cap.eq(0)].set_index(["state","correlation"]).mse
    worst={}
    for k,v in maps.items():
        cap=int(k[3])
        mult=float(k.split("cost")[1])
        a=synth.loc[synth.cap.eq(cap)&synth.multiple.eq(mult)].set_index(["state","correlation"])
        samples={f"stress {g}":-x["strategies"][k]["paired"]["fraction"] for g,x in y.items()}
        for name,f in (("quarter",v["quarters"]),("maturity",v["maturities"]),("stale",v["stale"]),
                       ("moneyness",v["moneyness"]),("execution_status",v["blocked"])):
            samples.update({f"{name} {g}":-x["fraction"] for g,x in f.items() if x["n"]>=20})
        samples.update({f"synthetic {g}":value for g,value in (a.mse/z-1).items()})
        worst[k]=max(samples.items(),key=lambda z:z[1])
    text=table(["Modalità","MSE mln USD²","RMSE USD","Risparmio","Costi USD","Turnover front/secondo","Picco front/secondo","Sedute front attivo"],
         [("Benchmark",mm(base["mse"]),fmt(base["rmse"],0),"—",fmt(base["costs"],0),"0 / 212","0 / 9",0)]
         +[(k,mm(v["mse"]),fmt(v["rmse"],0),pct(v["paired"]["fraction"]),fmt(v["costs"],0),
           f'{v["front_gross_turnover"]} / {v["second_gross_turnover"]}',f'{v["peak_front"]} / {v["peak_second"]}',v["front_days"])
            for k,v in maps.items()])
    text+="\n\n"+table(["Esecuzione","Politica","MSE benchmark mln","MSE policy mln","Risparmio","Sedute front bloccato con posizione"],
       [(g,k,mm(x["baseline"]["mse"]),mm(v["mse"]),pct(v["paired"]["fraction"]),v["stuck_days"])
        for g,x in y.items() if g!="ordinary" for k,v in x["strategies"].items()])
    text+="\n\n"+table(["Modalità","Risparmio T1–T4 2020, T1 2021","Risparmio >270","IC95% >270 B=10 mln","Max peggioramento","Dove"],
       [(k," / ".join(pct(g["fraction"]) for g in v["quarters"].values()),pct(v["maturities"]["over_270"]["fraction"]),
          " / ".join(mm(x) for x in sg[k]["over_270"]["bootstrap"]["10"]),pct(worst[k][1]),worst[k][0])
        for k,v in maps.items()])
    text+="\n\n"+table(["Cap 2, costo ×2","Sedute","Quota attiva","Risparmio MSE","Bootstrap B=10 mln"],
      [(k,v["paired"]["n"],pct(v["active_fraction"]),pct(v["paired"]["fraction"]),
        " / ".join(mm(x) for x in v["bootstrap"]["10"])) for k,v in sg["cap2_cost2"].items() if "active_fraction" in v])
    text+=("\n\nIl peggioramento massimo usa i confronti aggregati su esecuzione e simulazioni, e gruppi training con almeno 20 sedute. "
        "Gli stress di scala aggiuntivi sono nella tabella economica. I bootstrap ricampionano differenze paired, con 6.000 repliche e blocchi di 5, 10 e 20 giorni. "
        "Il cap 2, costo ×2 ha 228 sedute con front long e 22 con front short, quindi opera soprattutto come piccolo aggiustamento direzionale persistente.")
    return text


def hindsight():
    text=table(["Regime","Cap lotti","Risparmio ex post costante","Risparmio ex post giornaliero (oracolo)"],
            [(k,cap,pct(y["constant_relief"]),pct(y["clairvoyant_daily_relief"]))
             for k,z in hx.items() for cap,y in z["bounds"].items()])
    text+=("\n\nLimiti nel sottospazio del solo front. Entrambi usano i ritorni del training, quotazioni disponibili al close precedente e nessuna commissione. "
           "L'oracolo sceglie dopo avere osservato ciascun errore. Il limite costante fissa la quantità a posteriori per l'intero segmento. "
           "Il precedente fit con opzioni più futures, due lotti continui e coefficienti hindsight, spiega il 7,10% complessivo e lo 0,88% sopra 270 giorni. "
           "I tre margini rispondono a vincoli diversi e non costituiscono uno score operativo.")
    return text


decision="""**Conservo PCHIP con front zero per il test.** La protezione a due lotti migliora il training da 443,806 a 427,756 milioni USD² (−3,62%) e regge agli stress di spread e quote mancanti. Sopra 270 giorni il vantaggio è appena dello 0,13%, con intervallo paired comprendente zero. A quattro lotti quel segmento peggiora dello 0,63%. I due lotti sono attivi in 250 sedute su 297 e perciò descrivono un aggiustamento direzionale quasi permanente. La versione più stretta resta sperimentale.

La compensazione rappresenta soprattutto la replica economica del collar attraverso il book in opzioni, misurata nella configurazione di mercato osservata. Una parte del grande cross fra futures e IV dipende dalle coordinate di mark e dall'ordine di rivalutazione. Lo stress in USD che dimezza il cross non dimostra lo stesso danno in uno scenario coerente dei sottostanti e delle volatilità."""
gate="""**Mantengo la copertura congiunta minimum-MSE allo stadio diagnostico.** C'è dipendenza statistica prezzo–IV nelle zone centrali, con cambi significativi tra trimestri. Non emerge una prova che la quasi-cancellazione originale sia un premio stabile offerto dalla correlazione delle variabili primitive. Nelle quotazioni effettive il collar e le opzioni continuano a compensarsi fortemente. Cambiare la dipendenza in full repricing non riproduce il salto dello stress contabile, e i limiti robusti per ali call e lunga maturità restano stretti. I dati sostengono monitoraggio di moneyness, disponibilità e composizione del book, non una nuova stima di covarianza per negoziare più strumenti.

Sono dimostrati la riproduzione, la riconciliazione, l'identità di inversione e i confronti sul training. Rimangono ipotesi la stabilità del book futuro e la forma della relazione prezzo–IV in una struttura più lunga. Profondità e nuove scadenze non sono verificabili con il training. Se il tape riservato contiene un'opzione detenuta a scadenza con chiusura impossibile, il runner archivato richiede un trattamento esplicito di esercizio e consegna prima di poter attribuire uno score a quella seduta."""
report=(p/"report_template.md").read_text(encoding="utf-8-sig")
for key,value in dict(DECISION=decision,SUBMISSION=sub(),FIXEDQUOTE=fixedquote(),COORDINATES=coords(),CORRELATIONS=correlations(),
     ACCOUNTINGSTRESS=accounting(),ECONOMICSTRESS=economic(),PROTECTION=protection(),HINDSIGHT=hindsight(),GATE=gate).items():
    report=report.replace("@"+key+"@",value)
assert not any(x.startswith("@") for x in report.splitlines())
out=p/"Report_Robustezza_PCHIP.md"
out.write_text(report,encoding="utf-8")
files={q:str(q).replace("\\","/") for q in p.glob("*") if q.suffix in (".csv",".json",".py") 
       and q.name not in ("audit_manifest.json","submission_package.json")}
files[out]=out.name
for base in map(Path,("experiments/benchmark_robustness","experiments/futures_overlay","experiments/incremental_hedging","experiments/vega_overlay")):
    files.update({q:str(q).replace("\\","/") for q in base.iterdir() if q.suffix in (".py",".md")})
for q in (a/"c23884c.zip",a/"c23884c_18_2"/"replay.csv",fut/"benchmark_daily.csv",fut/"manifest_futures.json",
          fut/"attribution_sticky_moneyness_0.00.csv",Path("tests/test_front_protection.py"),
          Path("output/incremental_hedging/pnl_diagnostics.json")):
    files[q]=str(q).replace("\\","/")
def sha(q):
    return hashlib.sha256(q.read_bytes()).hexdigest()
keys={name:sha(q) for q,name in files.items()}
manifest=p/"audit_manifest.json"
manifest.write_text(json.dumps({"reference":sb["commit"],"inputs":json.loads((fut/"manifest_futures.json").read_text())["input_hashes"],
                                "files":keys},indent=2))
files[manifest]=str(manifest).replace("\\","/")
binary=p/"Robustezza_PCHIP_Training.zip"
with zipfile.ZipFile(binary,"w",zipfile.ZIP_DEFLATED) as z:
    for q,name in files.items():
        z.write(q,name)
with zipfile.ZipFile(binary) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(name)).hexdigest()==v for name,v in keys.items())
target=Path(gettempdir()) / "hedging_audit"
target.mkdir(parents=True,exist_ok=True)
dest=target/f"Robustezza_PCHIP_Training_{sha(binary)[:12]}.zip"
shutil.copy2(binary,dest)
shutil.copy2(out,target/out.name)
print(dest)


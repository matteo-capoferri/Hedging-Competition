"""Render the operational audit and archive its checked evidence."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .operational_stress import SCENARIOS, scenario_metrics


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def num(x, n=2):
    if not np.isfinite(x):
        return "n.d."
    return f"{x:,.{n}f}".translate(str.maketrans(",.", ".,"))


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"]*len(headers)) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    output = Path("output/operational")
    validation = Path((output/"verify_path.txt").read_text(encoding="utf-8-sig").strip())
    verified = read(validation/"verification/submission.json")
    normal, emergency = (pd.read_csv(output/d/"submission_daily.csv") for d in ("normal", "emergency"))
    keys = [k for k in normal if k.startswith("held_") and k.endswith(("_quantity", "_ticker"))]
    np.testing.assert_array_equal(normal[keys].fillna(""), emergency[keys].fillna(""))
    np.testing.assert_array_equal(normal.hedged_pnl, emergency.hedged_pnl)
    modes = ("normal", "cap2", "emergency")
    scores, operational, notes, restoration, ex_issue = [], [], [], [], []
    results = {}
    for case in SCENARIOS:
        name = case.name
        roll = int(case.sessions * .65)
        start = roll-24 if case.early else int(case.sessions*.40)
        results[name] = {}
        for seed in ("73", "147"):
            group = results[name][seed] = {}
            daily = {}
            for mode in modes:
                root = output / {"cap2": "cap2_exact", "normal": "dynamic",
                                 "emergency": "emergency_gated"}[mode]
                path = root / f"{name}_{seed}_{mode}.csv"
                daily[mode] = pd.read_csv(path)
                group[mode] = scenario_metrics(daily[mode], case, start, roll)
                group[mode]["mse_after_issue"] = float(np.mean(daily[mode].hedged_pnl.iloc[1:]**2))
            if case.early or case.lost:
                compares = ["front", "second", *(key for key in daily["normal"] if key.startswith("held_")
                                                 and key.endswith(("_ticker", "_quantity")))]
                restored = np.all(daily["normal"][compares].fillna("").to_numpy()
                                  == daily["emergency"][compares].fillna("").to_numpy(), axis=1)
                if case.early:
                    reopened = roll+5
                else:
                    reopened = 9
                indices = np.flatnonzero(restored[reopened:])
                restoration.append((name, seed, str(int(indices[0])) if len(indices) else "oltre il cutoff",
                                    str(group["emergency"]["terminal_options"]),
                                    group["emergency"]["terminal_positions"]))
        s = results[name]
        sets = {mode: [item[mode] for item in s.values()] for mode in modes}
        mean = lambda mode, key: np.mean([x[key] for x in sets[mode]])
        mse = [mean(m, "mse") for m in modes]
        gain = 100*(1 - mse[2]/mse[0]) if mse[0] else 0
        scores.append((name, case.sessions, *(num(m/1e6) for m in mse),
                       num(np.sqrt(mse[2]), 0), num(gain)+"%"))
        ex_issue.append((name, *(num(mean(m, "mse_after_issue")/1e6) for m in modes)))
        ratios = [100*(r["emergency"]["mse"]/r["normal"]["mse"]-1) for r in s.values()]
        notes.append((name, num(mean("normal", "mse_window")/1e6),
                      num(mean("emergency", "mse_window")/1e6), num(max(ratios))+"%",
                      str(sum(x["nonempty_clearing_days"] for x in sets["normal"])),
                      str(sum(x["recovery_fills"] for x in sets["emergency"])),
                      str(sum(x["pre_roll_available"] for x in sets["normal"])),
                      num(sum(x["pre_roll_cost"] for x in sets["normal"]), 0)))
        for m in modes:
            x = sets[m]
            operational.append((
                name, m, num(mean(m, "cost"), 0), str(sum(r["future_turnover"] for r in x)),
                str(sum(r["option_turnover"] for r in x)), str(max(r["max_front"] for r in x)),
                str(max(r["max_second"] for r in x)), str(sum(r["accepted"] for r in x)),
                str(max(r["longest_emergency"] for r in x)), str(sum(r["blocked"] for r in x)),
                f"{max(r['accounting'] for r in x):.2e}",
            ))
    (output/"operational_stress_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    sha = sha256((args.destination / "HedgingLab_PCHIP_Operativo.zip").read_bytes()).hexdigest()
    roll_data = read(output/"roll_training.json")
    roll_rows = [
        (key.removesuffix("_preventive_roll"), counts.get("available", 0), counts.get("blocked", 0),
         num(roll_data["costs"].get(key.replace("_roll", "_cost"), {}).get("median", np.nan), 0))
        for key, counts in sorted(roll_data["counts"].items())
    ]
    report = f"""# HedgingLab | Robustezza operativa del benchmark PCHIP

## Configurazione di consegna

Raccomando la modalità **normal** come impostazione predefinita. Il runner include il ciclo di vita ICE e conserva il front volontario a zero. La modalità **emergency** è disattivata per default ed è selezionabile per un confronto riproducibile. La protezione sistematica a due lotti resta un termine di paragone.

Il replay isolato con il pacchetto estratto ha riprodotto **{num(verified['mse']/1e6,3)} milioni USD²** di MSE, RMSE **{num(verified['rmse'],0)} USD** e costi **{num(verified['costs'],0)} USD**. Il test confronta le posizioni sui due futures seduta per seduta e i 297 P&L con il tape congelato. L'errore giornaliero massimo è {verified['frozen_max_daily_error']:.3g} USD. Il front volontario è rimasto a zero e il book termina senza posizioni aperte. La modalità emergency ha prodotto esattamente lo stesso book di opzioni e lo stesso P&L su tutte le 297 sedute. Zero attivazioni causate da selezioni stale ordinarie. Nessun input del periodo riservato è stato caricato.

Per replicare il benchmark si esegue il modulo experiments.benchmark_robustness.submission con --config train --mode normal --verify-benchmark e i tre percorsi dei dati di training. Per il periodo riservato usare --config test --mode normal con i percorsi separati. Le date del tape riservato terminano a dicembre, ma il punteggio si ferma all'ultimo fixing di ottobre come da Section 2. Il benchmark mantiene Kcall 78, solve zero-cost Kput, 1.000.000 bbl, moltiplicatore 1.000 bbl, calendario Annex B, PCHIP c23884c, P&L futures-style e SOFR. Sul training Kput è {verified['Kp']:.9f} e i fixing sono 18 Apr21 + 2 May21.

SHA-256 del pacchetto {sha}.

## Regolamento

HedgingLab, sezioni 1 e 2 e Annex B, stabilisce futures-style, SOFR, fixing e finestra dello score. ICE Brent American-style Options (B) prevede l'esercizio nel future sottostante e l'auto-esercizio delle opzioni ITM alla scadenza, salvo istruzioni contrarie. La procedura usa il centesimo come tick secondo le specifiche. Il replay assume assenza di istruzioni discrezionali o assegnazioni anticipate, che non sono presenti nel flusso di mercato. Le quote EOD precedono la decisione di clearing. Un esercizio generato a fine seduta resta quindi in portafoglio almeno fino alla prossima quotazione eseguibile.

Per un'opzione detenuta con q lotti, il cash flow finale è q × 1.000 × (intrinseco − mark precedente). Il future nasce con segno q per una call e −q per una put, con base contabile al settlement di esercizio. Il trasferimento strike-settlement è già compreso nell'intrinseco. Il successivo variation margin è misurato da quella base. La logica vale anche per le assegnazioni short, ATM/OTM, eventuale tick minimo su opzione senza valore e scadenza fra due date del replay. La serie SOFR interpola l'indice della cassa per l'interesse del cash flow di scadenza quando cade fra due sedute di valutazione.

Se non c'è una controparte quotata, il future resta in inventario. Alla scadenza del future il runner può contabilizzare l'ICE Brent Index dalla tabella ufficiale fornita con --final-future-settlements, alla data di pubblicazione. EFP e clearing discrezionale sono fuori dal modello di replay. Posizioni ancora aperte al cutoff sono marcate e dichiarate in submission.json. Se manca un settlement necessario, il runner segnala che il valore non è supportato dai dati. Quotazioni ambigue sui lati bloccano l'ordine interessato.

- Specifiche ICE Brent American-style Options (B). [ICE, prodotto 218](https://www.ice.com/products/218/Brent-Crude-American-style-Options)
- Specifiche ICE Brent Futures, EFP e cash index ufficiale. [ICE, prodotto 219](https://www.ice.com/products/219/Brent-Crude-FuturesProduct)

## Diagnosi della posizione e modalità di emergenza

Il tape separa ticker e quantità teorici, inventario effettivo, lotti non eseguiti, motivi di rifiuto, mark e trasferimenti di clearing. Un'IV stale può ancora misurare rischio e una posizione stale può mantenere l'esposizione. L'innesco richiede evidenza di un ordine pertinente bloccato o di una scadenza senza sostituzione. Sugli altri slot il portafoglio controfattuale replica l'inventario osservato. Un deficit ricostruibile deve superare la granularità economica di mezzo lotto delta o un tick per lotto sotto lo shock di un punto IV.

Con target stimabile su dati correnti si prova prima una vanilla negoziabile dello stesso tipo e dello stesso future effettivo. Il ranking usa la distanza delta-vega in USD sotto shock di riferimento, il costo eseguibile e il costo stimato di uscita. Quantità intere e cap del nozionale limitano il rischio di sostituzione. Un roll con chiusura bloccata conserva la posizione. Se manca un riferimento attendibile per il profilo della vanilla, il confronto di greche target viene dichiarato indisponibile.

Se il deficit persiste, si calcola Delta_missing = Delta_actual − Delta_benchmark con bump centrati e IV sticky strike. Le correzioni sui due futures sono incrementi rispetto al benchmark, tenuto conto del clearing già avvenuto o programmato al close. Per i proxy si usano pesi delta stimati causalmente. Il mapping vega diagnostico per un proxy usa l'inverso del beta con cui il benchmark regredisce l'IV del target su quella del proxy, quando il beta è utilizzabile. Gli stress price-IV prevedono un fattore comune di livello per ogni vanilla, senza imporre che le ali si muovano secondo tale beta.

Il candidato delta viene arrotondato in lotti e provato per intero e in frazioni predefinite, separatamente e congiuntamente. La variazione volontaria è al massimo il nozionale in barili diviso il moltiplicatore, vincolata ulteriormente dal deficit calcolato e dal gate. Nei casi degradati si riprezza l'inventario supportato, si usa al massimo metà del delta residuo e si mantengono gli stessi controlli. Se il portafoglio effettivo non è riprezzabile, non si aprono nuove correzioni. Si usa il massimo RMS su tre dipendenze prezzo–IV con le stesse marginali e shock di calendar spread. Ogni matrice deriva da pesi non negativi e il candidato deve ridurre il rischio, preservare ciascun regime e giustificare il costo di entrata e uscita. L'accounting usa il bid o ask effettivo contro il settlement. Con sostituzione riuscita la correzione torna al livello benchmark appena l'ordine opposto è eseguibile.

Il cap di nozionale riguarda l'overlay deliberato. In un caso di stress il front risultante dall'esercizio supera 1.000 lotti perché lo stock di opzioni originario ha più di 1.000 lotti assegnabili. Il limite operativo non modifica un saldo imposto dalla clearing house.

## Stress sequenziale

Due percorsi indipendenti per scenario, seed 73 e 147, senza dati o eventi del test. I percorsi lunghi partono a oltre 270 giorni di calendario. Volatilità, livelli, basis, fixing, ordini, posizioni, SOFR e cassa avanzano nel tempo. I blackout mantengono il settlement quando disponibile e rimuovono i lati eseguibili. Nei casi 25%, 50% e 100% le quote conservano il mark e il limite di riempimento viene imposto rispetto all'ordine di riferimento contestuale per le prime nove sedute. Le percentuali sono quelle della capacità sottratta, mentre il rischio perso dipende dal book. Lo stress si svolge sullo stesso percorso di valore di riferimento in tutte le modalità. Nei percorsi sintetici, le vanillas sono del future diretto. Il proxy assegnato è verificato a parte in un test contabile.

I numeri sono le medie dei MSE dei due percorsi. RMSE è la radice della media. La colonna del vantaggio positivo indica una riduzione del MSE rispetto a normal.

{table(["Scenario", "Sedute per percorso", "Normal MSE mln", "Cap 2 MSE mln", "Emergency MSE mln", "Emergency RMSE USD", "Vantaggio"], scores)}

Le strutture sintetiche usano strike fissi comuni a ogni confronto, Kput 64 e Kcall 73, e possono avere valore iniziale diverso da zero. La tabella diagnostica che segue esclude la prima seduta per isolare il P&L successivo. Lo score ufficiale del training conserva tutte le sedute e il suo strike zero-cost.

{table(["Scenario", "Normal ex prima seduta mln", "Cap 2 ex prima seduta mln", "Emergency ex prima seduta mln"], ex_issue)}

La finestra riflette l'avvio e il ripristino sullo stress di capacità, oppure il blackout/roll e le prime sedute successive. Il peggioramento massimo è il valore peggiore sui due percorsi. Le verifiche preventive contano opportunità per singolo slot e data nei cinque giorni lavorativi prima della scadenza. I costi preventivi aggregano stime puntuali di chiusura e apertura. Le ripetizioni sullo stesso slot non rappresentano ordini effettivi.

{table(["Scenario", "Normal finestra mln", "Emergency finestra mln", "Peggior caso relativo", "Date clearing normal", "Sostituzioni emergency", "Opportunità preventive", "Costo quote USD"], notes)}

I costi sono medi per percorso, turnover e interventi sono somme sui due percorsi, le quantità di picco sono stock effettivi inclusi esercizi o assegnazioni, e la durata indica la massima sequenza di sedute con deficit materiale segnalato. Il conteggio degli ordini futures bloccati include ordini anche di chiusura.

{table(["Scenario", "Modo", "Costo USD", "Turnover fut", "Turnover opt", "Picco front", "Picco secondo", "Interventi", "Durata", "Ordini fut bloccati", "Err. acc. USD"], operational)}

Il rientro è il primo close, a partire dalla riapertura delle quote, con lo stesso inventario di opzioni e futures del replay normal. Zero indica rientro al primo close eseguibile. Il confronto d'inventario non implica che la cassa precedente ritorni uguale.

{table(["Scenario", "Seed", "Sedute al rientro", "Opzioni al cutoff", "Futures al cutoff"], restoration)}

### Opportunità di roll preventivo nel training

Sono conteggi per slot-seduta. La compatibilità richiede stesso tipo e sottostante e un miglioramento del profilo delta-vega al netto del costo previsto di ingresso e uscita. Il costo osservato è stimato usando i lati di chiusura e apertura rispetto ai settlement correnti. Il runner non esegue questi ordini.

{table(["Slot", "Disponibile", "Bloccato o assente", "Costo mediano USD"], roll_rows or [("Tutti", 0, 0, "n.d.")])}

## Interpretazione

È dimostrato che la parte obbligatoria di clearing opera senza spostare il benchmark di training e che la copertura di emergenza può recuperare gran parte di un deficit realmente eseguibile negli scenari costruiti. Il beneficio di un sostituto della stessa famiglia è diretto, preserva più vega e può evitare interventi futures. Restano strutturalmente non coperti il vega perso in assenza di vanillas, i gap non negoziabili, l'assegnazione dopo il cutoff e i rischi di prezzo/IV al di fuori della griglia. Il modello non misura la profondità di mercato e un book di centinaia di lotti può richiedere riempimenti parziali. La configurazione consigliata evita di trattare quei riempimenti come garantiti. Il roll preventivo è solo diagnostico perché gli scenari non identificano un vantaggio netto stabile a fronte di disponibilità e costi del sostituto.

Il risultato empirico dei due lotti della precedente analisi è 427,756 milioni USD² sul training e 0,13% di beneficio sopra 270 giorni con intervallo bootstrap che include zero. Negli stress sequenziali il cap usa la stessa griglia sticky moneyness, la regola di entrata a due mezzi spread round trip e la contabilità del nuovo runner. Il cap non si applica ai futures creati dall'esercizio. Gli output consentono di esaminare costi, durata e code separatamente, senza promuovere un overlay in base al solo MSE.

## File e test

- experiments/benchmark_robustness/submission.py seleziona il calendario Annex B, la configurazione, il runner e la verifica del benchmark.
- experiments/benchmark_robustness/operational.py integra selezione PCHIP, clearing, esecuzione e stato giornaliero.
- experiments/benchmark_robustness/lifecycle.py verifica regolamento finale ed esposizioni consegnate; emergency.py calcola rischio, sostituzioni e posizioni incrementali.
- experiments/benchmark_robustness/operational_stress.py rigenera scenari e tabelle grezze. La matrice dei percorsi contiene gli output giornalieri e il riepilogo JSON.
- Suite del workspace: 116 test scoperti. Nel pacchetto estratto sono passati 65 test del codice archiviato, più un harness che esegue sette test operativi isolati. L'harness include gap di scadenza, long/short put e call, lapse ATM, mark finale incongruente, proxy, ultima seduta senza close, official cash index, lotti, lato eseguibile e conservazione della base effettiva quando il target teorico peggiora il rischio.
"""
    report = report.replace("lifecycle.py verifica regolamento finale ed esposizioni consegnate; emergency.py",
                            "lifecycle.py verifica regolamento finale ed esposizioni consegnate. emergency.py")
    report = report.replace("la regola di entrata a due mezzi spread round trip",
                            "la stessa soglia di ingresso del precedente esperimento")
    target = args.destination / "Report_Robustezza_Operativa_PCHIP.md"
    target.write_text(report, encoding="utf-8")
    (output / target.name).write_text(report, encoding="utf-8")
    with ZipFile(args.destination / "Evidenze_Robustezza_Operativa_PCHIP.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(target, target.name)
        for folder in ("normal", "emergency"):
            for path in (output/folder).glob("submission*"):
                archive.write(path, f"training/{folder}/{path.name}")
        archive.write(validation/"verification/submission.json", "training/verification_extracted.json")
        archive.write(output/"roll_training.json", "training/roll_training.json")
        archive.write(output/"operational_stress_summary.json", "stress/summary.json")
        for path in (output/"dynamic").glob("*_normal.csv"):
            archive.write(path, f"stress/daily/{path.name}")
        for path in (output/"emergency_gated").glob("*_emergency.csv"):
            archive.write(path, f"stress/daily/{path.name}")
        for path in (output/"cap2_exact").glob("*_cap2.csv"):
            archive.write(path, f"stress/daily/{path.name}")
    print(target)


if __name__ == "__main__":
    main()

# HedgingLab · Copertura del collar Brent

Il progetto esegue il backtest giornaliero di un collar sul Brent. Il pricing
usa il moment matching con smile PCHIP. **PCHIP Normal** è il benchmark.
La variante **liquidity-aware** usa la frequenza e lo spread delle quotazioni
per scegliere e dimensionare le opzioni e consente riduzioni sulla quota corrente.

## Esecuzione

Ambiente verificato con Python 3.14.3. Dalla cartella del repository:

```powershell
python -m pip install -r requirements.txt
python main.py --liquidity-aware
python main.py --mark-audit --verify-benchmark
python -m unittest discover -s tests -v
```

`main.py` avvia PCHIP Normal quando non riceve argomenti. Per il training cerca
`COJ21_COZ22_historical_series.xlsx` e `unpivoted_bid_offer_train_clean.parquet`
nella cartella del repository o nella cartella padre. La serie SOFR di training
è già in `data/SOFR.csv`. Si possono passare `--data-dir` o i percorsi espliciti
`--excel`, `--parquet` e `--sofr`.

Il calendario dei fixing di febbraio 2021 usa `COJ21` fino al 25 febbraio
incluso e `COK21` soltanto venerdì 26 febbraio. Nella configurazione di test
la stessa regola fa passare da `COZ22` a `COF23` il 31 ottobre 2022.

Per usare Monte Carlo per lo strike iniziale, il valore giornaliero e le greche:

```powershell
python main.py --pricing monte-carlo --mc-paths 10000 --mc-seed 42
```

La simulazione usa coppie di shock antitetici e riutilizza gli stessi scenari
per gli strike e i bump di prezzo o volatilità. I risultati vanno in
`output/monte_carlo`. Con `--liquidity-aware` vengono salvati in
`output/monte_carlo_liquidity_aware`.

Per provare il prolungamento cubico PCHIP ai bordi dello smile del collar:

```powershell
python main.py --liquidity-aware --smile-extrapolation pchip
```

Il polinomio terminale viene prolungato per una sola distanza fra nodi. La
prova salva i risultati in `output/liquidity_aware_pchip_tails`. Il riepilogo
confronta le code piatte e cubiche sugli strike estremi esclusi, in punti
percentuali di volatilità. I mark teorici Black-76 delle opzioni di copertura
sono conteggiati per coppia ticker-seduta e riportati a parte.

Per il test riservato occorrono i dati del periodo 6 aprile 2021–31 ottobre 2022:

```powershell
python main.py --config test --liquidity-aware --excel TEST.xlsx --parquet TEST.parquet --sofr TEST_SOFR.csv
```

L'Excel contiene il primo future (`COJ21` o `COZ22`), con data, settlement,
bid e ask. Il Parquet contiene l'anagrafica delle opzioni, settlement e bid/ask
dell'opzione e del suo sottostante, oltre ai giorni residui a scadenza. La serie
SOFR deve includere l'osservazione lavorativa precedente all'emissione.
`--final-future-settlements` accetta il cash index ufficiale ICE per futures
ancora aperti dopo l'ultima seduta. Il CSV richiede `ticker`, `last_trade_date`,
`publication_date` e `cash_index`.

## Risultati e report

I replay scrivono `submission.json` e `submission_daily.csv`. Le opzioni di
training sopra usano `output/liquidity_aware` e `output/benchmark_mark_audit`.
I risultati del test hanno cartelle separate. `--output-dir` consente di
scegliere un percorso esplicito.

L'audit confronta settlement e prezzi Black-76 stimati lasciando fuori il ticker
valutato, poi stima la sensibilità del P&L ai mark mancanti con operazioni fisse.
Per il report completo, apri `report/report.tex` e usa in VS Code **Terminale →
Esegui attività → LaTeX: compila report**. Su Windows lo stesso comando è:

```powershell
powershell -NoProfile -File report/build.ps1
```

Il PDF in inglese viene scritto in `report/hedginglab-liquidity-aware.pdf`.
Il sorgente usa il logo e le figure vettoriali in `report/figures`. Per rigenerare
le figure e i numeri del report, esegui il benchmark con `--mark-audit`, la
variante `--liquidity-aware` con entrambe le code dello smile e il replay con
`--pricing monte-carlo`, poi esegui `python -m report.generate_figures`.
`--runs-dir` permette di usare una cartella alternativa con questi quattro replay
generati con il calendario corrente.

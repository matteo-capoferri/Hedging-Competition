# Hedging competition

## Esecuzione

Richiede Python 3.11 o successivo. Da PowerShell, nella cartella dello script:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

I dati originali restano locali. Se il Parquet e il file Excel sono nella
cartella superiore, avviare `main.py --data-dir ..` con lo stesso interprete.

Per il training usare `python main.py --config train --no-show`. Per il test:

```powershell
python main.py --config test --parquet $parquetTest --sofr $csvSofr --output-dir output/test --no-show
```

Le variabili PowerShell indicano i percorsi effettivi dei file ricevuti.
Il workbook fornito contiene già entrambi i fogli front-month. Per sostituirlo
usare `--excel`. Gli esperimenti accettano le stesse opzioni dati.

## Preprocessing

Il backtest include i fixing SOFR dal 3 gennaio 2020 al 26 febbraio 2021 in
`data/SOFR.csv` ([serie SOFR, New York Fed tramite FRED](https://fred.stlouisfed.org/series/SOFR)).
La cassa matura al tasso realizzato ACT/360. Per scontare il collar fino
all'ultimo fixing si assume una curva piatta all'ultimo tasso già pubblicato,
con capitalizzazione giornaliera. Per un altro periodo occorre estendere
il CSV includendo almeno il fixing disponibile all'emissione.

Le due funzioni sono in `preprocessing/options.py`.

- `filter_option_quotes` seleziona opzioni in vita con bid e ask validi,
  mid di almeno 0,05 USD/barile e spread relativo al massimo del 50%.
- `filter_smile_quotes` verifica tipo di opzione, strike, prezzo del future e
  limiti del settlement usato per il calcolo della volatilità implicita.

`load_market_data` restituisce un oggetto `MarketData` con quattro campi:

- `calibration_quotes`: entrambi i filtri esistenti, per smile e beta di volatilita'.
- `trading_quotes`: filtro di liquidita' e metadati validi, senza richiedere
  che il settlement sia invertibile in IV. Usato per selezione e bid/ask di apertura.
- `marking_quotes`: quote originali per settlement, metadati delle posizioni
  e bid/ask di chiusura. I prezzi teorici non diventano prezzi eseguibili.
- `spot`: storico dei due futures selezionati (primo da Excel, secondo da Parquet),
  indicizzato per data e ticker, con settlement, bid e ask.

Le soglie di liquidita', la costruzione degli smile e le regole di selezione
degli strumenti restano invariate. Le greche di una candidata fuori dal campione
di calibrazione usano il fallback corrente sullo stesso future e scadenza;
se questo e' insufficiente, resta l'errore esplicito esistente.
`prepare_market_data` mantiene l'interfaccia dei notebook (calibrazione, spot).
Le osservazioni futures identiche
vengono accorpate. Bid o ask discordanti per la stessa data diventano mancanti;
un'operazione che richiede quel prezzo viene saltata, mantenendo la posizione precedente.

`main.py` chiama in sequenza la preparazione dei dati, il calendario,
gli smile, la simulazione e il calcolo del collar. Il calendario usa le sedute Brent verificate
nei fogli COJ21 e COZ22. Il primo future copre tutti i fixing tranne l'ultimo:
nel training COJ21 copre 19 fixing e COK21 solo il 26/02/2021;
nel test COZ22 copre 20 fixing e COF23 solo il 31/10/2022.
Fonti ICE per le sedute e scadenze: [specifiche del Brent](https://www.ice.com/products/219/Brent-Crude-Oil-Futures)
e [avviso di ottobre 2022, p. 6](https://www.ice.com/publicdocs/futures/TempTradingHours2022.pdf).
La correlazione è ristimata con i dati disponibili a ogni seduta.

Il backtest usa il moment matching e il suo strike zero-cost; lo strike Monte Carlo
rimane un confronto separato. Il valore iniziale MM deve essere inferiore a un
centesimo di USD in valore assoluto sul nozionale di un milione di barili.
Il patrimonio prima dell'apertura e' zero e un eventuale valore iniziale del collar
entra nel P&L. La riconciliazione giornaliera tra P&L per componenti e variazione
del patrimonio e' controllata automaticamente. All'ultima data il payoff rimane
nel valore del collar e non viene anche accreditato in cassa.

`main.py` salva in `output/backtest` il CSV giornaliero, le dieci sedute con P&L
quadratico maggiore, un riepilogo JSON e un grafico con patrimonio, P&L, P&L²
e posizioni. La destinazione si cambia con `--output-dir`.
Le diagnostiche dettagliate degli ordini (obiettivi, esecuzioni e operazioni saltate)
sono raccolte solo nei test contabili, senza appesantire il ciclo del backtest.
`check_accounting` monitora invece ogni esecuzione reale e restituisce la colonna
`accounting_error`, riepilogata anche nel report.

Per verificare pricing, sensibilita', filtri e contabilità su dati sintetici, usare
`python -m unittest discover -s tests -v` con l'interprete dell'ambiente.

## Confronto Monte Carlo e moment matching

Le soglie di selezione sono in `config.py`: `OPTION_STRIKE_BAND=0.10`
e `OPTION_MIN_DAYS=5` (giorni di calendario), per apertura e mantenimento.
Sul primo future la banda e' riferita allo strike equivalente della gamba;
sul secondo e' riferita allo strike equivalente della rispettiva gamba;
sui proxy si conserva la stessa moneyness rispetto al loro future.
Sotto i 5 giorni si tenta la chiusura/sostituzione; una quotazione mancante
puo' impedirla. Il settlement delle opzioni a scadenza resta da implementare.

La copertura vega usa quattro posizioni indipendenti: `put` e `call` sul primo
future, `may_put` e `may_call` sul secondo (con fallback ai proxy).
Le due gambe del secondo future hanno strike equivalenti, selezione, beta e
quantita' separati: non viene piu' coperto soltanto il loro vega netto.
Il report usa `held_may_put_*` e `held_may_call_*` al posto di `held_may_*`.
La copertura futures include il delta di tutte le posizioni effettivamente detenute.

`price_deltas_vegas` calcola insieme prezzo, delta e vega e restituisce
`(value, delta_april, delta_may, vega_april, vega_may)`, tutti per barile.
Sostituisce anche la precedente funzione `collar_vegas`: calendario, fixing,
input di mercato e valore base vengono preparati una sola volta.
Il parametro `bump=0.0001` controlla lo spostamento parallelo dello smile
per i vega, espressi per unita' di volatilita' decimale.

Il Monte Carlo usa di default variabili antitetiche: `n_paths` comprende sia
gli scenari originali sia quelli con shock opposti. Con un numero dispari,
uno scenario resta senza coppia. `antithetic=False` permette il confronto con
il campionamento indipendente precedente; gli shock forniti esplicitamente
sono sempre rispettati senza modificarli.
`prepare_brownians` precalcola tempi e browniani correlati, riutilizzati nella
ricerca dello strike, tra put e call e nei bump di prezzo e volatilita'.
Il cambio di campionamento modifica i risultati MC anche a seed invariato;
il moment matching non cambia. Le coppie non sono osservazioni indipendenti:
eventuali errori standard vanno stimati sulle medie di coppia.

La funzione `collar_leg_sensitivities` accetta `arguments['method']`:
`'mm'` (default) oppure `'MonteCarlo'`, con `n_paths` e `seed` già supportati
dal simulatore. Il lancio principale mantiene il moment matching.

Il confronto manuale riutilizza il backtest e cambia soltanto le sensitività
della copertura: strike, valorizzazione del collar, selezione degli strumenti
e prezzi delle opzioni restano comuni. Il prezzo MC viene registrato separatamente.
Il caricamento dati è riutilizzato dall'esperimento NIG, senza eseguirne il modello.

```powershell
python -m tests.compare_monte_carlo --benchmark-only
python -m tests.compare_monte_carlo --paths 25000 --seeds 42 7
```

Tempi, prezzi e risultati sono salvati in `output/monte_carlo` (escluso da Git).
Le misure dei tempi escludono il caricamento dati, riportato separatamente nel log.
I numeri casuali sono condivisi fra base e bump come nel simulatore esistente;
seed diversi verificano la sensibilità al campionamento. Non sono state aggiunte
nuove tecniche di riduzione della varianza né modifiche al modello GBM.

Confronto sulle 297 sedute dal 6 gennaio 2020 al 26 febbraio 2021:

| Sensitività | MSE del P&L giornaliero | Variazione MSE | Costi di esecuzione (USD) | Tempo |
| --- | ---: | ---: | ---: | ---: |
| Moment matching | 4.464.244.305 | — | 1.111.840 | 45 s |
| MC, 25.000 percorsi, seed 42 | 4.490.771.337 | +0,59% | 1.123.990 | 307 s |
| MC, 25.000 percorsi, seed 7 | 4.454.971.730 | −0,21% | 1.125.070 | 301 s |

Un MSE minore è migliore. A questa numerosità il vantaggio non è stabile fra
i due seed: il default resta MM. I tempi MC includono anche il calcolo MM usato
come riferimento comune. A 100.000 percorsi è stato misurato soltanto il costo
del calcolo delle sensitività su tre date, non un backtest completo: circa
6–7 secondi nelle due date con tutti i fixing ancora futuri, contro 1,6–2 secondi
con 25.000 percorsi e circa 0,06 secondi con MM.
Questi risultati non valutano il periodo riservato 6 aprile 2021–22 dicembre 2022
e non dimostrano che MC sia peggiore dopo una verifica di convergenza.

## Strategia e prezzi mancanti

La strategia `put_call` copre separatamente put e call su aprile e il
vega netto su maggio. Legge settlement e prezzi di chiusura dall'archivio non filtrato;
i criteri di selezione delle nuove opzioni restano invariati.

Un bid/ask mancante non viene riempito con una quotazione storica. Gli ordini
richiedono il lato corrente necessario; i prezzi teorici non sono prezzi di
esecuzione. I metadati contrattuali possono provenire da osservazioni precedenti.

Se il settlement corrente manca, `backtest/option_marks.py` valuta l'opzione
con Black-76 non scontata, future corrente e IV dello stesso giorno, sottostante
e scadenza. Esclude il ticker target, richiede almeno due strike distinti e
interpola linearmente la IV; fuori dal supporto usa la IV dell'estremo e segnala
l'estrapolazione. Non riporta vecchi settlement o vecchi smile. Se mancano input
utilizzabili, oppure una posizione raggiunge la scadenza, interrompe il run.

Il mark teorico sostituisce anche il settlement nella simulazione della cassa
futures-style e quindi degli interessi: è un'approssimazione, non un flusso
monetario osservato. Nei CSV sono salvati fonte del mark, data della quotazione,
data della IV ed estrapolazione. I conteggi giornalieri includono anche le
posizioni chiuse durante la seduta. Il riepilogo identifica la strategia e i
giorni dipendenti da stime teoriche: una riconciliazione corretta non certifica
l'accuratezza del modello nelle lacune di mercato.

Per verificare il fallback sui ticker detenuti, senza usare la loro quotazione
nel relativo smile:

```powershell
python -m tests.validate_option_marks --backtest output/validated_put_call/daily_backtest.csv --data-dir ..
```

Il controllo salva `mark_validation.csv` e `mark_validation_summary.json`, con
errori di prezzo e delle variazioni fra sedute consecutive, separando le stime
interpolate da quelle estrapolate. Le osservazioni non stimabili sono riportate,
non eliminate silenziosamente. Il campione di validazione riguarda date con
prezzi osservati: non prova l'attendibilità delle stime nei lunghi periodi senza
dati e non costituisce un test out-of-sample della strategia.

Le verifiche manuali sono in `tests`: `python -m tests.quote_availability`
analizza la copertura delle quotazioni. Nessun modulo applicativo importa i test.

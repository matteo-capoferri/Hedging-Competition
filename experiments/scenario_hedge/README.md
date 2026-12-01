# Dimensionamento delle opzioni su scenari

Esperimento separato. Nessuna modifica ai file o alla strategia predefinita del progetto.
Riutilizza il caricamento dati dell'esperimento NIG, senza eseguire il modello NIG.

```powershell
python -m unittest experiments.scenario_hedge.test_scenarios -v
python -m experiments.scenario_hedge.run --penalties 0.5 1 2
```

Il confronto usa lo stesso collar, gli stessi strumenti selezionati, gli stessi
mark e la stessa contabilità del GBM. La banda sulle quantità è disabilitata.
CSV giornalieri, diagnostica e riepilogo sono nella sottocartella `output/`,
ignorata dal Git del progetto. Non serve installare nuove dipendenze.

## Regola verificata

- Quattro fattori: due prezzi futures e due spostamenti relativi delle IV.
- 81 scenari deterministici con pesi Gauss-Hermite; nessuna variabilità da seed.
- Correlazioni sui cambiamenti dei precedenti 60 giorni, oggi incluso, con almeno
  20 osservazioni complete; riduzione del 10% delle correlazioni verso zero.
- Scala degli shock di prezzo dalle IV ATM correnti; variazioni delle IV dalla
  volatilità storica dei cambiamenti logaritmici delle IV. Nessun drift stimato.
- Orizzonte al prossimo giorno lavorativo. Si riducono le durate residue e si
  incorporano gli eventuali fixing del collar nel giorno dello scenario.
- Rivalutazione con lo stesso moment matching del collar e Black delle opzioni,
  con convenzione sticky moneyness. I cambiamenti delle opzioni sono ancorati al
  loro prezzo teorico iniziale: nessun guadagno dal semplice cambio di mark.
- Quantità entro ±25% del target GBM e penalizzazione degli scostamenti, pesati
  per il rischio dello strumento dopo la copertura delta.
- Posizioni non negoziabili fisse; delta futures ricalcolata sulle quantità effettive.

L'obiettivo è la somma di tre termini in USD²: P&L quadratico atteso negli scenari,
costo stimato di esecuzione al quadrato e penalizzazione dello scostamento dal GBM.
Il costo è stimato tramite mezzo spread per i contratti scambiati, inclusi i futures
e le chiusure. Non si sottrae un costo odierno a un P&L di domani prima di elevarlo
al quadrato: sarebbe una compensazione fra giornate diverse.

È un'approssimazione per scegliere le quantità, non l'ottimo esatto del punteggio
di gara: non include l'interazione con il P&L già maturato oggi, usa futures
continui durante l'ottimizzazione e omette il funding dalla previsione del rischio.
Il backtest finale usa invece lotti interi, esecuzioni bid/ask rispetto al settlement
e funding originali. Per le opzioni si confrontano gli arrotondamenti vicini della
soluzione, includendo sempre il target GBM come candidato.

## Controlli e limiti

Si ritorna al dimensionamento GBM con storia insufficiente, smile corrente
inadeguato, proxy non supportato, spread non validi, opzioni in scadenza entro
l'orizzonte, rischio numerico non finito o mancata convergenza del solver.
Le selezioni, le posizioni bloccate e i prezzi rimangono gestiti dal backtest comune.
Un fallback non crea liquidità e non risolve dati mancanti anche per il GBM.

Le penalizzazioni 0,5, 1 e 2 sono fissate prima del confronto, attorno al valore
centrale 1: si riportano tutte, senza promuovere automaticamente la migliore.
Le suddivisioni trimestrali sono descrittive. Questo dataset è già stato analizzato,
quindi non viene presentato come una nuova verifica indipendente fuori campione.

I prezzi di riferimento del collar e molti mark delle opzioni restano GBM; ogni
vantaggio è condizionato anche a questa convenzione. Gli scenari gaussiani non
dimostrano robustezza a salti o regimi futuri diversi. Calendario e regolamento
a scadenza mantengono i limiti del progetto principale.

Per evitare una copia della contabilità, l'adattatore compila una copia locale
della funzione del backtest con una sola chiamata inserita prima degli ordini.
Non cambia file o funzioni globali. Verifica che il punto di inserimento sia unico;
se il backtest viene riorganizzato, l'esperimento richiede una verifica esplicita.

## Risultati sul campione disponibile

297 sedute, 6 gennaio 2020–26 febbraio 2021. Più basso è il punteggio, meglio è.

| Regola | MSE (USD²) | Variazione vs GBM | Costi di esecuzione (USD) |
|---|---:|---:|---:|
| GBM attuale | 4.464.244.305 | — | 1.111.840 |
| Scenari, penalizzazione 0,5 | 4.334.391.057 | -2,91% | 2.185.890 |
| Scenari, penalizzazione 1 | 4.376.586.175 | -1,96% | 2.047.330 |
| Scenari, penalizzazione 2 | 4.359.662.059 | -2,34% | 1.821.980 |

Il miglioramento del punteggio compare in tutte le configurazioni, ma non è
uniforme nel tempo. Per il parametro centrale 1:

| Periodo | Variazione MSE vs GBM |
|---|---:|
| 2020 Q1 | +2,92% |
| 2020 Q2 | -27,14% |
| 2020 Q3 | +15,18% |
| 2020 Q4 | +0,02% |
| Gennaio–febbraio 2021 | -0,47% |

La giornata con il maggiore contributo al vantaggio è il 21 aprile 2020.
Escludendola da entrambe le serie, la variazione del punteggio diventa rispettivamente
+0,21%, +0,66% e -0,36%. È un controllo descrittivo della concentrazione del risultato,
non una modifica della strategia né un criterio selezionato per ottimizzarla.
Il P&L cumulato peggiora in tutte le prove: da -1,97 milioni USD del GBM a circa
-3,19, -3,01 e -2,75 milioni USD. Il punteggio della gara misura anche l'ampiezza
dei profitti giornalieri, quindi P&L cumulato e punteggio non sono equivalenti.

In ogni prova: 269 sedute con scenari, 27 fallback (20 per storia insufficiente,
6 per ATM corrente mancante e una per spread futures mancante), una seduta finale
senza rischio residuo. Le quantità cambiano rispetto al target GBM in 253 sedute.

Verifiche completate: 9 test dell'esperimento, 50 test del progetto e 12 test NIG.
Stessi ticker detenuti e stessa valorizzazione giornaliera del collar del GBM;
posizioni bloccate conservate; posizioni finali chiuse; errore contabile massimo
inferiore a 2e-9 USD. Nessun file preesistente modificato.

**Decisione:** lasciare il test separato. Il lieve vantaggio totale, concentrato
in poche giornate e accompagnato da maggiori costi, non basta per sostituire il
riferimento GBM in vista di un test su anni sconosciuti.

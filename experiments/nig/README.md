# Esperimento NIG con fallback GBM

Tutto l'esperimento vive qui. Il codice del progetto è importato in sola lettura;
contabilità, selezione strumenti, costi, funding e prezzi delle opzioni sono riutilizzati.
Non è una sostituzione del modello principale.

## Esecuzione

Dalla radice del repository, nello stesso ambiente Python del progetto:

```powershell
python -m unittest experiments.nig.test_nig -v
python -m experiments.nig.run --paths 32768 --seed 42
python -m experiments.nig.run --paths 32768 --seed 7
```

`--data-dir` seleziona la cartella dei dati. I risultati sono scritti esclusivamente
in `experiments/nig/output/paths_<paths>_seed_<seed>/`:

- `gbm.csv`, `nig.csv`: posizioni, costi, P&L e diagnostica contabile giornalieri;
- `diagnostics.csv`: modello effettivamente usato, motivo del fallback e parametri accettati;
- `summary.json`: punteggi, costi, perdite giornaliere e conteggio dei fallback.

`output/` e le cache Python sono ignorati da Git. Le soglie numeriche sono in
`Settings` in `model.py`; non sono state selezionate in base al P&L.

## Modello e confronto

Per i due future: `F_i(t) = F_i(0) exp(theta_i G_t + sigma_i W_i(G_t) - t psi_i(1))`.
L'orologio inverse Gaussian è comune, con media `t` e varianza `kappa t`;
le gaussiane hanno correlazione ricavata dalla correlazione storica dei log-rendimenti.
Si tratta di un NIG di Lévy, non di un ATS con parametri dipendenti dal tempo.

Cinque parametri sono calibrati congiuntamente alle opzioni OTM correnti dei due
future. L'errore è pesato per il bid-ask spread. Ogni future deve avere almeno
cinque strike e una sola scadenza; non si completa lo smile con quotazioni vecchie.
Il valore precedente accettato serve solo come punto iniziale dell'ottimizzazione.

Il collar è simulato direttamente sui fixing ancora futuri, incorporando quelli
già osservati. Put e call condividono gli stessi percorsi; le delta sono pathwise.
Le vega spostano parallelamente le IV di mercato di un future e ricalibrano
entrambi i marginali, mantenendo invariati i numeri casuali. Sono differenze in
avanti, per unità di volatilità, non derivate rispetto alla sola sigma NIG.

**Il punteggio confronta due coperture sullo stesso collar e sulla stessa
valorizzazione GBM di riferimento.** Cambiano soltanto le delta/vega del collar.
Strike del contratto, strike equivalenti per selezionare le opzioni e Greeks delle
opzioni negoziate restano quelli del backtest esistente. Il prezzo NIG è registrato
separatamente e non entra nel P&L: il modello non può migliorare il punteggio
semplicemente rivalutando il collar con una regola diversa.

Il punteggio è la media dei P&L giornalieri al quadrato, inclusa l'apertura:
più basso è meglio. Il risultato resta condizionato ai mark GBM, anche per le
opzioni senza settlement corrente; non identifica il modello di prezzo "vero".

## Quando torna a GBM

Il controllo avviene a ogni seduta. Si usa integralmente la copertura GBM se:

- mancano opzioni correnti sufficienti oppure gli input NIG non sono validi;
- la calibrazione non converge, arriva ai limiti numerici, è mal identificata
  oppure l'RMSE supera due spread;
- il prezzo Fourier cambia di oltre 0,01 USD/barile affinando l'integrazione;
- la correlazione richiesta non è compatibile con il clock comune;
- manca il secondo momento finito necessario per valutare l'errore Monte Carlo;
- simulazione o Greeks non sono finiti, il controllo di martingala fallisce,
  oppure l'errore standard di delta/vega supera le soglie;
- uno qualsiasi dei bump di volatilità fallisce i medesimi controlli.

Non si pubblicano risultati NIG parziali. Il giorno dopo si riprova con i dati
correnti; non si prolunga automaticamente l'ultimo modello NIG valido.
Gli errori di programmazione non sono nascosti da un `except Exception`.
La posizione effettiva rimane soggetta alla liquidità e alle regole del backtest:
scegliere GBM non garantisce di poter eseguire immediatamente ogni ribilanciamento.

## Limiti prima degli anni successivi

Questi controlli riducono i guasti numerici; non garantiscono che un NIG numericamente
valido abbia la dinamica giusta per un regime futuro. Il trasferimento della
correlazione storica alla misura di pricing è un'ipotesi, non una calibrazione congiunta osservabile.

Il caricamento e il calendario ereditati dal progetto usano i contratti della gara
attuale e i fixing di febbraio 2021. Prima del test su anni successivi occorre
renderli configurabili nel progetto principale e fornire nuovi dati, con lo stesso
protocollo senza scegliere le soglie in base ai risultati del test.
Cambiare il solo percorso dei dati non rende il calendario generico.

## Risultati osservati

Dataset attuale: 297 sedute, dal 6 gennaio 2020 al 26 febbraio 2021,
stesso collar con put strike 44,3405826336. Il NIG non migliora questa copertura.

| Esecuzione | MSE (USD²) | Variazione vs GBM | Costi di esecuzione (USD) |
|---|---:|---:|---:|
| GBM | 4.464.244.305 | — | 1.111.840 |
| NIG + fallback, 32.768 percorsi, seed 42 | 5.218.322.999 | +16,89% | 3.071.960 |
| NIG + fallback, 32.768 percorsi, seed 7 | 5.754.431.045 | +28,90% | 3.370.500 |
| NIG + fallback, 65.536 percorsi, seed 42 | 5.314.076.119 | +19,04% | 2.584.520 |

Con 32.768 percorsi e seed 42: 154 sedute NIG, 142 fallback e una seduta di payoff ormai fissato.
I fallback sono 94 per dipendenza incompatibile, 29 per smile insufficiente,
14 per parametri al limite, 3 per Greeks rumorose e 2 per mancata convergenza.
Con seed 7 scompaiono i tre fallback per rumore; gli altri conteggi sono uguali.
Con 65.536 percorsi rimane un solo fallback per rumore: 156 sedute NIG e 140
fallback, oltre al payoff finale. Il doppio dei percorsi riduce i costi rispetto
alle due prove precedenti, ma non elimina il peggioramento del punteggio.
Tutte le sedute del 2021 precedenti il payoff ricadono su GBM: questa parte del
campione non dimostra quindi una capacità del NIG di adattarsi agli anni successivi.

Il fit vanilla è buono nelle sedute accettate (RMSE medio circa 0,19 spread),
ma ciò non si traduce in un hedge migliore. Con 32.768 percorsi e seed 42 il P&L prima dei costi
espliciti e degli interessi migliora di 86.900 USD, contro 1.960.120 USD di costi
aggiuntivi: il vantaggio lordo viene più che annullato. Questo non attribuisce
causalmente tutto il peggioramento ai fallback: i costi crescono anche nelle
sedute senza cambio di modello. Il punteggio risente inoltre del seed, soprattutto
attraverso le vega Monte Carlo. Non sono state modificate le soglie per migliorare
questi risultati.

Verifiche: 12 test isolati NIG e 45 test esistenti passano. Tutte le esecuzioni
chiudono tutte le posizioni; errore contabile massimo inferiore a 2e-9 USD.
Il valore giornaliero di riferimento del collar è identico fra le strategie.
I file preesistenti risultano invariati anche confrontandone gli hash.

Decisione: mantenere GBM come riferimento operativo e NIG come esperimento.
Prima di promuoverlo servirebbero Greeks più stabili e un miglioramento netto dei
costi su dati successivi, mantenendo separati sviluppo e verifica fuori campione.

Fonti per le convenzioni numeriche:
[SciPy NIG](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.norminvgauss.html),
[Lewis, Fourier pricing](https://www.maths.univ-evry.fr/pages_perso/crepey/Finance/ExpLevy.pdf).

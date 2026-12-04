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

`load_market_data` restituisce tre DataFrame. `quotes` contiene le opzioni
su tutte le date disponibili che passano entrambi i filtri. `spot` contiene lo
storico dei due futures selezionati (primo da Excel, secondo da Parquet), con le colonne
`date`, `future_ticker`, `settlement`, `bid` e `ask`. Il terzo DataFrame conserva le quote grezze per esecuzione e mark. Le osservazioni futures identiche
vengono accorpate. Bid o ask discordanti per la stessa data diventano mancanti;
un'operazione che richiede quel prezzo viene saltata, mantenendo la posizione precedente.

`main.py` chiama in sequenza la preparazione dei dati, il calendario,
gli smile, la simulazione e il calcolo del collar. Il calendario applica Annex B alle sedute Brent verificate
nei fogli COJ21 e COZ22. Il primo fixing sul secondo future è il 25/02/2021
nel training e il 28/10/2022 nel test. Gli ultimi fixing sono il 26/02/2021 e
il 31/10/2022. Fonti ICE: [specifiche del Brent](https://www.ice.com/products/219/Brent-Crude-Oil-Futures)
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
Il CSV registra selezioni, posizioni effettive e ordini saltati.
`check_accounting` restituisce la colonna `accounting_error`, riepilogata
anche nel report.

Per verificare pricing, sensibilita', filtri e contabilità su dati sintetici, usare
`python -m unittest discover -s tests -v` con l'interprete dell'ambiente.

## Confronto Monte Carlo e moment matching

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

## Smile mancanti del collar

Per ogni future con fixing residui il backtest usa lo smile corrente alla prima
scadenza disponibile ancora in vita. In sua assenza mantiene costanti i nodi
in `K/F` e riporta il livello dello smile osservato per un massimo di 3 sedute ICE.
Superato questo limite, può ancora usare la forma originaria fino a 10 sedute
se la riancora a un livello ATM supportato. Entrambi i limiti sono inclusivi.
La forma deve appartenere allo stesso future, avere una scadenza ancora in vita
e coincidere con quella corrente se il nastro la identifica. Una forma stimata
non diventa mai la fonte di un riporto successivo.

L'aggiornamento ATM usa il mid bid/ask corrente sulla stessa scadenza, con
spread relativo al massimo del 20%. Accetta un nodo ATM o due strike che
racchiudono il future con distanza al massimo pari al 15% del suo prezzo.
L'ATM d'origine viene dallo smile osservato o dal mid della data di origine.
Applica
`IV_nuova(k) = IV_origine(k) + ATM_corrente - ATM_origine`. Se manca il
livello ATM diretto, può usare l'altro future del collar come proxy. La
regressione con intercetta usa fino a 60 variazioni su sedute consecutive,
stimate con sole osservazioni antecedenti alla valutazione e scadenza fissa
per ciascun future. Servono almeno 20 variazioni appaiate, `R² >= 0.35`
e `0 < beta <= 3`. La variazione di livello è il beta per la variazione
dell'ATM osservato del proxy fra la data della forma e la seduta corrente.
Si scartano aggiornamenti con nodi non finiti o IV fuori da `(0, 5]`.

In modalità degradata il collar rimane senza valore e greche supportati. Il
backtest conserva le coperture effettive e sospende gli ordini guidati dalle
greche, continuando a elaborare settlement, scadenze ed eventuali consegne.
I mark delle opzioni seguono le regole del paragrafo successivo, incluso
l'errore esplicito quando una posizione detenuta non dispone di un mark
supportato. Il P&L richiede valori del collar supportati alle due estremità
dell'intervallo. Il riepilogo indica quante sedute sono misurabili e lascia
vuoto l'MSE del periodo completo se mancano osservazioni.

Nel CSV giornaliero `smile_*_source`, `smile_*_source_date`,
`smile_*_age_sessions` e `smile_*_quality` descrivono ogni decisione. In
modalità degradata la data e l'età, quando presenti, si riferiscono alla
forma candidata scartata. Per put e call, `iv_source` identifica IV
osservate, interpolate, estrapolate, riportate, aggiornate ATM o proxy.
`iv_location` indica anche se una griglia riportata o aggiornata viene
interrogata su un nodo, per interpolazione o per estrapolazione.

```powershell
python main.py --no-show --smile-max-carry 3 --smile-max-adjusted 10
python -m tests.compare_smile_fallbacks
```

Il flag `--no-smile-proxy` disabilita il proxy. Il confronto usa le sole
soglie di riporto 1, 3 e 5, mantiene la soglia delle forme riancorate a 10
e include il riporto legacy senza limite. I CSV e `summary.json` sono in
`output/smile_fallbacks`. Gli esperimenti di confronto fra modelli mantengono
esplicitamente la policy legacy per riprodurre la loro valorizzazione comune.

### Confronto sul training

Il campione contiene 297 sedute dal 6 gennaio 2020 al 26 febbraio 2021. Il
legacy usa una volta uno smile stale di una seduta su COJ21. Il 23 febbraio
le opzioni su COJ21 sono a scadenza, mentre il collar ha ancora un fixing su
quel future. Tutte le nuove soglie classificano la seduta come degradata.
Il P&L del 23 e 24 febbraio richiede il valore mancante del 23. Sulle 295
sedute comuni l'MSE è 4.502.199.675 USD² per tutte le policy. Sulle 297 sedute
il legacy ha un MSE di 4.471.881.832 USD². Usando il percorso dei mark legacy
del collar per tutte le policy, anche le nuove soglie hanno lo stesso MSE
sulle 297 sedute, perché in quel giorno le posizioni effettive coincidono.

Lo stress test oscura lo smile COJ21 per due blocchi prefissati da 6 e 11
sedute. Nel secondo blocco oscura anche le osservazioni ATM correnti di COJ21.
Il nastro di esecuzione e il marking delle opzioni rimangono disponibili. La
metrica a mark comune usa il percorso del collar legacy del training
integrale più il P&L di cassa delle coperture effettive di ciascuna strategia.
Il delta e il vega residui accoppiano le stesse greche di riferimento del
collar con le posizioni effettive di ciascuna strategia.

| Policy | Carry | ATM | Proxy | Degradate | Età media / massima della forma stale | MSE nativo su 293 sedute comuni (USD²) | MSE a mark comune su 297 sedute (USD²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 18 | 0 | 0 | 0 | 4,89 / 11 | 4.469.323.159 | 4.322.954.703 |
| 1 seduta | 2 | 5 | 9 | 2 | 4,75 / 10 | 4.420.312.199 | 4.317.888.334 |
| 3 sedute | 6 | 3 | 7 | 2 | 4,75 / 10 | 4.303.912.226 | 4.319.631.741 |
| 5 sedute | 10 | 1 | 5 | 2 | 4,75 / 10 | 4.477.627.221 | 4.320.778.325 |

I conteggi riguardano le 294 sedute in cui COJ21 è attivo. COK21 ha uno smile
corrente in tutte le sue 296 sedute attive. Il run stale più lungo è di 11
sedute per il legacy e di 10 per ciascuna nuova soglia. Le due sedute degradate
sono il giorno 11 dello stress e la seduta di scadenza del 23 febbraio. Per le
nuove policy mancano quattro P&L giornalieri e l'MSE nativo completo resta
indisponibile. Il legacy ha un MSE nativo completo di 4.413.715.410 USD².

| Policy | Delta residuo medio assoluto COJ21 / COK21 (barili) | Vega residuo medio assoluto COJ21 / COK21 (USD per punto di IV) |
| --- | ---: | ---: |
| Legacy | 10.864 / 1.136 | 1.406 / 149 |
| 1 seduta | 11.597 / 1.359 | 1.400 / 261 |
| 3 sedute | 11.480 / 1.295 | 1.400 / 243 |
| 5 sedute | 11.041 / 1.167 | 1.406 / 182 |

I rischi residui sono calcolati sulle 17 sedute oscurate. Le differenze di MSE
a mark comune sull'intero campione sono inferiori allo 0,12% rispetto al
legacy. I risultati descrivono questo scenario di stress sul training.

Il training disponibile si ferma prima del periodo riservato. Per misurare
lo stesso confronto sul test servono il Parquet e il SOFR del test.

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
utilizzabili per una posizione detenuta, il backtest segnala un errore di marking.
Alla scadenza elabora il payoff e l'eventuale consegna del future.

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

## P&L attribution e confronto paired

```powershell
python main.py --no-show --attribution --output-dir output/put_call_attributed
python -m reporting.compare_strategies --option-band 0.05
python -m reporting.compare_strategies --baseline-csv $baselineCsv --candidate-csv $candidateCsv
```

Il primo comando abilita la full revaluation MM. Il secondo esegue il controllo
con attribution spenta e accesa, confronta il put/call con il collar scoperto
e, con `--option-band`, con un valore della banda di ribilanciamento già
supportata dal backtest. Il terzo confronta due esportazioni giornaliere alla
stessa base di valorizzazione del collar, verificata sulle date sovrapposte.

### Ordine di rivalutazione

L'intervallo tra due chiusure parte dalle posizioni effettive alla chiusura
precedente. Le variazioni sono incrementi fra rivalutazioni consecutive dello
stesso portafoglio. L'ordine attribuisce le interazioni al fattore aggiornato
per ultimo. Un ordine diverso può quindi cambiare le singole componenti.

1. **Tempo.** Avanza l'orologio. I fixing attraversati restano provvisoriamente
   nel calendario a tempo zero, con il future della chiusura precedente.
2. **Fixing.** Sostituisce quei fixing con i settlement effettivi. Le variazioni
   dei future si applicano ai fixing ancora aperti.
3. **Future.** Aggiorna il primo, poi il secondo e gli eventuali proxy. Il
   collar conserva la griglia in `K/F`. Per ciascuna opzione Black la IV resta
   fissa allo strike contrattuale in questa fase. La componente include il MTM
   dei future effettivamente detenuti. Il MTM da consegne elaborate in ritardo
   compare separatamente.
4. **Smile.** Cambia prima il livello ATM moltiplicando la forma precedente
   per il rapporto tra i livelli ATM. Poi aggiorna la forma normalizzata.
   L'ATM del collar segue l'interpolazione del pricer, con eventuale valore
   di estremità. Per le opzioni, se manca un ATM locale ai due estremi,
   attribuisce la variazione della IV allo strike al livello e la segnala
   come `local_iv_only`.
5. **Correlazione e discount factor.** Aggiorna prima la correlazione, poi il
   fattore di sconto. I mark Black futures-style delle opzioni sono
   non scontati, come nella contabilità del backtest.
6. **Mark, costi e funding.** Per ciascuna opzione prende come punto di partenza
   il mark contabilizzato a t−1 e gli somma la variazione teorica. La differenza
   dal mark contabilizzato a t è pubblicata a parte per settlement osservati
   e mark modellati. La teoria usa le altre opzioni dello stesso future e
   della stessa scadenza quando disponibili, con la IV operativa come fallback
   dichiarato. Per le opzioni in scadenza usa l'intrinseco teorico. Costi di
   esecuzione e funding vengono dal ledger. L'eventuale movimento di
   un'opzione priva di input teorici finisce nel residuo non spiegato.

L'emissione ha una componente propria. Se uno dei due mark del collar
manca, l'intervallo è segnalato come non supportato e rimane fuori dalle
statistiche aggregate. Il dettaglio delle opzioni rimane consultabile.
`check_accounting` verifica il ledger e l'attribution verifica separatamente
la riconciliazione delle componenti con il P&L giornaliero.

### Report

Il CSV giornaliero affianca delta, vega e gamma del portafoglio pre e post
ordini allo stesso mercato di chiusura. Il pre trade incorpora le consegne
automatiche da scadenza. La gamma e la cross-gamma usano differenze centrate
con bump dello 0,1% dei future. Per strumenti su altri future le sensibilità
sono proiettate sui due contratti di copertura se la regressione è disponibile.
Il vega è in USD per unità di volatilità decimale. Il file
`attribution_options.csv` identifica quantità, fonti, staleness e mark
teorico ancorato per ciascuna posizione entrata nell'intervallo.

`attribution_second_moments.csv` contiene $M_{ij}=E[X_iX_j]$.
La somma di tutte le celle dà l'MSE del P&L sulle sedute attribuite.
La somma di riga misura il contributo netto della componente all'MSE,
inclusi i compensi con gli altri fattori. Il riepilogo riporta anche RMSE,
bias, varianza con denominatore $n$, P&L cumulato, costi, lotti effettivamente
scambiati, fallback e runtime. Le 1, 5 e 10 giornate peggiori sono ordinate
per P&L al quadrato e misurate come quota dell'MSE.

Lo score indicato è la riduzione di MSE rispetto al collar scoperto, sulle
stesse sedute. I regimi usano la volatilità annualizzata dei 20 rendimenti
precedenti del primo future, con soglie del 25% e 50%. Le prime sedute senza
storia sufficiente sono separate. Il confronto paired salva per ogni seduta
la differenza di P&L e di P&L al quadrato, con aggregati per trimestre e
regime sulle date in cui entrambi i P&L sono disponibili.

Il riepilogo include anche le approssimazioni delta e gamma, calcolate con
le greche post trade della seduta precedente e le variazioni osservate dei
future. Sono diagnostiche di Taylor e restano fuori dalla somma contabile.

### Risultati sul training

Il replay comprende 297 sedute, di cui 295 con P&L supportato. Entrambi
gli intervalli esclusi coinvolgono la valorizzazione degradata del 23 febbraio
2021. Il replay con e senza attribution ha prodotto gli stessi ordini,
posizioni e P&L. Lo scarto massimo fra attribution e P&L è
$1,4\times 10^{-8}$ USD.

| Strategia | MSE su 295 sedute (USD²) | RMSE (USD) | Bias giornaliero (USD) | P&L cumulato a fine periodo (USD) | Costi di esecuzione (USD) | Lotti opzioni eseguiti |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Put/call | 4.502.199.675 | 67.098 | −6.582 | −1.941.615 | 1.138.590 | 11.566 |
| Put/call, banda 5% | 4.823.876.254 | 69.454 | −5.909 | −1.743.139 | 1.021.200 | 10.284 |

Il put/call riduce l'MSE del 98,64% rispetto al collar scoperto sulle date
comuni. La banda del 5% riduce i costi del 10,31% e aumenta l'MSE del
7,14%, con un aumento del 24,13% nelle sedute classificate ad alta
volatilità. La banda ha un P&L quadratico inferiore in 121 sedute su 295.
Il confronto usa la stessa configurazione di marking e la stessa policy
smile per entrambe le strategie.

Il confronto fra le esportazioni archiviate `validated_net_vega` e
`validated_put_call` usa le rispettive 297 sedute comuni. Il put/call ha
un MSE inferiore del 44,32% e un P&L quadratico inferiore in 169 sedute.
Questo confronto ha la base di valorizzazione dell'archivio.

| Fattore | Quota netta dell'MSE put/call |
| --- | ---: |
| Forma dello smile | 77,39% |
| Livello dello smile | 7,51% |
| Primo future | 6,14% |
| Esecuzioni sulle opzioni | 5,87% |
| Secondo future | 2,06% |

Nella forma dello smile, la sola put di copertura contribuisce per il
62,35% dell'MSE complessivo. Il prodotto incrociato fra livello e forma
aggiunge 455,7 milioni di USD² alla matrice, contando entrambe le celle.
Il prodotto fra primo future e livello la riduce di 277,5 milioni di USD².
La parte quadratica calcolata dalla gamma della seduta precedente ha un
RMS di 4.350 USD su 294 sedute.

Le 1, 5 e 10 giornate peggiori concentrano rispettivamente il 6,75%,
22,87% e 34,75% dell'errore quadratico. Il 9 novembre 2020 la forma dello
smile spiega −288.195 USD su un risultato giornaliero di −299.372 USD.
L'apertura delle coperture del 6 gennaio 2020 costa 273.890 USD, di cui
271.720 sulle opzioni. In 224 sedute si usano mark teorici per almeno
un'opzione. Su questi mark il termine di basis confronta valutazioni
basate sullo stesso procedimento Black e sugli stessi dati.

La priorità da verificare fuori campione è una copertura della pendenza
dello smile sul primo future, con attenzione alla put e ai prezzi
eseguibili. Ha senso misurare anche il costo di apertura e provare una
regola di esecuzione che risponda allo spread e al rischio residuo.
La banda fissa del 5% ha mostrato un compromesso sfavorevole in MSE
sul training. La gamma può restare una diagnostica mentre si verificano
la stabilità del risultato al variare dell'ordine di attribution e la
sensibilità alle opzioni con mark teorico.

## Selezione cost-aware delle opzioni

```powershell
python main.py --no-show --option-selection liquidity
python -m reporting.compare_option_selection
```

`legacy` è il default. Le alternative si applicano alla put e alla call
sul primo future. La selezione net-vega e proxy sul secondo future segue
le regole esistenti. Per le nuove entrate valgono la banda
$0{,}95 \le K/K_{target} \le 1{,}05$ e almeno 30 giorni residui.
Per il ticker effettivamente detenuto bastano 15 giorni, nella stessa
banda. A parità di punteggio si preferisce il mantenimento, quindi la
vita residua maggiore e lo strike più vicino.

| Modalità | Ranking di base |
| --- | --- |
| `legacy` | Distanza in USD dallo strike equivalente, poi spread |
| `vega_spread` | Vega diviso per spread |
| `combined` | Vega diviso per spread, moltiplicato per $\exp(-\alpha d)$ |
| `liquidity` | Ranking combinato, moltiplicato per $0{,}25 + 0{,}75 f$ |

Qui $d=|\log(K/K_{target})|$ e $f$ è la frequenza di quote valide nelle
ultime 20 sedute di mercato **precedenti** alla seduta corrente. Le sedute
senza righe per il ticker sono incluse nel denominatore. Le date duplicate
contano una volta. Si usano le sedute disponibili se lo storico è più corto.
In assenza di sedute di storico la frequenza è neutra. L'aggiustamento
consente di valutare anche un ticker con uno storico ancora scarso.

Per tutte le modalità nuove il punteggio finale usa lo spread con un
minimo di 0,01 USD/barile, pari al tick usato nel backtest. Aggiunge a
questo denominatore due volte il costo stimato di transizione, diviso per
i barili della posizione target. Infine pesa il punteggio per la quota di
vega coperta dopo l'arrotondamento a lotti interi. Il costo di transizione
usa il mezzo spread per l'apertura o il ribilanciamento, per la chiusura
del vecchio ticker in caso di switch e per il cambiamento dei lotti futures
indotto dal delta della singola scelta. La componente futures è una stima
incrementale della scelta, prima del calcolo del delta consolidato.

`--option-alpha` vale di default $\log(2)/\log(1{,}05)$, così il peso del
ranking combinato si dimezza a $K/K_{target}=1{,}05$. Il minimo vega
è 0,01 USD/barile per unità di volatilità decimale. `--option-max-lots`
limita il target a 2.500 lotti per gamba. I parametri sono fissati prima
del confronto. Lo spread minimo regolarizza il punteggio. Il costo
stimato usa il mezzo spread osservato anche quando è zero.

Il ranking legge le quote dal trading universe e usa il marking esistente
per mark e greche, con cache delle inversioni e delle greche per seduta.
La calibrazione continua a usare il proprio filtro. Per uno switch servono
una chiusura eseguibile e uno spread corrente misurabile sul vecchio ticker.
Se la chiusura è bloccata il backtest registra la posizione effettivamente
detenuta. La normale chiusura senza sostituzione può usare il solo lato
necessario. Settlement, esercizio e P&L di esecuzione restano quelli del
ledger. Il CSV separa scelta, posizione effettiva, motivi di blocco e
componenti del costo stimato.

Il confronto salva i replay in `output/option_selection`. Riporta durata
media delle posizioni in sedute consecutive con lo stesso ticker e segno,
giorni stale con quotazione assente, quantità massima per gamba e vega
residuo per gamba in USD per punto di IV. Le posizioni aperte a fine
periodo sono segnalate come censurate. In `temporal_contributions.csv`,
il contributo di ciascun mese o trimestre è la somma delle differenze di
P&L al quadrato in quel periodo, divisa per le sedute confrontabili
sull'intero campione.

### Risultati sul training

Il replay copre 297 sedute, di cui 295 con P&L disponibile. La serie dei
mark del collar coincide esattamente fra tutti i replay. Il legacy
coincide con il run archiviato in `output/pnl_diagnostics/put_call` sui
117 campi comuni del CSV.

| Modalità | MSE su 295 sedute (USD²) | Costi di esecuzione (USD) | Turnover opzioni (lotti) | Turnover future (lotti) | Giorni stale | Max quantità lorda (lotti) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy` | 4.502.199.675 | 1.138.590 | 11.566 | 3.616 | 224 | 1.914 |
| `vega_spread` | 4.983.024.765 | 1.879.880 | 16.140 | 3.636 | 180 | 1.800 |
| `combined` | 4.983.024.765 | 1.879.880 | 16.140 | 3.636 | 180 | 1.800 |
| `liquidity` | 4.983.024.765 | 1.879.880 | 16.140 | 3.636 | 180 | 1.800 |

Le tre alternative generano gli stessi ordini e posizioni su questo
campione. La put resta aperta per 279 sedute in tutti i replay. La call
passa da un episodio di 277 sedute a quattro episodi di durata media
69,25 sedute. I massimi per gamba sono 886 lotti per la put, 966 per
la call e 90 per la copertura del secondo future in tutti i replay.
Il vega residuo medio assoluto della call passa da 1.148 a 803 USD per
punto di IV, mentre per put e secondo future resta a 28 e 35 USD.

L'MSE delle alternative cresce del 10,68% e i costi del 65,11%.
I tre switch della call aggiungono 724.710 USD di costo di esecuzione
sulle opzioni rispetto alle stesse sedute del legacy. Nel confronto
paired, il primo trimestre 2020 contribuisce per +569,54 milioni di
USD² al divario di MSE complessivo. Il secondo trimestre contribuisce
per −92,26 milioni di USD² e il divario complessivo è +480,83 milioni
di USD². Il CSV temporale contiene anche i contributi mensili.

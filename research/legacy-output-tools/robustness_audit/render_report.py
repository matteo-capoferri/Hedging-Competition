from pathlib import Path
import json
import numpy as np
import pandas as pd

p=Path(__file__).resolve().parent
def read(name):
    return json.loads((p/name).read_text(encoding='utf-8-sig'))
def fmt(x, digits=2):
    return format(x,f',.{digits}f').replace(',','@').replace('.',',').replace('@','.')
def m(x):
    return fmt(x/1e6)
def pct(x):
    return fmt(x*100,2)+'%'
def row(*args):
    return '| '+' | '.join(str(v) for v in args)+' |'
def table(heads, values):
    return '\n'.join([row(*heads),row(*(['---']+['---:']*(len(heads)-1))),*(row(*v) for v in values)])

j=read('metrics.json')
a=j['no_april']
g=j['strict_control_archived']
x=read('missing_option_quotes.json') if (p/'missing_option_quotes.json').exists() else None
names=dict(de30255='Delta-vega, 3 opzioni',**{'7451004':'Smile spline, stesso roll','2e19f45':'Roll 19+1','520ca3f':'Tre universi e sensitività unificate',
            'c23884c':'May separato, nuovi filtri','c23884c_18_2':'Ultimo commit riallineato al roll 18+2'})
vers={k:read(k+'/replay.json') for k in names}
commits=table(['Replay', 'Intervento', 'Apr + May', 'Put strike', 'MSE in mln USD²','Costi USD','Tempo s'],
    [(k,names[k], ' + '.join(map(str,v['fixing_counts'].values())),fmt(float(v['Kp']),6),m(v['mse']),
      fmt(v['futures_cost']+v['options_cost'],0),fmt(v['elapsed'],1)) for k,v in vers.items()])
commits+='\n\nA parità di percorso del collar, la versione riallineata vince '+str(g['wins'])+'/297 confronti giornalieri rispetto a 7451004. Migliora un trimestre su cinque (T4 2020, +1,94%). L’intervallo al 95% da bootstrap a 10 sedute per il risparmio medio è da −149,42 a +89,94 milioni di USD². Il P&L cumulato migliora da −1,843 a −1,178 milioni USD. Lo score e il P&L cumulato descrivono obiettivi differenti.'
ts=[]
for nd,b in [(3,.1),(5,.1),(10,.1),(5,.075),(5,.125)]:
    v=vers['c23884c'] if nd==5 and b==.1 else read(f'c23884c_d{nd}_b{b}/replay.json')
    ts.append((nd,pct(b),m(v['mse']),fmt(v['futures_cost']+v['options_cost'],0)))
commits+='\n\n'+table(['Giorni minimi, variante c23884c','Banda','MSE mln USD²','Costi USD'],ts)
commits+='\n\nPerturbazioni una alla volta, sulla convenzione nativa 19+1. Tutte le varianti hanno 297 sedute, quantità finali nulle e riconciliazione entro 1,9×10⁻⁹ USD. Lo score entro questa griglia è quasi invariato. Nessuna selezione di soglia dal minimo in-sample.'
summary=[]
for label,vals,ledger in [('Working tree',a['old'],j['ledger']['legacy']),('Front a zero',a['new'],j['ledger']['no_april']),
                         ('Delta sticky coerente, front',j['sticky_april']['new'],j['ledger']['sticky_april']),
                         ('Commit de30255',j['full_297_no_april']['old'],j['native_costs_turnover']['de30255']),
                         ('de30255 con front a zero',j['full_297_no_april']['new'],j['full_297_no_april']['stress_ledger'])]:
    summary.append((label,vals['n'],m(vals['mse']),fmt(vals['rmse'],0),fmt(vals['bias'],0),m(vals['variance']),
                    fmt(ledger['final_cash'],0),fmt(ledger['execution_cost'],0),
                    '/'.join(str(v) for v in ledger['futures_turnover']),fmt(ledger['option_turnover'],0)))
summary=table(['Base','Sedute','MSE mln USD²','RMSE USD','Bias USD','Varianza mln USD²','P&L cumulato USD','Costi USD','Turnover future A/B','Turnover opzioni'],summary)
summary+='\n\nSulle 295 sedute, 268 vittorie su 295. Il delta di MSE a favore del controfattuale vale 4.032,54 milioni USD². La quantità massima sui future passa da 106/111 a 0/111 lotti e il picco di una singola posizione di opzioni resta 966. Il margine non deriva da un aumento di leva. Il livello massimo di opzioni rimane materiale e invariato. Il ledger comune non mostra blocchi sui futures nel training. Il book ha mark modello su 224 sedute. L’ablazione è una regola senza parametri. Per mostrare la relazione contenuta nel campione, mantenendo rispettivamente '+', '.join(pct(float(k)) for k in j['ablation_path'])+' dell’overlay legacy, i valori sono '+', '.join(m(v['mse']) for v in j['ablation_path'].values())+' milioni USD².'
def paired_table(source):
    return table(['Periodo o classe','N','Legacy MSE mln','Front a zero MSE mln','Riduzione'],
        [(k,v['old']['n'],m(v['old']['mse']),m(v['new']['mse']),pct(v['improvement'])) for k,v in source.items()])
time='**Trimestri**\n\n'+paired_table(a['quarter'])+'\n\n**Mesi**\n\n'+paired_table(a['month'])
time+='\n\n**Controllo cronologico a regola congelata**\n\n'+paired_table(a['frozen_walk_forward'])
time+='\n\nI primi 60 close definiscono l’inizio dei blocchi. Seguono blocchi adiacenti di 45 sedute e una coda. Nessun refit o reinizio del portafoglio. L’MSE della coda si misura in unità di dollari quadrati, a collar praticamente spento.'
pairs=table(['K','Quota legacy peggiori K','Quota senza front peggiori K','N dopo esclusione','MSE legacy mln','MSE front a zero mln','Riduzione'],
    [(k,*[pct(w) for w in a['worst_score_shares'][k]],v['old']['n'],m(v['old']['mse']),m(v['new']['mse']),pct(v['improvement']))
      for k,v in a['symmetric_exclusion'].items()])
pairs+='\n\nLe esclusioni sono simmetriche. Si scarta da entrambe le serie l’unione delle K sedute con \(|P|\) più grande per ciascuna. La peggiore dopo l’ablazione è l’apertura del 6 gennaio 2020 con −273.370 USD. Il risparmio paired è positivo anche dopo aver rimosso fino alle prime 20 di entrambe le serie.'
pairs+='\n\n'+table(['Blocco sedute','Bootstrap Δ MSE p2,5 mln USD²','p97,5 mln USD²'],
    [(k,m(v['p025']),m(v['p975'])) for k,v in a['moving_block'].items()])
pairs+='\n\nIl bootstrap usa 6.000 repliche di blocchi mobili sovrapposti, con seed fissato per la riproducibilità. I blocchi preservano la dipendenza locale dentro il training. Non correggono la scelta ex-post della regola o lo spostamento della distribuzione. Gli intervalli descrivono il campione condizionato alla scelta.'
slices=''
for key,label in [('volatility','Volatilità annualizzata a 20 sedute laggata (soglie 25% e 50%)'),
                   ('maturity','Giorni di calendario residui al close precedente'),
                   ('front_spread','Bid-ask future front, USD/bbl al close precedente'),
                   ('stale_call','Call stale al close precedente')]:
    slices+='**'+label+'**\n\n'+paired_table(a[key])+'\n\n'
quotes=[(k,m(v['old']['mse']),m(v['new']['mse']),pct(v['improvement']),v['ledgers'][1]['blocked_sessions']) for k,v in j['quote_stress'].items()]
if x:
    v=x['paired']
    quotes.append(('Opzioni senza bid/ask, una seduta su cinque',m(v['old']['mse']),m(v['new']['mse']),pct(v['improvement']),x['no_april']['blocked_sessions']))
st='**Spread e blackout**\n\n'+table(['Stress','MSE legacy mln','MSE front a zero mln','Riduzione','Sedute bloccate future'],quotes)
if x:
    st+=f"\n\nLa riesecuzione sulle opzioni oscura {x['masked_sessions']} sedute. Registra {x['no_april']['fallback_or_model_option_days']} sedute con mark modello e picco opzioni di {x['no_april']['peak_options']} lotti, a fronte di 224 e 966 nel replay base. Mantiene cassa riconciliata e copertura dello score di {x['supported']} sedute."
sc=pd.read_csv(p/'synthetic_scenarios.csv')
st+='\n\n**Scenari sul book, RMS in USD**\n\n'+table(['Shock','Legacy SS','Front a zero SS','Legacy SM','Front a zero SM'],
    [(k,*(fmt(float(np.sqrt(np.mean(group[group.convention.eq(c)][n]**2))),0)
         for c in ('sticky_strike','sticky_moneyness') for n in ('legacy','no_april')))
         for k,group in sc.groupby('scenario')])
st+='\n\nSS conserva inizialmente l’IV della vanilla a strike fisso nei movimenti del future. SM trasporta anche le IV delle vanilla con la moneyness, ancorandole all’IV iniziale. Il collar usa la sua convenzione MM in entrambe le prove.'
N=j['attribution']['no_april']['factor']
attr=table(['Componente','MSE isolato mln USD²','Contributo netto mln USD²','Quota netta'],
       [(label,m(v['standalone']),m(v['net']),pct(v['share'])) for label,v in N.items()])
risks=table(['Esposizione RMS','Legacy pre','Legacy post','Front a zero pre','Front a zero post'],
      [(label,*(fmt(j['risk'][n][t+'_'+k]['rms'],1) for n in ('legacy','no_april') for t in ('pre','post')))
       for k,label in [('delta_april','Delta front, bbl'),('delta_may','Delta secondo, bbl'),('vega_april','Vega front, USD/pp'),
                       ('vega_may','Vega secondo, USD/pp'),('gamma_april','Gamma front, USD/(USD/bbl)²'),
                       ('gamma_may','Gamma secondo, USD/(USD/bbl)²'),('cross_gamma','Cross-gamma, USD/(USD/bbl)²')]])
h=j['hindsight']
hi=[(label,m(v['residual']['mse']),pct(v['in_sample_reduction'])) for label,v in h['individual'].items()]
hi.extend([(label,m(h[k]['residual']['mse']),pct(h[k]['in_sample_reduction'])) for label,k in
           [('Due future, lotti costanti','incremental_future_lots'),('Contributi congiunti','joint')]])
for label,k in [('Future +2/0 lotti interi','0.25'),('Future +8/−2 lotti interi','1.0')]:
    v=h['integer_causal_book_ex_post_fit_'+k]['pnl']
    hi.append((label,m(v['new']['mse']),pct(v['improvement'])))
hindsight=table(['Colonna hindsight','MSE residuo mln USD²','Riduzione dal 469,66 mln'],hi)
new=(p/'report_template.md').read_text(encoding='utf-8-sig')
for name,data in dict(COMMITS=commits,SUMMARY=summary,TIME=time,PAIRS=pairs,SLICES=slices,STRESS=st,ATTR=attr,RISKS=risks,HINDSIGHT=hindsight).items():
    new=new.replace('@'+name+'@',data)
new=new.replace('cont or produce diagnostica precedente','contengono diagnostica precedente').replace('I values per data','I valori per data').replace('con atteggiamento a quantità ferma','a quantità ferme')
(p/'Report_Robustezza_Hedging.md').write_text(new,encoding='utf-8')


"""Valorizzazione comune: settlement corrente, altrimenti Black sullo smile di oggi."""
import numpy as np
import pandas as pd

from models.black76 import black_76
from models.extract_smile import smile_nodes


def model_option_quote(today, option, daily_quotes, spot):
    """Stima senza il ticker da valutare, solo con stesso future/scadenza e data.

    Almeno due strike distinti; fuori dal supporto si usa la IV dell'estremo,
    segnalando l'estrapolazione. Nessun riporto di IV da date precedenti.
    La riga restituita serve ai Greeks e al mark, MAI all'esecuzione.
    """
    today = pd.Timestamp(today)
    underlying = option['actual_underlying_ticker']
    days = (option['expiration'] - today).days
    if days <= 0:
        raise ValueError(f"{option['option_ticker']}: regolamento a scadenza non implementato")
    peers = daily_quotes.loc[
        (daily_quotes.date == today)
        & (daily_quotes.actual_underlying_ticker == underlying)
        & (daily_quotes.expiration == option['expiration'])
        & (daily_quotes.option_ticker != option['option_ticker'])
    ]
    if (today, underlying) in spot.index:
        future = float(spot.at[(today, underlying), 'settlement'])
    else:
        prices = peers.underlying_settlement.dropna().unique()
        if len(prices) != 1:
            raise ValueError(f"{underlying} al {today}: future corrente mancante o ambiguo")
        future = float(prices[0])
    if not np.isfinite(future) or future <= 0:
        raise ValueError(f"{underlying} al {today}: future corrente non valido")
    smile = smile_nodes(peers, time=days / 365, skip_invalid=True)
    if len(smile) < 2:
        raise ValueError(f"{option['option_ticker']} al {today}: smile corrente insufficiente")
    strike = option['strike']
    iv = float(np.interp(strike, smile.index, smile.values))
    result = option.copy()
    result['date'] = today
    result['underlying_settlement'] = future
    result['time_to_expiry_days'] = days
    result['settlement_price'] = black_76(future, strike, days / 365, iv, option['option_type'])
    result['mark_iv'] = iv
    result['iv_extrapolated'] = bool(strike < smile.index.min() or strike > smile.index.max())
    result['option_bid'] = result['option_ask'] = np.nan
    return result


def mark_option(today, option, daily_quotes, daily_market, spot):
    """Restituisce mark e riga per i Greeks, mantenendo separata la provenienza.

    date = data di valutazione; quote_date = data della riga di mercato reale.
    I bid/ask sono SEMPRE correnti e non vengono completati da righe storiche.
    Un mark teorico simula anche il regolamento futures-style: non è cash osservato.
    """
    today = pd.Timestamp(today)
    ticker = option['option_ticker']
    if (option['expiration'] - today).days <= 0:
        raise ValueError(f"{ticker}: regolamento a scadenza non implementato")
    current = daily_market.loc[(daily_market.date == today) & (daily_market.option_ticker == ticker)].drop_duplicates()
    if len(current) > 1:
        raise ValueError(f"Quotazioni ambigue per {ticker} al {today}")
    mark = option.copy()
    mark['date'] = today
    mark['quote_date'] = pd.NaT if current.empty else today
    for field in ('settlement_price', 'option_bid', 'option_ask'):
        mark[field] = np.nan if current.empty else current.iloc[0][field]

    own = daily_quotes.loc[(daily_quotes.date == today) & (daily_quotes.option_ticker == ticker)]
    price = mark['settlement_price']
    observed = pd.notna(price) and np.isfinite(price) and price >= 0
    greek_quote = (own.iloc[0].copy() if observed and not own.empty
                   else model_option_quote(today, option, daily_quotes, spot))
    mark['iv_date'] = today
    mark['iv_extrapolated'] = bool(greek_quote.get('iv_extrapolated', False))
    mark['mark_source'] = 'settlement' if observed else 'model'
    if not observed:
        mark['settlement_price'] = greek_quote['settlement_price']
    return mark, greek_quote


def mark_diagnostics(marks, previous, held):
    """Include anche posizioni chiuse oggi, che hanno generato MTM prima della chiusura."""
    used = {ticker for ticker in (*previous.values(), *held.values()) if ticker is not None}
    return {
        'model_option_marks': sum(marks[t]['mark_source'] == 'model' for t in used),
        'extrapolated_option_ivs': sum(bool(marks[t]['iv_extrapolated']) for t in used),
    }

import numpy as np
import pandas as pd
from models.black76 import implied_volatility


def smile_nodes(quotes, *, time=None, skip_invalid=False, invert=None):
    """IV medie per strike, ordinate. Il chiamante seleziona data e scadenza.

    time permette al fallback di usare la vita residua effettiva in anni.
    Con skip_invalid si escludono le IV non invertibili o non positive.
    """
    invert = implied_volatility if invert is None else invert
    nodes = []
    for row in quotes.itertuples(index=False):
        try:
            iv = invert(
                row.underlying_settlement, row.strike,
                row.time_to_expiry_days / 365 if time is None else time,
                row.settlement_price, row.option_type,
            )
        except ValueError:
            if not skip_invalid:
                raise
            continue
        if not skip_invalid or (np.isfinite(iv) and iv > 0):
            nodes.append((row.strike, iv))
    return pd.DataFrame(nodes, columns=['K', 'IV']).groupby('K').IV.mean().sort_index()


def extract_smile(quotes, *, include_expiries=False):
    """
    INPUT:
        quotes = filtered option quotes for all contracts and market dates.

    OUTPUT:
        smiles = dictionary organized as smiles[contract][day].
            K = unique strikes in increasing order.
            IV = mean implied volatilities at those strikes, as decimals.

    Calculate one smile per contract and day.
    Average call and put IV values when they share the same strike.
    Input prices must exceed intrinsic value, as enforced by preprocessing.
    With include_expiries, also retain separate smiles at each live expiry.
    """
    smiles = {}

    for contract in quotes["actual_underlying_ticker"].unique():
        contract_quotes = quotes.loc[quotes["actual_underlying_ticker"] == contract]
        smiles[contract] = {}

        for day in sorted(contract_quotes["date"].unique()):
            daily_quotes = contract_quotes.loc[contract_quotes["date"] == day]
            daily_smile = smile_nodes(daily_quotes, skip_invalid=True)
            if daily_smile.empty:
                continue
            entry = {
                "K": daily_smile.index.tolist(),
                "IV": daily_smile.tolist(),
            }
            if include_expiries:
                expiries = daily_quotes.loc[daily_quotes.expiration > day].groupby("expiration")
                if len(expiries) == 1 and daily_quotes.expiration.nunique(dropna=False) == 1:
                    entry["expiry_smiles"] = {next(iter(expiries.groups)): entry.copy()}
                else:
                    entry["expiry_smiles"] = {}
                    for expiry, rows in expiries:
                        nodes = smile_nodes(rows, skip_invalid=True)
                        if not nodes.empty:
                            entry["expiry_smiles"][expiry] = {"K": nodes.index.tolist(), "IV": nodes.tolist()}
            smiles[contract][day] = entry

    return smiles

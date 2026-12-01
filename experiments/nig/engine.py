"""Greeks NIG del collar e adattatore locale al backtest esistente."""
from types import FunctionType

import numpy as np

from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings
from sensitivities.collar_leg_sensitivities import collar_leg_sensitivities
from .model import (NIGFailure, Settings, brownian_correlation, calibrate,
                    calibration_data, mean_and_se, parameters, simulate_factors,
                    volatility_shift)


def collar_samples(today, arguments, spot, x, settings):
    observed, future, steps = build_calendar(today, arguments['contracts'], arguments.get('schedule'))
    sigma, theta, kappa = parameters(x)
    # Senza secondo momento finito gli errori standard MC non sono affidabili.
    if np.any(1 - 4*kappa*theta - 4*kappa*sigma**2 <= 0):
        raise NIGFailure('infinite_second_moment')
    rho = brownian_correlation(x, arguments['correlation'])
    factors = simulate_factors(x, steps, rho, settings)
    means, errors = mean_and_se(factors)
    if np.any(abs(means-1) > 6*errors + .002):
        raise NIGFailure('martingale_check_failed')
    contracts = arguments['contracts']
    forwards = np.array([spot.at[(today, c), 'settlement'] for c in contracts])
    if not np.isfinite(forwards).all() or np.any(forwards <= 0):
        raise NIGFailure('invalid_future')
    count = len(observed) + len(future)
    # dA/dF per ciascun future, mantenendo fissi i parametri calibrati.
    weights = np.column_stack([factors[:, future.future_ticker.eq(c), i].sum(axis=1)/count
                               for i, c in enumerate(contracts)])
    average = read_fixings(observed, spot).sum()/count + weights @ forwards
    discount = arguments.get('DF', 1.)
    payoffs = discount*np.column_stack([np.maximum(arguments['Kp']-average, 0),
                                       -np.maximum(average-arguments['Kc'], 0)])
    active = np.column_stack([average < arguments['Kp'], average > arguments['Kc']])
    deltas = -discount*active[:, :, None]*weights[:, None, :]
    return payoffs, deltas


class NIGHedge:
    def __init__(self, quotes, settings=Settings()):
        self.quotes, self.settings = quotes, settings
        self.previous = None
        self.records = []

    def __call__(self, today, arguments, spot, smiles):
        # Il GBM resta anche la valorizzazione comune, non solo il fallback.
        legs = collar_leg_sensitivities(today, arguments, spot, smiles)
        record = dict(date=today, model='GBM', reason='settled')
        if build_calendar(today, arguments['contracts'], arguments.get('schedule'))[1].empty:
            self.records.append(record)
            return legs
        try:
            data = calibration_data(today, arguments['contracts'], self.quotes, spot, self.settings)
            x, rmse = calibrate(data, self.settings, self.previous)
            payoffs, delta_samples = collar_samples(today, arguments, spot, x, self.settings)
            deltas, delta_se = mean_and_se(delta_samples)
            vegas, vega_errors = [], []
            for i in range(2):
                shifted = volatility_shift(data, i, self.settings.vol_bump)
                bumped, _ = calibrate(shifted, self.settings, x)
                bumped_payoffs, _ = collar_samples(today, arguments, spot, bumped, self.settings)
                vega, error = mean_and_se((bumped_payoffs-payoffs)/self.settings.vol_bump)
                vegas.append(vega)
                vega_errors.append(error)
            vegas = np.array(vegas).T
            if not np.isfinite(deltas).all() or not np.isfinite(vegas).all():
                raise NIGFailure('nonfinite_greeks')
            if delta_se.max() > self.settings.delta_se_limit or np.max(vega_errors) > self.settings.vega_se_limit:
                raise NIGFailure('noisy_greeks')
            # Pubblica solo un risultato completo: mai mescolare bump falliti e NIG.
            for i, name in enumerate(('put', 'call')):
                legs[name]['deltas'], legs[name]['vegas'] = deltas[i], vegas[i]
            self.previous = x
            values, _ = mean_and_se(payoffs)
            record.update(model='NIG', reason='accepted', rmse_spreads=rmse,
                          delta_se=float(delta_se.max()), vega_se=float(np.max(vega_errors)),
                          nig_value=float(values.sum()), **{f'x{i}': float(v) for i, v in enumerate(x)})
        except (NIGFailure, FloatingPointError, OverflowError) as exc:
            record['reason'] = str(exc)
        self.records.append(record)
        if len(self.records) % 25 == 0:
            print(f'{today.date()}: {len(self.records)} sedute, '
                  f'{sum(r["model"] == "NIG" for r in self.records)} NIG', flush=True)
        return legs


def run_with_nig(hedge, *args, **kwargs):
    # Una copia della funzione con dipendenza locale: nessun monkeypatch globale,
    # nessuna duplicazione della contabilità o modifica al backtest originale.
    original = run_backtest_leg_hedging
    run = FunctionType(original.__code__, dict(original.__globals__, collar_leg_sensitivities=hedge),
                       original.__name__, original.__defaults__, original.__closure__)
    run.__kwdefaults__ = original.__kwdefaults__
    return run(*args, **kwargs)

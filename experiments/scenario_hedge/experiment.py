"""Esperimento isolato: dimensionamento su scenari, con riferimento GBM."""
from dataclasses import dataclass
from inspect import getsource
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from backtest.hedge import rebalance_future
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.black76 import black_76
from models.extract_smile import smile_nodes
from preprocessing.build_calendar import build_calendar
from preprocessing.read_fixings import read_fixings
from pricing.make_collar_pricer_mm import make_collar_pricer_mm


class ScenarioFailure(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    window: int = 60
    min_observations: int = 20
    correlation_shrinkage: float = .1
    max_deviation: float = .25
    penalty: float = 1.

    def __post_init__(self):
        if not 2 <= self.min_observations <= self.window:
            raise ValueError('Invalid history window')
        if not 0 < self.correlation_shrinkage <= 1 or not 0 < self.max_deviation < 1:
            raise ValueError('Invalid shrinkage or quantity bound')
        if not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError('Penalty must be positive and finite')


def gaussian_grid(covariance):
    """81 punti deterministici: quadratura Gauss-Hermite a tre nodi, quattro fattori."""
    grid = np.array(list(product(range(3), repeat=4)))
    nodes = np.array([-np.sqrt(3.), 0., np.sqrt(3.)])
    weights = np.prod(np.array([1/6, 2/3, 1/6])[grid], axis=1)
    return nodes[grid] @ np.linalg.cholesky(covariance).T, weights


def market_scenarios(day, settings):
    today, contracts, spot, smiles = day['today'], day['contracts'], day['spot'], day['smiles']
    prices = spot['settlement'].unstack().reindex(columns=list(contracts)).loc[:today].tail(settings.window+1)
    atm = pd.DataFrame(index=prices.index, columns=contracts, dtype=float)
    for date in prices.index:
        for contract in contracts:
            smile = smiles.get(contract, {}).get(date)
            f = prices.at[date, contract]
            if smile is not None and smile['K'][0] <= f <= smile['K'][-1]:
                atm.at[date, contract] = np.interp(f, smile['K'], smile['IV'])
    if today not in atm.index or not np.isfinite(atm.loc[today]).all():
        raise ScenarioFailure('missing_current_atm')
    if np.any(prices.dropna().to_numpy() <= 0) or np.any(atm.dropna().to_numpy() <= 0):
        raise ScenarioFailure('nonpositive_market_inputs')
    changes = pd.concat([np.log(prices).diff(), np.log(atm).diff()], axis=1).dropna()
    if len(changes) < settings.min_observations:
        raise ScenarioFailure('insufficient_history')
    correlation, deviations = changes.corr().to_numpy(), changes.std().to_numpy()
    if not np.isfinite(correlation).all() or np.any(deviations <= 0):
        raise ScenarioFailure('unstable_covariance')
    correlation = (1-settings.correlation_shrinkage)*correlation + settings.correlation_shrinkage*np.eye(4)
    horizon = today + pd.offsets.BDay(1)
    dt = (horizon-today).days/365
    # I movimenti di prezzo seguono la scala delle IV correnti; la vol-of-vol è storica.
    scale = np.r_[atm.loc[today].to_numpy()*np.sqrt(dt), deviations[2:]]
    covariance = correlation*np.outer(scale, scale)
    shocks, probabilities = gaussian_grid(covariance)
    multipliers = np.exp(shocks-np.diag(covariance)/2)
    forwards = prices.loc[today].to_numpy()
    return horizon, forwards, forwards*multipliers[:, :2], multipliers[:, 2:], probabilities


def collar_changes(day, horizon, forwards, scenario_forwards, vol_multipliers):
    today, contracts = day['today'], day['contracts']
    observed, remaining, _ = build_calendar(today, contracts, day['settings'].get('schedule'))
    known = read_fixings(observed, day['spot'])
    realized = remaining.loc[remaining.date <= horizon]
    future = remaining.loc[remaining.date > horizon]
    dates = pd.DatetimeIndex(future.date).insert(0, horizon)
    steps = (dates[1:]-dates[:-1]).days.to_numpy()/365
    args = day['settings'].copy()
    # Mantiene il tasso noto oggi, senza leggere il funding del giorno successivo.
    payment = day['payment_date']
    if payment is not None and payment > today:
        args['DF'] = args.get('DF', 1.)**(max((payment-horizon).days, 0)/(payment-today).days)
    values = []
    for fs, vols in zip(scenario_forwards, vol_multipliers):
        observed_prices = np.r_[known, [fs[contracts.index(c)] for c in realized.future_ticker]]
        if future.empty:
            average = observed_prices.mean()
            value = args.get('DF', 1.)*(max(args['Kp']-average, 0)-max(average-args['Kc'], 0))
        else:
            markets = [(forwards[i], {'K': day['smiles'][c][today]['K'],
                       'IV': np.asarray(day['smiles'][c][today]['IV'])*vols[i]})
                       for i, c in enumerate(contracts)]
            price = make_collar_pricer_mm(observed_prices, future.future_ticker.eq(contracts[0]).to_numpy(),
                                          steps, *markets, args)
            value = price(*fs)
        values.append(value)
    return day['barrels']*(np.array(values)-day['value'])


def option_changes(option, day, horizon, forwards, scenario_forwards, vol_multipliers):
    contract, today = option.actual_underlying_ticker, day['today']
    if contract not in day['contracts']:
        raise ScenarioFailure('proxy_not_supported')
    i = day['contracts'].index(contract)
    rows = day['daily'].loc[(day['daily'].actual_underlying_ticker == contract)
                            & (day['daily'].expiration == option.expiration)]
    smile = smile_nodes(rows, time=(option.expiration-today).days/365, skip_invalid=True)
    if len(smile) < 2 or option.expiration <= horizon:
        raise ScenarioFailure('insufficient_option_smile_or_expiry')
    f, strike, kind = forwards[i], option.strike, option.option_type
    iv = np.interp(strike, smile.index, smile.values)
    base = black_76(f, strike, (option.expiration-today).days/365, iv, kind)
    shifted_iv = np.interp(strike*f/scenario_forwards[:, i], smile.index, smile.values)*vol_multipliers[:, i]
    values = np.array([black_76(fs[i], strike, (option.expiration-horizon).days/365, v, kind)
                       for fs, v in zip(scenario_forwards, shifted_iv)])
    # Differenza modello-modello: nessun profitto fittizio da un diverso livello del mark.
    return day['lot_size']*(values-base)


def choose_quantities(base, lower, upper, pnl, costs, probabilities, marginal_risk, penalty):
    """Costi odierni e P&L futuri hanno quadrati separati: non si compensano fra loro."""
    if not np.isfinite(pnl(base)).all() or not np.isfinite(costs(base)) or not np.isfinite(marginal_risk).all():
        raise ScenarioFailure('nonfinite_scenario_risk')
    scale = max(float(np.sqrt(probabilities @ pnl(base)**2)), float(costs(base)), 1.)

    def objective(q):
        risk = probabilities @ pnl(q)**2 + costs(q)**2
        anchor = penalty*np.sum(((q-base)*marginal_risk)**2)
        return (risk+anchor)/scale**2

    movable = upper > lower
    if not movable.any():
        return base.copy()

    def expand(z):
        q = base.copy()
        q[movable] = z
        return q

    fit = minimize(lambda z: objective(expand(z)), base[movable], method='SLSQP',
                   bounds=list(zip(lower[movable], upper[movable])),
                   options={'maxiter': 100, 'ftol': 1e-9})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ScenarioFailure('optimizer_failed')
    continuous = expand(fit.x)
    candidates = [base]
    for candidate in product(*[sorted({np.floor(q), np.ceil(q)}) for q in continuous]):
        q = np.array(candidate)
        if np.all(q >= lower) and np.all(q <= upper):
            candidates.append(q)
    # Il target GBM resta candidato anche dopo l'arrotondamento ai lotti interi.
    return min(candidates, key=objective).copy()


class ScenarioHedge:
    def __init__(self, settings=Settings()):
        self.settings, self.records = settings, []

    def __call__(self, day):
        record = dict(date=day['today'], reason='no_open_risk')
        targets = day['target_vegas'].copy()
        if build_calendar(day['today'], day['contracts'], day['settings'].get('schedule'))[1].empty:
            self.records.append(record)
            return targets
        try:
            targets, details = self.size(day)
            record.update(reason='scenarios', **details)
        except (ScenarioFailure, FloatingPointError, np.linalg.LinAlgError) as exc:
            record['reason'] = str(exc)
        self.records.append(record)
        if len(self.records) % 50 == 0:
            print(f'{day["today"].date()}: {len(self.records)} sedute, '
                  f'{sum(r["reason"] == "scenarios" for r in self.records)} scenari', flush=True)
        return targets

    def size(self, day):
        if day['arguments'].get('option_rebalance_tolerance', 0.) != 0:
            raise ScenarioFailure('quantity_band_must_be_disabled')
        horizon, forwards, scenarios, vol_shifts, probabilities = market_scenarios(day, self.settings)
        collar = collar_changes(day, horizon, forwards, scenarios, vol_shifts)
        names, base, previous, lower, upper, spreads, moves, deltas = [], [], [], [], [], [], [], []
        closing_cost = 0.
        mutable = []
        for name in day['names']:
            old, position = day['held'][name], day['quantity'][name]
            option = day['chosen'][name]
            ticker = None if option is None else option.option_ticker
            blocked = False
            if old is not None and old != ticker:
                mark = day['marks'][old]
                closed, _ = rebalance_future(position, 0, mark.option_bid, mark.option_ask,
                                              mark.settlement_price, day['lot_size'])
                blocked = mark.quote_date != day['today'] or closed != 0
                if not blocked:
                    if not np.isfinite([mark.option_bid, mark.option_ask]).all():
                        raise ScenarioFailure('missing_closing_spread')
                    closing_cost += abs(position)*day['lot_size']*(mark.option_ask-mark.option_bid)/2
                    position = 0
            active = not blocked and option is not None and option.date == day['today']
            if not active:
                if not position:
                    continue
                ticker, option = old, day['marks'][old]
            if (option.actual_underlying_ticker not in day['contracts'] or
                    (name == 'may' and option.actual_underlying_ticker != day['contracts'][1])):
                raise ScenarioFailure('proxy_not_supported')
            if ticker not in day["greeks"]:
                raise ScenarioFailure("missing_greeks")
            greek = day['greeks'][ticker]
            if active and (not np.isfinite([option.option_bid, option.option_ask, greek[1]]).all()
                           or option.option_bid < 0 or option.option_ask < option.option_bid or greek[1] <= 0):
                raise ScenarioFailure('non_executable_candidate')
            q = round(-day['barrels']*day['target_vegas'][name]/(day['lot_size']*greek[1])) if active else position
            band = self.settings.max_deviation*abs(q) if active else 0.
            names.append(name)
            base.append(q)
            previous.append(position)
            lower.append(np.ceil(q-band))
            upper.append(np.floor(q+band))
            mutable.append(active)
            spreads.append(day['lot_size']*(option.option_ask-option.option_bid)/2 if active else 0.)
            moves.append(option_changes(option, day, horizon, forwards, scenarios, vol_shifts))
            delta = np.zeros(2)
            delta[day['contracts'].index(option.actual_underlying_ticker)] = greek[0]
            deltas.append(delta)
        if not names:
            raise ScenarioFailure('no_options')
        base, previous, lower, upper = map(lambda x: np.array(x, float), (base, previous, lower, upper))
        moves, deltas = np.column_stack(moves), np.array(deltas)
        future_moves = (scenarios-forwards)*day['lot_size']
        future_quotes = day['spot'].loc[[(day['today'], c) for c in day['contracts']]]
        if not np.isfinite(future_quotes[['bid', 'ask']]).all().all() or (future_quotes.ask < future_quotes.bid).any():
            raise ScenarioFailure('missing_future_spread')
        future_spreads = (future_quotes.ask-future_quotes.bid).to_numpy()*day['lot_size']/2
        old_futures = np.array([day['futures'][c] for c in day['contracts']])

        def futures(q):
            return -day['barrels']*day['deltas']/day['lot_size'] - q @ deltas

        def pnl(q):
            return collar + moves @ q + future_moves @ futures(q)

        def costs(q):
            return closing_cost + np.abs(q-previous) @ spreads + np.abs(futures(q)-old_futures) @ future_spreads

        risk_columns = moves-future_moves @ deltas.T
        marginal_risk = np.sqrt(probabilities @ risk_columns**2)
        selected = choose_quantities(base, lower, upper, pnl, costs, probabilities, marginal_risk, self.settings.penalty)
        targets = day['target_vegas'].copy()
        for i, name in enumerate(names):
            if mutable[i]:
                option = day['chosen'][name]
                targets[name] = -selected[i]*day['lot_size']*day['greeks'][option.option_ticker][1]/day['barrels']
        return targets, dict(changed=int(np.count_nonzero(selected != base)),
                             **{f'{name}_quantity': int(q) for name, q in zip(names, selected)})


def run_experiment(hedge, *args, **kwargs):
    """Inserisce una chiamata locale prima degli ordini, senza modificare il file originale."""
    source = getsource(run_backtest_leg_hedging)
    anchor = '        option_cost = 0.\n'
    if source.count(anchor) != 1:
        raise RuntimeError('Il backtest è cambiato: verificare il punto di inserimento')
    source = source.replace(anchor, '        target_vegas = scenario_targets(locals())\n' + anchor)
    namespace = dict(run_backtest_leg_hedging.__globals__, scenario_targets=hedge)
    exec(compile(source, '<scenario_hedge_adapter>', 'exec'), namespace)
    return namespace['run_backtest_leg_hedging'](*args, **kwargs)

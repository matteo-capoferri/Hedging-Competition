from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import linregress

from models.extract_smile import smile_nodes
from preprocessing.options import filter_option_quotes, filter_smile_quotes


MAX_IV = 5.0  # Upper bound used by the existing Black-76 IV inversion.
ATM_MAX_WIDTH = .15  # Maximum width of the adjacent strike bracket, as a fraction of F.
PROXY_WINDOW = 60
PROXY_MIN_OBS = 20
PROXY_MIN_R2 = .35
PROXY_MAX_BETA = 3.0


@dataclass(frozen=True)
class SmilePolicy:
    max_carry_sessions: int = 3
    max_adjusted_sessions: int = 10
    use_proxy: bool = True

    def __post_init__(self):
        if (not all(isinstance(age, Integral) and not isinstance(age, bool)
                    for age in (self.max_carry_sessions, self.max_adjusted_sessions))
                or not 0 <= self.max_carry_sessions <= self.max_adjusted_sessions):
            raise ValueError("Require integer smile limits with 0 <= carry <= adjusted")


class UnsupportedSmile(ValueError):
    """The collar has active fixings without a supportable smile."""


@dataclass(frozen=True)
class SmileDecision:
    price: float
    smile: dict | None
    source: str
    quality: str
    source_date: pd.Timestamp | None = None
    age_sessions: int | None = None
    expiration: pd.Timestamp | None = None
    atm_location: str | None = None
    atm_shift: float | None = None
    proxy: str | None = None
    proxy_obs: int | None = None
    proxy_r2: float | None = None
    proxy_beta: float | None = None

    def market(self):
        if self.smile is None:
            raise UnsupportedSmile(self.quality)
        return self.price, self.smile


def iv_location(strike, smile):
    strikes = np.asarray(smile["K"], dtype=float)
    if np.isclose(strikes, strike, rtol=1e-10, atol=0).any():
        return "node"
    if strikes[0] < strike < strikes[-1]:
        return "interpolated"
    return "extrapolated"


def valid_smile(smile, *, allow_deterministic=False):
    if smile is None:
        return False
    try:
        strikes, iv = (np.asarray(smile[key], dtype=float) for key in ("K", "IV"))
    except (KeyError, TypeError, ValueError):
        return False
    return (strikes.ndim == 1 and strikes.size > 0 and strikes.shape == iv.shape
            and np.isfinite(strikes).all() and (strikes > 0).all()
            and (strikes[1:] > strikes[:-1]).all()
            and np.isfinite(iv).all() and (((0 < iv) & (iv <= MAX_IV)).all()
                                          or (allow_deterministic and (iv == 0).all())))


def atm_iv(price, smile):
    """Return a close ATM node or bracketed interpolation, in decimal IV."""
    strikes = np.asarray(smile["K"], dtype=float)
    iv = np.asarray(smile["IV"], dtype=float)
    right = np.searchsorted(strikes, price)
    for index in (right, right - 1):
        if 0 <= index < len(strikes) and np.isclose(strikes[index], price, rtol=1e-10, atol=0):
            return float(iv[index]), "observed"
    if 0 < right < len(strikes) and (strikes[right] - strikes[right - 1]) / price <= ATM_MAX_WIDTH:
        return float(np.interp(price, strikes, iv)), "interpolated"
    return None, None


def live_smile(entry, day, expiration=None, *, allow_deterministic=False):
    if entry is None:
        return None, None
    # Plain K/IV dictionaries are still supported for callers with prebuilt smiles.
    if "expiry_smiles" not in entry:
        expiry = entry.get("expiration")
        try:
            expiry = pd.Timestamp(expiry) if expiry is not None else None
        except (ValueError, TypeError):
            return None, None
        if expiry is not None and (pd.isna(expiry) or expiry <= day):
            return None, None
        if expiration is not None and expiration != expiry:
            return None, None
        valid = valid_smile(entry, allow_deterministic=allow_deterministic and expiry is None)
        return (entry, expiry) if valid else (None, None)
    for expiry, smile in sorted(entry["expiry_smiles"].items()):
        if expiry > day and (expiration is None or expiry == expiration) and valid_smile(smile):
            return smile, expiry
    return None, None


class SmileResolver:
    """Resolve daily collar smiles from settlements and an optional ATM quote tape."""

    def __init__(self, spot, smiles, *, sessions=None, quotes=None, contracts=(),
                 policy=SmilePolicy(), allow_deterministic=False):
        self.spot = spot
        self.smiles = smiles
        self.policy = policy  # None selects the exact legacy carry-forward for comparisons.
        self.allow_deterministic = allow_deterministic
        self.contracts = tuple(contracts)
        if sessions is None:
            sessions = spot.index.get_level_values(0).unique().sort_values()
        self.sessions = pd.DatetimeIndex(sessions)
        if self.sessions.hasnans or self.sessions.has_duplicates or not self.sessions.is_monotonic_increasing:
            raise ValueError("Smile sessions must be valid, unique and chronological")
        self.quotes = None
        self.quote_groups = {}
        if policy is not None and quotes is not None and not quotes.empty:
            self.quotes = quotes.loc[quotes.actual_underlying_ticker.isin(self.contracts)] if self.contracts else quotes
            self.quote_groups = self.quotes.groupby(["actual_underlying_ticker", "date"]).indices

    def price(self, day, contract):
        try:
            return float(self.spot.at[(day, contract), "settlement"])
        except (KeyError, TypeError, ValueError):
            return np.nan

    def quote_rows(self, day, contract):
        indices = self.quote_groups.get((contract, day))
        return self.quotes.iloc[indices] if indices is not None else None

    @staticmethod
    def listed_expiry(today, rows):
        if rows is None:
            return None
        expiry = rows.loc[rows.expiration > today, "expiration"].min()
        return expiry if pd.notna(expiry) else None

    def observed_atm(self, day, contract, expiration):
        entry = self.smiles.get(contract, {}).get(day)
        smile, expiry = live_smile(entry, day, expiration)
        price = self.price(day, contract)
        if not 0 < price < np.inf:
            return None, None, None
        if smile is not None:
            level, location = atm_iv(price, smile)
            if level is not None:
                return level, location, expiry
        rows = self.quote_rows(day, contract)
        if expiry is None:
            expiry = expiration if expiration is not None else self.listed_expiry(day, rows)
        level, location = self.quoted_atm(day, price, expiry, rows)
        return level, location, expiry

    def quoted_atm(self, today, price, expiry, rows):
        if rows is None or expiry is None or expiry <= today:
            return None, None
        # The bid/ask mid can supply a level when the calibration settlement is missing.
        rows = rows.loc[(rows.date == today) & (rows.expiration == expiry)
                        & np.isclose(rows.underlying_settlement, price, rtol=1e-6, atol=1e-8)
                        & (abs(rows.strike / price - 1) <= ATM_MAX_WIDTH)]
        if rows.empty:
            return None, None
        rows = filter_option_quotes(rows, max_relative_spread=.20)
        time = (expiry - today).days
        mids = rows.assign(settlement_price=(rows.option_bid + rows.option_ask) / 2,
                           time_to_expiry_days=time)
        nodes = smile_nodes(filter_smile_quotes(mids), time=time / 365, skip_invalid=True)
        if nodes.empty:
            return None, None
        return atm_iv(price, {"K": nodes.index, "IV": nodes.values})

    def proxy_shift(self, today, source, contract, expiration, proxy):
        proxy_today, location, proxy_expiry = self.observed_atm(today, proxy, None)
        if proxy_today is None or proxy_expiry is None or expiration is None:
            return None, dict(proxy=proxy, proxy_obs=0)
        proxy_source, _, _ = self.observed_atm(source, proxy, proxy_expiry)
        if proxy_source is None:
            return None, dict(proxy=proxy, proxy_obs=0)
        # Fit only consecutive paired session changes ending strictly before today.
        end = self.sessions.searchsorted(today)
        days = self.sessions[max(0, end - PROXY_WINDOW - 1):end]
        levels = [[self.observed_atm(day, ticker, expiry)[0] for ticker, expiry in
                   ((contract, expiration), (proxy, proxy_expiry))] for day in days]
        changes = pd.DataFrame(levels, columns=["target", "proxy"], dtype=float).diff().dropna()
        diagnostics = dict(proxy=proxy, proxy_obs=len(changes), atm_location=location)
        if len(changes) < PROXY_MIN_OBS or (changes.var() <= 1e-16).any():
            return None, diagnostics
        fit = linregress(changes["proxy"], changes["target"])
        diagnostics.update(proxy_r2=float(fit.rvalue**2), proxy_beta=float(fit.slope))
        if (not np.isfinite([fit.slope, fit.rvalue]).all() or fit.rvalue**2 < PROXY_MIN_R2
                or not 0 < fit.slope <= PROXY_MAX_BETA):
            return None, diagnostics
        # Anchor to the last observed target smile, so consecutive gaps never compound estimates.
        return float(fit.slope * (proxy_today - proxy_source)), diagnostics

    def resolve(self, today, contract, active):
        if not active:
            return SmileDecision(1.0, {"K": [1.0], "IV": [0.0]}, "inactive", "no_remaining_fixings")
        today = pd.Timestamp(today)
        price = self.price(today, contract)
        if not 0 < price < np.inf:
            return SmileDecision(price, None, "degraded", "invalid_future")
        history = self.smiles.get(contract, {})
        if self.policy is None and today in history:
            return SmileDecision(price, history[today], "current", "legacy", today, 0)
        smile, expiry = live_smile(history.get(today), today, allow_deterministic=self.allow_deterministic)
        if self.policy is not None and smile is not None:
            quality = "limited_strike_support" if len(smile["K"]) == 1 else "market"
            return SmileDecision(price, smile, "current", quality, today, 0, expiry)

        prior = sorted((day for day in history if day < today), reverse=True)
        if not prior:
            return SmileDecision(price, None, "degraded", "no_prior_smile")
        now = self.sessions.searchsorted(today, side="right")

        def age(day):
            return int(now - self.sessions.searchsorted(day, side="right"))

        if self.policy is None:
            day = prior[0]
            smile = history[day]
            carried = {"K": [k * (price / self.price(day, contract)) for k in smile["K"]], "IV": smile["IV"]}
            return SmileDecision(price, carried, "carried", "legacy_unbounded", day, age(day))

        rows = self.quote_rows(today, contract)
        expiry = self.listed_expiry(today, rows)
        reason = "no_compatible_live_smile"
        for day in prior:
            sessions = age(day)
            if sessions > self.policy.max_adjusted_sessions:
                if day == prior[0]:
                    reason = "shape_too_stale"
                return SmileDecision(price, None, "degraded", reason, prior[0], age(prior[0]), expiry)
            smile, source_expiry = live_smile(history[day], today, expiry)
            old_price = self.price(day, contract)
            if smile is None or not 0 < old_price < np.inf:
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                strikes = np.asarray(smile["K"], dtype=float) * (price / old_price)
            vols = np.asarray(smile["IV"], dtype=float)
            carried = {"K": strikes, "IV": vols}
            if not valid_smile(carried):
                reason = "invalid_carried_smile"
                continue
            if sessions <= self.policy.max_carry_sessions:
                return SmileDecision(price, carried, "carried", "bounded_stale_shape", day, sessions, source_expiry)
            break
        else:
            return SmileDecision(price, None, "degraded", reason, prior[0], age(prior[0]), expiry)

        def adjusted(shift):
            candidate = {"K": strikes, "IV": vols + shift}
            return candidate if valid_smile(candidate) else None

        old_atm, _ = atm_iv(old_price, smile)
        current_atm, location = self.quoted_atm(today, price, source_expiry, rows)
        if current_atm is not None and old_atm is None:
            old_atm, _ = self.quoted_atm(day, old_price, source_expiry, self.quote_rows(day, contract))
        reason = "missing_reliable_atm"
        if current_atm is not None:
            reason = "missing_source_atm"
            if old_atm is not None:
                shift = current_atm - old_atm
                updated = adjusted(shift)
                if updated is not None:
                    return SmileDecision(price, updated, "atm_updated", "market_anchored",
                                         day, sessions, source_expiry, location, shift)
                reason = "invalid_atm_shift"
        diagnostics = {}
        if self.policy.use_proxy:
            for proxy in self.contracts:
                if proxy == contract:
                    continue
                shift, diagnostics = self.proxy_shift(today, day, contract, source_expiry, proxy)
                updated = adjusted(shift) if shift is not None else None
                if updated is not None:
                    return SmileDecision(price, updated, "proxy_updated", "regression_anchored",
                                         day, sessions, source_expiry, atm_shift=shift, **diagnostics)
                reason = "insufficient_proxy_support" if shift is None else "invalid_proxy_shift"
        return SmileDecision(price, None, "degraded", reason, day, sessions, source_expiry, **diagnostics)


def market_inputs(today, contract, active, spot, smiles, *, resolver=None):
    """Return the price and smile for a leg, or explicitly reject unsupported inputs."""
    resolver = SmileResolver(spot, smiles) if resolver is None else resolver
    return resolver.resolve(today, contract, active).market()


def collar_markets(today, contracts, active, spot, smiles, settings):
    """Share one decision per leg across put/call pricing and sensitivity bumps."""
    resolver = settings.get("smile_resolver")
    # Standalone pricing also accepts deterministic, manually supplied inputs.
    resolver = SmileResolver(spot, smiles, allow_deterministic=True) if resolver is None else resolver
    resolved = settings.get("smile_decisions", {})
    for contract, needed in zip(contracts, active):
        key = today, contract
        if key not in resolved:
            resolved[key] = resolver.resolve(today, contract, needed)
    decisions = [resolved[today, contract] for contract in contracts]
    unsupported = [f"{c}: {d.quality}" for c, d in zip(contracts, decisions) if d.smile is None]
    if unsupported:
        raise UnsupportedSmile(f"{today:%Y-%m-%d}: " + "; ".join(unsupported))
    return tuple(decision.market() for decision in decisions)

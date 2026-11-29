from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from backtest.run_backtest import run_backtest
from backtest.run_backtest_leg_hedging import run_backtest_leg_hedging
from models.estimate_rho import estimate_rho
from models.extract_smile import extract_smile
from plot_smiles import plot_smiles
from preprocessing.build_calendar import build_calendar
from preprocessing.market_data import prepare_market_data
from preprocessing.sofr import prepare_sofr
from pricing.calculate_collar_strike import calculate_collar_strike
from pricing.calculate_collar_strike_mm import calculate_collar_strike_mm
from reporting.backtest_report import save_backtest_report

DATA_DIR = Path(__file__).resolve().parent
SOFR_FILE = DATA_DIR / "data" / "SOFR.csv"
if not (DATA_DIR / "unpivoted_bid_offer_train_clean.parquet").is_file():
    if (DATA_DIR.parent / "unpivoted_bid_offer_train_clean.parquet").is_file():
        DATA_DIR = DATA_DIR.parent
EMISSION_DATE = pd.Timestamp("2020-01-06")
CONTRACTS = ("COJ21", "COK21")
CALL_STRIKE = 78
# "net_vega": previous hedge; "put_call": separate April put/call hedges.
HEDGING = "put_call"


def main(data_dir=DATA_DIR, output_dir=Path("output/backtest"), hedging=HEDGING):
    if hedging not in ("net_vega", "put_call"):
        raise ValueError("Hedging must be 'net_vega' or 'put_call'")
    # 1. Prepare market data and calendar
    quotes, spot = prepare_market_data(data_dir, EMISSION_DATE, CONTRACTS, all_options=True)
    rho = estimate_rho(EMISSION_DATE, spot, CONTRACTS)
    _, future, time_steps = build_calendar(EMISSION_DATE, CONTRACTS)

    # 2. Extract daily smiles
    smiles = extract_smile(quotes.loc[quotes["actual_underlying_ticker"].isin(CONTRACTS)])

    # 3. Calculate the collar put strike
    collar_strike = calculate_collar_strike(
        spot.at[(EMISSION_DATE, CONTRACTS[0]), "settlement"],
        spot.at[(EMISSION_DATE, CONTRACTS[1]), "settlement"],
        smiles, EMISSION_DATE, CONTRACTS, future, time_steps, CALL_STRIKE,
        n_paths=100_000, correlation=rho, seed=42,
    )
    collar_strike_mm = calculate_collar_strike_mm(
        spot.at[(EMISSION_DATE, CONTRACTS[0]), "settlement"],
        spot.at[(EMISSION_DATE, CONTRACTS[1]), "settlement"],
        smiles, EMISSION_DATE, CONTRACTS, future, time_steps, CALL_STRIKE,
        correlation=rho,
    )

    # 4. Display results
    print("Number of time steps:", len(time_steps))
    print("Futures correlation at issue:", rho)
    print("Collar put strike (Monte Carlo):", collar_strike)
    print("Collar put strike (moment matching):", collar_strike_mm)
    daily_smiles = {}
    for contract in CONTRACTS:
        daily_smiles[contract] = smiles[contract][EMISSION_DATE]
    # 5. Tutte le sedute dall'emissione all'ultimo fixing, inclusi.
    last_fixing = future["date"].max()
    market_dates = spot.index.get_level_values("date").unique().sort_values()
    dates = market_dates[(market_dates >= EMISSION_DATE) & (market_dates <= last_fixing)]
    sofr = prepare_sofr(SOFR_FILE, dates)
    arguments = {"Kp": collar_strike_mm, "Kc": CALL_STRIKE, "contracts": CONTRACTS}
    print("Hedging strategy:", hedging)
    # Both strategies use the same unfiltered execution and settlement data.
    market_quotes = pd.read_parquet(
        data_dir / "unpivoted_bid_offer_train_clean.parquet",
        columns=["date", "option_ticker", "settlement_price", "option_bid", "option_ask"],
    )
    market_quotes["date"] = pd.to_datetime(market_quotes["date"])
    if hedging == "put_call":
        backtest = run_backtest_leg_hedging(
            dates, arguments, spot, smiles, quotes, sofr=sofr,
            payment_date=last_fixing, market_quotes=market_quotes,
        )
    else:
        backtest = run_backtest(
            dates, arguments, spot, smiles, sofr=sofr,
            payment_date=last_fixing, method="mm", quotes=quotes, market_quotes=market_quotes,
        )
    # Controllo sui dati reali: monitora che strike e pricing MM siano coerenti all'apertura.
    initial_value_usd = 1_000_000 * backtest["collar_value_per_barrel"].iloc[0]
    if not abs(initial_value_usd) < 0.01:
        raise ValueError(f"Il collar MM non parte a costo zero: {initial_value_usd:.6f} USD")
    # 6. Media dei P&L giornalieri al quadrato, inclusi i costi di apertura.
    hedged_score = backtest["hedged_pnl"].pow(2).mean(skipna=False)
    unhedged_score = backtest["collar_pnl"].pow(2).mean(skipna=False)
    print(f"Sedute: {len(backtest)} (dal {dates[0]:%d/%m/%Y} al {dates[-1]:%d/%m/%Y})")
    print(f"Punteggio con copertura e interessi SOFR: {hedged_score:,.2f} USD²")
    print(f"Punteggio senza copertura: {unhedged_score:,.2f} USD²")
    save_backtest_report(backtest, output_dir)

    plot_smiles(daily_smiles, EMISSION_DATE)
    plt.show()
    return backtest


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("output/backtest"))
    parser.add_argument("--hedging", choices=("net_vega", "put_call"), default=HEDGING)
    args = parser.parse_args()
    main(args.data_dir, args.output_dir, args.hedging)

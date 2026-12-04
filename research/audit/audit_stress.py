
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
from experiments.benchmark_robustness.operational_stress import SCENARIOS, build, metrics
from experiments.benchmark_robustness.operational import run_pchip

SCENARIOS = (*SCENARIOS, replace(SCENARIOS[-2], name="long_blackout_futures_cap_25"),
             replace(SCENARIOS[3], name="loss_100_futures_cap_25"))
SEEDS = (73, 147, 211, 331, 487, 613, 733, 877, 1019, 1223, 1481, 1667)
OUTPUT = Path("audit_stress.json")

def run(scenario, seed):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args, kwargs, caps, start, roll = build(scenario, seed)
    if caps:
        clean = run_pchip(*args, **kwargs)
        slots = ("put", "call", "may_put", "may_call")
        wanted = {}
        for day in clean.index[:9]:
            wanted[day] = {clean.at[day, f"target_{s}_ticker"]: abs(clean.at[day, f"target_{s}_quantity"] or 0)
                           for s in slots}
        for day, ticker in caps:
            idx = clean.index.get_loc(day)
            prior = wanted[clean.index[idx-1]].get(ticker, 0) if idx else 0
            caps[day, ticker] = max(0, int((1-scenario.lost)*wanted[day].get(ticker, 0)) -
                                        int((1-scenario.lost)*prior))
    depth = None
    if scenario.name.endswith("futures_cap_25"):
        depth = {(day, ticker): 25 for day in args[0] for ticker in args[1]["contracts"]}
    results = {}
    for mode in ("normal", "emergency"):
        tape = run_pchip(*args, **kwargs, mode=mode, order_capacity=caps, future_capacity=depth)
        stats = metrics(tape)
        stats["max_requested_front"] = int((tape.target_front - tape.front.shift(fill_value=0)).abs().max())
        stats["max_voluntary_front"] = int(tape.target_front.abs().max())
        stats["total_pnl"] = float(tape.hedged_pnl.sum())
        stats["front_points"] = int(tape.front.ne(0).sum())
        stats["normalized_mse"] = float(tape.hedged_pnl.iloc[1:].pow(2).mean())
        results[mode] = stats
        if mode == "normal" and scenario.name == "ordinary":
            reference = tape
        if mode == "emergency" and scenario.name == "ordinary":
            cols = ["hedged_pnl", "futures_positions", "target_front", "target_second"]
            cols += [c for c in tape if c.startswith(("held_", "target_")) and c.endswith(("_ticker", "_quantity"))]
            results["identical"] = bool(tape[cols].equals(reference[cols]))
    return results

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(run, scenario, seed): (scenario.name, seed) for seed in SEEDS for scenario in SCENARIOS}
        data = {}
        for job in as_completed(jobs):
            name, seed = jobs[job]
            try:
                value = job.result()
            except Exception as exc:
                value = {"error": repr(exc)}
            group = data.setdefault(name, {})
            group[str(seed)] = value
            OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
            print(name, seed, len(group), value.get("error", ""), flush=True)


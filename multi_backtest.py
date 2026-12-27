#!/usr/bin/env python3
"""
Backtest the Order Flow Scalper on gold and Nasdaq using real tick data.

Data:
  HistData.com free ASCII tick data (bid/ask quotes), November 2026.
  XAUUSD = spot gold. NSXUSD = Nasdaq 100 cash index.
  Ticks are converted to 1-second OHLC bars. The tick rule classifies each
  quote change as buy/sell, and tick count is used as volume because the
  HistData files have no trade volume. This is a footprint proxy, not exchange
  trade-by-trade data.

Instruments and costs:
  XAUUSD / XAUUSDm: point 0.001, contract 100 oz, Exness Standard spread
                    240 points ($0.24), Raw Spread $3.50/lot/side.
  US100 / USTECm:   point 0.01, contract 1, Exness Standard spread 90 points
                    ($0.90), Raw Spread $0.3125/lot/side.
  NQ futures proxy: point 0.25, $5 per tick (contract multiplier 20), 1-2 tick
                    spread, $2.50/lot/side commission. Prices come from the
                    Nasdaq 100 cash index because free NQ futures ticks are not
                    available here.

The strategy rules are unchanged: 4-tick stop, 6/10/16-tick targets, 50/30/20
exits, breakeven, delta reversal, session filter, and daily risk limits.

Run:
  python3 multi_backtest.py
  python3 multi_backtest.py --instrument XAUUSD US100
  python3 multi_backtest.py --reuse-signals
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import zipfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import backtest as bt

config = bt.config
RESULT_DIR = "backtest_results"
DATA_DIR = "backtest_data"


INSTRUMENTS = {
    "XAUUSD": {
        "name": "Gold (XAUUSD / XAUUSDm)",
        "tick_zips": [os.path.join(DATA_DIR, "XAUUSD_T202610.zip"),
                      os.path.join(DATA_DIR, "XAUUSD_T202611.zip")],
        "period_key": "202610_202611",
        "data_source": "HistData.com XAUUSD tick quotes, Oct 1 - Nov 13, 2026",
        "tick_size": 0.001,
        "digits": 3,
        "contract_size": 100.0,
        "is_crypto": False,
        "default_start": "2026-10-01",
        "default_end": "2026-11-13",
        "scenarios": [
            {"name": "Exness Standard: 240 pt spread, $0 fee", "spread_points": 240.0,
             "commission_per_lot_side": 0.0, "kind": "broker"},
            {"name": "Exness Raw: 0 spread, $3.50/lot/side", "spread_points": 0.0,
             "commission_per_lot_side": 3.5, "kind": "broker"},
            {"name": "Low-cost probe: 1 pt spread, $0 fee", "spread_points": 1.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
            {"name": "Frictionless probe: 0 spread, $0 fee", "spread_points": 0.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
        ],
    },
    "US100": {
        "name": "US100 / Nasdaq 100 CFD (USTECm)",
        "tick_zips": [os.path.join(DATA_DIR, "NSXUSD_T202610.zip"),
                      os.path.join(DATA_DIR, "NSXUSD_T202611.zip")],
        "period_key": "202610_202611",
        "data_source": "HistData.com NSXUSD (Nasdaq 100) tick quotes, Oct 1 - Nov 13, 2026",
        "tick_size": 0.01,
        "digits": 2,
        "contract_size": 1.0,
        "is_crypto": False,
        "default_start": "2026-10-01",
        "default_end": "2026-11-13",
        "scenarios": [
            {"name": "Exness Standard: 90 pt spread, $0 fee", "spread_points": 90.0,
             "commission_per_lot_side": 0.0, "kind": "broker"},
            {"name": "Exness Raw: 0 spread, $0.3125/lot/side", "spread_points": 0.0,
             "commission_per_lot_side": 0.3125, "kind": "broker"},
            {"name": "Low-cost probe: 1 pt spread, $0 fee", "spread_points": 1.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
            {"name": "Frictionless probe: 0 spread, $0 fee", "spread_points": 0.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
        ],
    },
    "NQ": {
        "name": "NQ futures proxy (0.25 tick, $5/tick)",
        "tick_zips": [os.path.join(DATA_DIR, "NSXUSD_T202610.zip"),
                      os.path.join(DATA_DIR, "NSXUSD_T202611.zip")],
        "period_key": "202610_202611",
        "data_source": "HistData.com NSXUSD (Nasdaq 100 cash index) tick quotes, Oct 1 - Nov 13, 2026; NQ futures costs applied",
        "tick_size": 0.25,
        "digits": 2,
        "contract_size": 20.0,
        "is_crypto": False,
        "default_start": "2026-10-01",
        "default_end": "2026-11-13",
        "scenarios": [
            {"name": "NQ futures: 1 tick spread + $2.50/side", "spread_points": 1.0,
             "commission_per_lot_side": 2.5, "kind": "broker"},
            {"name": "NQ futures: 2 tick spread + $2.50/side", "spread_points": 2.0,
             "commission_per_lot_side": 2.5, "kind": "broker"},
            {"name": "Low-cost probe: 1 tick spread, $0 fee", "spread_points": 1.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
            {"name": "Frictionless probe: 0 spread, $0 fee", "spread_points": 0.0,
             "commission_per_lot_side": 0.0, "kind": "probe"},
        ],
    },
}


def safe_name(text: str) -> str:
    out = "".join(ch if ch.isalnum() else "_" for ch in text.lower())
    return "_".join(part for part in out.split("_") if part)


def seconds_cache_path(key: str, period_key: str, tick_size: float, digits: int) -> str:
    return os.path.join(
        DATA_DIR, f"tick1s_{key}_{period_key}_tick{tick_size:g}_d{digits}.pkl"
    )


def candidate_cache_path(key: str, start: str, end: str, profile_refresh: int,
                         include_iceberg: bool) -> str:
    return os.path.join(
        DATA_DIR,
        f"candidates_{key}_{start}_{end}_pr{profile_refresh}_ice{int(include_iceberg)}_"
        f"st{config.STOP_TICKS}_tp{config.TP1_TICKS}-{config.TP2_TICKS}-{config.TP3_TICKS}_"
        f"crypto{int(config.IS_CRYPTO)}_px{config.PROXIMITY_TICKS}_im{config.IMBALANCE_RATIO}.pkl",
    )


def tick_zip_csv(zip_path: str) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
    if not names:
        raise ValueError(f"No CSV in {zip_path}")
    return names[0]


def parse_tick_file(zip_path: str, tick_size: float, digits: int) -> pd.DataFrame:
    """Convert one HistData tick zip into 1-second mid-price bars."""
    print(f"  Reading ticks from {zip_path} ...")
    csv_name = tick_zip_csv(zip_path)
    with zipfile.ZipFile(zip_path) as zf, zf.open(csv_name) as fh:
        df = pd.read_csv(
            fh,
            header=None,
            names=["ts", "bid", "ask", "volume"],
            usecols=[0, 1, 2],
            dtype={"ts": str, "bid": np.float64, "ask": np.float64},
        )
    print(f"    {len(df):,} ticks")

    raw_ts = df["ts"].astype(str)
    base = pd.to_datetime(raw_ts.str.slice(0, 15), format="%Y%m%d %H%M%S", errors="raise")
    ms = raw_ts.str.slice(15, 18).astype("int32").to_numpy()
    dt_ny = base + pd.to_timedelta(ms, unit="ms")
    dt_utc = pd.DatetimeIndex(dt_ny).tz_localize(
        "America/New_York", ambiguous=True, nonexistent="shift_forward"
    ).tz_convert("UTC")
    ts_ns = bt.ns_array(dt_utc)
    sec = ts_ns // 1_000_000_000

    bid = df["bid"].to_numpy(dtype=np.float64)
    ask = df["ask"].to_numpy(dtype=np.float64)
    mid = (bid + ask) * 0.5
    dm = np.diff(mid, prepend=mid[0])
    da = np.diff(ask, prepend=ask[0])
    db = np.diff(bid, prepend=bid[0])
    direction = np.sign(dm)
    flat = direction == 0
    direction[flat & (da > 0)] = 1.0
    direction[flat & (db < 0)] = -1.0
    # Forward-fill unchanged quotes with the last direction.
    nz = direction != 0
    if nz.any():
        last_idx = np.where(nz, np.arange(len(direction)), 0)
        np.maximum.accumulate(last_idx, out=last_idx)
        direction = direction[last_idx]
    direction[direction == 0] = 1.0
    side_buy = direction > 0
    side_sell = direction < 0

    del df, raw_ts, base, dt_ny, dt_utc, ts_ns, bid, ask, dm, da, db, direction, nz

    agg = pd.DataFrame({"sec": sec, "mid": mid, "buy": side_buy, "sell": side_sell})
    g = agg.groupby("sec", sort=True)
    out = pd.DataFrame({
        "open": g["mid"].first(),
        "high": g["mid"].max(),
        "low": g["mid"].min(),
        "close": g["mid"].last(),
        "volume": g.size().astype(np.float64),
        "buy_vol": g["buy"].sum().astype(np.float64),
        "sell_vol": g["sell"].sum().astype(np.float64),
    })
    out = out.reset_index()
    secs = out.pop("sec").to_numpy(dtype=np.int64)
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].round(digits)
    out.insert(0, "time", pd.to_datetime(secs * 1_000_000_000, utc=True).to_numpy())
    out["minute"] = out["time"].dt.floor("min")
    out = out.sort_values("time", kind="mergesort").reset_index(drop=True)
    print(f"    {len(out):,} 1-second bars, {out['time'].iloc[0]} -> {out['time'].iloc[-1]}")
    return out


def load_tick_seconds(zip_paths: list[str], key: str, period_key: str,
                      tick_size: float, digits: int,
                      rebuild: bool = False) -> pd.DataFrame:
    """Convert one or more HistData tick zips to 1-second mid-price bars."""
    cache = seconds_cache_path(key, period_key, tick_size, digits)
    if not rebuild and os.path.exists(cache) and os.path.getsize(cache) > 1_000_000:
        print(f"Loading cached 1-second bars: {cache}")
        return pd.read_pickle(cache)

    parts = [parse_tick_file(path, tick_size, digits) for path in zip_paths]
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values("time", kind="mergesort").drop_duplicates("time")
    out = out.reset_index(drop=True)
    print(f"  Combined: {len(out):,} 1-second bars, {out['minute'].nunique():,} minutes, "
          f"{out['time'].iloc[0]} -> {out['time'].iloc[-1]}")

    os.makedirs(DATA_DIR, exist_ok=True)
    out.to_pickle(cache)
    print(f"  Saved cache: {cache}")
    return out


def run_instrument(key: str, spec: dict, args) -> dict:
    start = args.start or spec["default_start"]
    end = args.end or spec["default_end"]
    tick_size = float(spec["tick_size"])
    digits = int(spec["digits"])
    contract_size = float(spec["contract_size"])
    old_crypto = config.IS_CRYPTO
    config.IS_CRYPTO = bool(spec["is_crypto"])
    try:
        print("\n" + "=" * 108)
        print(f"{spec['name']}  |  tick={tick_size}  contract={contract_size}  "
              f"digits={digits}  session={'24/7' if config.IS_CRYPTO else 'London/NY only'}")
        print("=" * 108)
        s1 = load_tick_seconds(spec["tick_zips"], key, spec["period_key"], tick_size, digits,
                               rebuild=args.rebuild_data)
        m1 = bt.build_m1(s1)
        m1_index = pd.DatetimeIndex(m1.index)
        s1_m1_idx = m1_index.get_indexer(pd.DatetimeIndex(s1["minute"]))
        valid = s1_m1_idx >= 0
        if not valid.all():
            s1 = s1.loc[valid].reset_index(drop=True)
            s1_m1_idx = s1_m1_idx[valid]

        fp_bars = bt.build_footprint_bars(s1, m1, s1_m1_idx, tick_size, digits)
        k = bt.precompute_key_arrays(m1)
        cache = candidate_cache_path(key, start, end, args.profile_refresh_min, not args.no_iceberg)
        if args.reuse_signals and os.path.exists(cache):
            print(f"Loading cached signals: {cache}")
            with open(cache, "rb") as fh:
                candidates = pickle.load(fh)
        else:
            print("Generating signals ...")
            candidates = bt.generate_candidates(
                s1=s1, m1=m1, fp_bars=fp_bars, s1_m1_idx=s1_m1_idx, k=k,
                tick_size=tick_size, start_date=start, end_date=end,
                profile_refresh_min=args.profile_refresh_min,
                include_iceberg=not args.no_iceberg,
            )
            os.makedirs(DATA_DIR, exist_ok=True)
            with open(cache, "wb") as fh:
                pickle.dump(candidates, fh)
            print(f"Saved {len(candidates)} candidate signals -> {cache}")

        print(f"Candidate signals: {len(candidates)}")
        if candidates:
            counts = {}
            for c in candidates:
                counts[c["signal_type"]] = counts.get(c["signal_type"], 0) + 1
            print("Signal types: " + ", ".join(f"{n}={v}" for n, v in sorted(counts.items())))

        result = {
            "instrument": key,
            "name": spec["name"],
            "data_files": spec["tick_zips"],
            "data_source": spec["data_source"],
            "start_utc": start,
            "end_utc": end,
            "tick_size": tick_size,
            "digits": digits,
            "contract_size": contract_size,
            "is_crypto": bool(spec["is_crypto"]),
            "tick_value_per_lot": tick_size * contract_size,
            "stop_risk_per_lot": config.STOP_TICKS * tick_size * contract_size,
            "candidate_signals": len(candidates),
            "signal_counts": {},
            "scenarios": [],
        }
        if candidates:
            counts = {}
            for c in candidates:
                counts[c["signal_type"]] = counts.get(c["signal_type"], 0) + 1
            result["signal_counts"] = counts

        print(f"{'Scenario':<46} {'Trades':>6} {'Rejected':>8} {'Win%':>7} "
              f"{'PF':>7} {'Exp R':>8} {'Total R':>9} {'MaxDD R':>9}")
        print("-" * 108)
        for sc in spec["scenarios"]:
            summary, trades = bt.simulate_scenario(
                candidates=candidates, m1=m1, s1=s1, s1_m1_idx=s1_m1_idx, k=k,
                spread_points=sc["spread_points"],
                commission_per_lot_side=sc["commission_per_lot_side"],
                tick_size=tick_size,
                contract_size=contract_size,
                stops_level_points=0.0,
                digits=digits,
            )
            summary["name"] = sc["name"]
            summary["kind"] = sc["kind"]
            summary["spread_points"] = sc["spread_points"]
            summary["commission_per_lot_side"] = sc["commission_per_lot_side"]
            result["scenarios"].append(summary)
            print(
                f"{sc['name']:<46} {summary['trades']:>6} "
                f"{summary['rejected_invalid_stops']:>8} "
                f"{bt.fmt_pct(summary['win_rate']):>7} "
                f"{bt.fmt_num(summary['profit_factor']):>7} "
                f"{bt.fmt_num(summary['expectancy_R']):>8} "
                f"{bt.fmt_num(summary['total_R']):>9} "
                f"{bt.fmt_num(summary['max_drawdown_R']):>9}"
            )
            trade_path = os.path.join(
                RESULT_DIR, f"multi_trades_{key}_{safe_name(sc['name'])}.csv"
            )
            pd.DataFrame(trades).to_csv(trade_path, index=False)
        return result
    finally:
        config.IS_CRYPTO = old_crypto


def main():
    parser = argparse.ArgumentParser(description="Backtest Order Flow Scalper on gold and Nasdaq tick data")
    parser.add_argument("--instrument", nargs="+", default=["XAUUSD", "US100", "NQ"],
                        choices=list(INSTRUMENTS), help="Instruments to test")
    parser.add_argument("--start", default=None, help="First UTC date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Last UTC date (YYYY-MM-DD, inclusive)")
    parser.add_argument("--profile-refresh-min", type=int, default=1)
    parser.add_argument("--no-iceberg", action="store_true")
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)
    results = []
    for key in args.instrument:
        results.append(run_instrument(key, INSTRUMENTS[key], args))

    out = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "data_note": (
                "HistData.com bid/ask tick quotes converted to 1-second mid-price bars. "
                "Direction is inferred with the tick rule; tick count is volume. "
                "This is a footprint proxy, not exchange trade data. Sessions use "
                "America/New_York and the non-crypto filter (London/NY only). DOM is "
                "unavailable, so maximum confluence is 4/5. NQ uses Nasdaq 100 cash "
                "index ticks with NQ futures tick/cost specs."
            ),
            "rule_note": "Same rules as backtest.py: 4-tick stop, 6/10/16 targets, 50/30/20 exits, breakeven, delta reversal, daily risk limits.",
            "profile_refresh_min": args.profile_refresh_min,
            "include_iceberg": not args.no_iceberg,
        },
        "instruments": results,
    }
    path = os.path.join(RESULT_DIR, "multi_summary.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

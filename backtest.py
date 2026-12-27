#!/usr/bin/env python3
"""
Backtest the Order Flow Scalper signal/execution logic on real 1-second BTC data.

Data source:
  Binance public spot klines (BTCUSDT), 1-second bars, monthly zip from
  https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1s/
  The file has real volume and taker-buy volume per second. We use each second's
  close as its trade price. This is a 1-second footprint proxy, not true tick by
  tick MT5 data.

What is simulated:
  - The project's own detector code (FootprintBuilder, DeltaEngine, SignalDetector
    including LDP, session filter, loss-prevention filters, confluence >= 3/5
    without DOM).
  - Fixed SL/TP ticks from config.py, 50/30/20 software exits, breakeven after TP1,
    delta-reversal exit after TP2, daily risk reset, 3% daily loss limit and
    3-consecutive-loss limit.
  - Entry at the next 1-second open, no look-ahead.
  - Constant spread and commission per lot per side. Stops that sit inside the
    spread are rejected, as MT5 rejects invalid stops.
  - Conservative within-second ordering: SL is checked before TP if both touch
    in the same 1-second bar.

Run:
  python3 backtest.py
  python3 backtest.py --start 2026-11-02 --end 2026-11-05
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import pathlib
import sys
import types
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Load the project modules through a temporary package so this script works
# directly from the project folder without installing the package.
_ROOT = pathlib.Path(__file__).resolve().parent
_PKG = "_ofs_backtest_runtime"
if _PKG not in sys.modules:
    _p = types.ModuleType(_PKG)
    _p.__path__ = [str(_ROOT)]
    _p.__package__ = _PKG
    sys.modules[_PKG] = _p

config = importlib.import_module(f"{_PKG}.config")
FootprintBar = importlib.import_module(f"{_PKG}.footprint").FootprintBar
FootprintLevel = importlib.import_module(f"{_PKG}.footprint").FootprintLevel
FootprintBuilder = importlib.import_module(f"{_PKG}.footprint").FootprintBuilder
DeltaEngine = importlib.import_module(f"{_PKG}.delta").DeltaEngine
KeyLevels = importlib.import_module(f"{_PKG}.key_levels").KeyLevels
VolumeProfile = importlib.import_module(f"{_PKG}.volume_profile").VolumeProfile
SignalDetector = importlib.import_module(f"{_PKG}.signals").SignalDetector
RiskManager = importlib.import_module(f"{_PKG}.risk_manager").RiskManager
SessionManager = importlib.import_module(f"{_PKG}.session_config").SessionManager

DATA_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1s/BTCUSDT-1s-2026-11.zip"
DATA_PATH = "backtest_data/BTCUSDT-1s-2026-11.zip"
RESULT_DIR = "backtest_results"

SCENARIOS = [
    {
        "name": "Exness Standard: 64 pt spread, $0 fee",
        "spread_points": 64.0,
        "commission_per_lot_side": 0.0,
        "kind": "broker",
    },
    {
        "name": "Exness Standard: 640 pt spread, $0 fee",
        "spread_points": 640.0,
        "commission_per_lot_side": 0.0,
        "kind": "broker",
    },
    {
        "name": "Exness Raw: 0 pt spread, $2/lot/side",
        "spread_points": 0.0,
        "commission_per_lot_side": 2.0,
        "kind": "broker",
    },
    {
        "name": "Low-cost probe: 1 pt spread, $0 fee",
        "spread_points": 1.0,
        "commission_per_lot_side": 0.0,
        "kind": "probe",
    },
    {
        "name": "Frictionless probe: 0 spread, $0 fee",
        "spread_points": 0.0,
        "commission_per_lot_side": 0.0,
        "kind": "probe",
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading / preparation
# ─────────────────────────────────────────────────────────────────────────────
def ensure_data(path: str, url: str = DATA_URL) -> None:
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print(f"Downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def load_seconds(zip_path: str) -> pd.DataFrame:
    cols = [
        "open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.read_csv(
        zip_path,
        header=None,
        names=cols,
        usecols=["open_time", "open", "high", "low", "close", "volume", "taker_buy_base"],
        dtype={
            "open_time": "int64", "open": "float64", "high": "float64",
            "low": "float64", "close": "float64", "volume": "float64",
            "taker_buy_base": "float64",
        },
    )
    first_ts = int(df["open_time"].iloc[0])
    unit = "ns" if first_ts > 10**17 else ("us" if first_ts > 10**14 else "ms")
    times = pd.to_datetime(df["open_time"], unit=unit, utc=True)
    taker = df["taker_buy_base"].fillna(0.0).clip(lower=0.0).to_numpy()
    volume = df["volume"].fillna(0.0).clip(lower=0.0).to_numpy()
    out = pd.DataFrame({
        "time": times.to_numpy(),
        "open": df["open"].to_numpy(),
        "high": df["high"].to_numpy(),
        "low": df["low"].to_numpy(),
        "close": df["close"].to_numpy(),
        "volume": volume,
        "buy_vol": taker,
        "sell_vol": np.maximum(volume - taker, 0.0),
    })
    out = out.sort_values("time", kind="mergesort").reset_index(drop=True)
    out["minute"] = out["time"].dt.floor("min")
    return out


def build_m1(s1: pd.DataFrame) -> pd.DataFrame:
    g = s1.groupby("minute", sort=True)
    m1 = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
        "buy_vol": g["buy_vol"].sum(),
        "sell_vol": g["sell_vol"].sum(),
    })
    m1.index = pd.DatetimeIndex(m1.index, tz="UTC")
    m1.index.name = "datetime"
    m1["delta"] = m1["buy_vol"] - m1["sell_vol"]
    return m1


def ns_array(values) -> np.ndarray:
    """Return UTC epoch nanoseconds. Pandas 3 may store datetimes in microseconds."""
    idx = pd.DatetimeIndex(values)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.to_numpy(dtype="datetime64[ns]").astype("int64")


def build_footprint_bars(
    s1: pd.DataFrame,
    m1: pd.DataFrame,
    s1_m1_idx: np.ndarray,
    tick_size: float,
    digits: int,
) -> List[FootprintBar]:
    """Build one FootprintBar per M1 bar from 1-second closes and volumes."""
    minute_index = s1_m1_idx
    vol = s1["volume"].to_numpy()
    mask = (vol > 0) & (minute_index >= 0)
    if not mask.any():
        return []
    trade_idx = np.flatnonzero(mask)
    p_int = np.rint(s1["close"].to_numpy()[trade_idx] / tick_size).astype(np.int64)
    buy = s1["buy_vol"].to_numpy()[trade_idx]
    sell = s1["sell_vol"].to_numpy()[trade_idx]
    m_idx = minute_index[trade_idx]

    agg = pd.DataFrame({"m": m_idx, "p": p_int, "buy": buy, "sell": sell})
    grouped = agg.groupby(["m", "p"], sort=False)[["buy", "sell"]].sum()
    # Convert to nested dict for fast per-minute iteration.
    by_minute: Dict[int, List[tuple]] = {}
    for (mi, pi), row in grouped.iterrows():
        by_minute.setdefault(int(mi), []).append((int(pi), float(row["buy"]), float(row["sell"])))

    m1_open = m1["open"].to_numpy()
    m1_high = m1["high"].to_numpy()
    m1_low = m1["low"].to_numpy()
    m1_close = m1["close"].to_numpy()
    m1_buy = m1["buy_vol"].to_numpy()
    m1_sell = m1["sell_vol"].to_numpy()
    m1_times = m1.index

    bars: List[FootprintBar] = []
    for i in range(len(m1)):
        levels = {}
        for pi, b, s in by_minute.get(i, []):
            price = round(pi * tick_size, digits)
            levels[price] = FootprintLevel(price=price, bid_vol=s, ask_vol=b)
        bars.append(FootprintBar(
            bar_time=m1_times[i],
            bar_open=float(m1_open[i]),
            bar_high=float(m1_high[i]),
            bar_low=float(m1_low[i]),
            bar_close=float(m1_close[i]),
            levels=levels,
            total_buy_vol=float(m1_buy[i]),
            total_sell_vol=float(m1_sell[i]),
        ))
    return bars


# ─────────────────────────────────────────────────────────────────────────────
# Key levels precomputation
# ─────────────────────────────────────────────────────────────────────────────
def profile_from_hist(hist: Dict[int, float], tick_size: float) -> Optional[VolumeProfile]:
    if not hist:
        return None
    keys = np.fromiter(hist.keys(), dtype=np.int64)
    vols = np.fromiter(hist.values(), dtype=np.float64)
    order = np.argsort(keys)
    keys = keys[order]
    vols = vols[order]
    prices = keys.astype(np.float64) * tick_size
    total = float(vols.sum())
    if total <= 0:
        return None
    vpoc_idx = int(np.argmax(vols))
    target = total * config.VALUE_AREA_PCT
    acc = float(vols[vpoc_idx])
    up = vpoc_idx
    lo = vpoc_idx
    n = len(vols)
    while acc < target:
        above = float(vols[up + 1]) if up + 1 < n else 0.0
        below = float(vols[lo - 1]) if lo > 0 else 0.0
        if above <= 0 and below <= 0:
            break
        if above >= below:
            up += 1
            acc += above
        else:
            lo -= 1
            acc += below
    return VolumeProfile(
        profile_df=pd.DataFrame(),
        vpoc=float(prices[vpoc_idx]),
        vah=float(prices[up]),
        val=float(prices[lo]),
        hvn_levels=[],
        lvn_levels=[],
        total_volume=total,
    )


def precompute_key_arrays(m1: pd.DataFrame) -> dict:
    times = m1.index
    t_ns = ns_array(times)
    day_ns = ns_array(times.normalize())
    minutes_from_day = (t_ns - day_ns) // 60_000_000_000

    # Daily aggregates (previous day H/L/C and overnight H/L).
    day_series = pd.Series(times.normalize(), index=range(len(times)))
    day_groups: Dict[pd.Timestamp, np.ndarray] = {
        pd.Timestamp(d): np.asarray(idx)
        for d, idx in day_series.groupby(day_series).groups.items()
    }
    daily = {}
    for d, idx in day_groups.items():
        idx = np.asarray(idx, dtype=int)
        daily[d] = {
            "high": float(m1["high"].to_numpy()[idx].max()),
            "low": float(m1["low"].to_numpy()[idx].min()),
            "close": float(m1["close"].to_numpy()[idx][-1]),
        }

    prev_high = np.zeros(len(m1))
    prev_low = np.zeros(len(m1))
    prev_close = np.zeros(len(m1))
    overnight_high = np.zeros(len(m1))
    overnight_low = np.zeros(len(m1))
    or_high = np.zeros(len(m1))
    or_low = np.zeros(len(m1))

    highs = m1["high"].to_numpy()
    lows = m1["low"].to_numpy()
    day_series_arr = day_series.to_numpy()

    for d, idx in day_groups.items():
        idx = np.asarray(idx, dtype=int)
        prev_d = pd.Timestamp(d) - pd.Timedelta(days=1)
        if prev_d in daily:
            prev_high[idx] = daily[prev_d]["high"]
            prev_low[idx] = daily[prev_d]["low"]
            prev_close[idx] = daily[prev_d]["close"]

        # Overnight: previous calendar day 21:00 UTC to current day 00:00 UTC.
        start_ns = int(pd.Timestamp(prev_d).value) + 21 * 3600 * 10**9
        end_ns = int(pd.Timestamp(d).value)
        mask = (t_ns >= start_ns) & (t_ns < end_ns)
        if mask.any():
            overnight_high[idx] = float(highs[mask].max())
            overnight_low[idx] = float(lows[mask].min())

        mins = minutes_from_day[idx]
        day_highs = highs[idx]
        day_lows = lows[idx]
        cum_high = np.maximum.accumulate(day_highs)
        cum_low = np.minimum.accumulate(day_lows)
        first15 = mins < 15
        first15_high = float(day_highs[first15].max()) if first15.any() else float(cum_high[-1])
        first15_low = float(day_lows[first15].min()) if first15.any() else float(cum_low[-1])
        or_high[idx] = np.where(mins < 15, cum_high, first15_high)
        or_low[idx] = np.where(mins < 15, cum_low, first15_low)

    # Weekly and monthly anchored VWAPs from M1 bars.
    tp = (m1["high"].to_numpy() + m1["low"].to_numpy() + m1["close"].to_numpy()) / 3.0
    vol = m1["volume"].to_numpy()
    pv = tp * vol
    weekday = times.day_of_week.to_numpy()
    week_start_ns = day_ns - weekday.astype(np.int64) * 86_400 * 10**9
    month_key = times.year.to_numpy() * 100 + times.month.to_numpy()

    pv_s = pd.Series(pv)
    vol_s = pd.Series(vol)
    week_cum_pv = pv_s.groupby(week_start_ns).cumsum().to_numpy()
    week_cum_vol = vol_s.groupby(week_start_ns).cumsum().to_numpy()
    month_cum_pv = pv_s.groupby(month_key).cumsum().to_numpy()
    month_cum_vol = vol_s.groupby(month_key).cumsum().to_numpy()
    weekly_vwap = np.divide(week_cum_pv, week_cum_vol, out=np.zeros_like(week_cum_pv), where=week_cum_vol > 0)
    monthly_vwap = np.divide(month_cum_pv, month_cum_vol, out=np.zeros_like(month_cum_pv), where=month_cum_vol > 0)

    return {
        "times": times,
        "t_ns": t_ns,
        "day_series": day_series_arr,
        "prev_high": prev_high,
        "prev_low": prev_low,
        "prev_close": prev_close,
        "overnight_high": overnight_high,
        "overnight_low": overnight_low,
        "or_high": or_high,
        "or_low": or_low,
        "weekly_vwap": weekly_vwap,
        "monthly_vwap": monthly_vwap,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Candidate signal generation (uses project detectors)
# ─────────────────────────────────────────────────────────────────────────────
def candidate_cache_path(start: str, end: str, profile_refresh: int, include_iceberg: bool) -> str:
    key = (
        f"{start}_{end}_pr{profile_refresh}_ice{int(include_iceberg)}_"
        f"st{config.STOP_TICKS}_tp{config.TP1_TICKS}-{config.TP2_TICKS}-{config.TP3_TICKS}_"
        f"crypto{int(config.IS_CRYPTO)}_px{config.PROXIMITY_TICKS}_im{config.IMBALANCE_RATIO}"
    )
    return os.path.join("backtest_data", f"candidates_{key}.pkl")


def generate_candidates(
    s1: pd.DataFrame,
    m1: pd.DataFrame,
    fp_bars: List[FootprintBar],
    s1_m1_idx: np.ndarray,
    k: dict,
    tick_size: float,
    start_date: Optional[str],
    end_date: Optional[str],
    profile_refresh_min: int = 1,
    include_iceberg: bool = True,
) -> List[dict]:
    n = len(m1)
    times = k["times"]
    t_ns = k["t_ns"]
    day_arr = k["day_series"]
    if start_date:
        start_ns = int(pd.Timestamp(start_date, tz="UTC").value)
    else:
        first_day = pd.Timestamp(day_arr[0])
        start_ns = int((first_day + pd.Timedelta(days=1)).value)
    end_ns = int(pd.Timestamp(end_date, tz="UTC").value) + 86_400 * 10**9 if end_date else None

    proximity = config.PROXIMITY_TICKS * tick_size
    vp_tolerance = 20 * tick_size

    fp_builder = FootprintBuilder(tick_size=tick_size)
    delta_engine = DeltaEngine()
    detector = SignalDetector(
        footprint_builder=fp_builder,
        delta_engine=delta_engine,
        tick_size=tick_size,
    )

    s1_time_ns = ns_array(s1["time"])
    s1_len = len(s1)
    first_s1_of_m1 = np.searchsorted(s1_m1_idx, np.arange(n), side="left")

    # Profile is built from each M1 bar's typical price (bounded N).
    m1_high = m1["high"].to_numpy()
    m1_low = m1["low"].to_numpy()
    m1_close = m1["close"].to_numpy()
    m1_vol = m1["volume"].to_numpy()

    candidates: List[dict] = []
    hist: Dict[int, float] = {}
    last_day = None
    last_profile = None
    last_profile_i = -10**9
    stats = {"evaluated": 0, "near_level": 0, "scanned": 0, "raw_signals": 0, "confluence": 0}

    for i in range(n):
        day = day_arr[i]
        if day != last_day:
            hist = {}
            last_day = day
            last_profile = None
            last_profile_i = -10**9

        typical = (m1_high[i] + m1_low[i] + m1_close[i]) / 3.0
        p_int = int(round(typical / tick_size))
        hist[p_int] = hist.get(p_int, 0.0) + float(m1_vol[i])

        if i < 20:
            continue
        if t_ns[i] + 60_000_000_000 < start_ns:
            continue
        if end_ns is not None and t_ns[i] >= end_ns:
            break

        if last_profile is None or (i - last_profile_i) >= profile_refresh_min:
            last_profile = profile_from_hist(hist, tick_size)
            last_profile_i = i
        if last_profile is None:
            continue

        kl = KeyLevels(
            prev_day_high=float(k["prev_high"][i]),
            prev_day_low=float(k["prev_low"][i]),
            prev_day_close=float(k["prev_close"][i]),
            vpoc=float(last_profile.vpoc),
            vah=float(last_profile.vah),
            val=float(last_profile.val),
            opening_range_high=float(k["or_high"][i]),
            opening_range_low=float(k["or_low"][i]),
            overnight_high=float(k["overnight_high"][i]),
            overnight_low=float(k["overnight_low"][i]),
            weekly_vwap=float(k["weekly_vwap"][i]),
            monthly_vwap=float(k["monthly_vwap"][i]),
        )

        stats["evaluated"] += 1
        current_price = float(m1_close[i])
        if not kl.levels_within(current_price, proximity):
            continue
        stats["near_level"] += 1

        fp_window = fp_bars[i - 19:i + 1]
        if len(fp_window) < 20:
            continue
        delta_engine.compute_from_footprint(fp_window)

        tick_df = None
        if include_iceberg:
            start_i = int(first_s1_of_m1[i - 19])
            end_i = int(first_s1_of_m1[i + 1]) if i + 1 < n else s1_len
            sub = s1.iloc[start_i:end_i]
            if len(sub) == 0:
                continue
            buy = sub["buy_vol"].to_numpy()
            sell = sub["sell_vol"].to_numpy()
            vol_arr = sub["volume"].to_numpy()
            close_arr = sub["close"].to_numpy()
            tick_df = pd.DataFrame({
                "datetime": sub["time"].to_numpy(),
                "last": close_arr,
                "volume_real": vol_arr,
                "bid": close_arr,
                "ask": close_arr,
                "is_buy": (buy >= sell) & (vol_arr > 0),
                "is_sell": (sell > buy) & (vol_arr > 0),
                "buy_vol": buy,
                "sell_vol": sell,
            })
        else:
            # Delta/other detectors do not need tick_df; iceberg is skipped.
            tick_df = pd.DataFrame()

        scan_time = pd.Timestamp(t_ns[i] + 60_000_000_000, unit="ns", tz="UTC").to_pydatetime()
        stats["scanned"] += 1
        signals = detector.scan_all(
            fp_bars=fp_window,
            key_levels=kl,
            current_price=current_price,
            tick_df=tick_df,
            utc_time=scan_time,
        )
        if not signals:
            continue
        stats["raw_signals"] += 1

        for sig in signals:
            score = 0
            if sig.key_level > 0:
                score += 1
            score += 1  # order-flow signal exists
            if any(abs(sig.key_level - lv) <= vp_tolerance for lv in (last_profile.vah, last_profile.val, last_profile.vpoc)):
                score += 1
            if delta_engine.is_delta_supporting(sig.direction):
                score += 1
            # DOM confirmation is unavailable in historical data; max score 4/5.
            if score >= 3:
                stats["confluence"] += 1
                candidates.append({
                    "m1_idx": int(i),
                    "close_ns": int(t_ns[i] + 60_000_000_000),
                    "direction": sig.direction,
                    "signal_type": sig.signal_type.value,
                    "confidence": float(sig.confidence),
                    "key_level": float(sig.key_level),
                    "confluences": int(score),
                })
                break  # live scanner also takes only signals[0] (best)

    print("Diagnostics:", stats)
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# Execution simulator
# ─────────────────────────────────────────────────────────────────────────────
def plus_minutes_ns(t_ns: np.ndarray, minutes: int) -> np.ndarray:
    return t_ns + int(minutes) * 60_000_000_000


def simulate_scenario(
    candidates: List[dict],
    m1: pd.DataFrame,
    s1: pd.DataFrame,
    s1_m1_idx: np.ndarray,
    k: dict,
    spread_points: float,
    commission_per_lot_side: float,
    tick_size: float = 0.01,
    contract_size: float = 1.0,
    stops_level_points: float = 0.0,
    digits: int = 2,
    verbose: bool = False,
) -> dict:
    if not candidates:
        return empty_summary(0, 0, 0), []

    m1_t = k["times"]
    s1_time_ns = ns_array(s1["time"])
    s1_open = s1["open"].to_numpy()
    s1_high = s1["high"].to_numpy()
    s1_low = s1["low"].to_numpy()
    s1_close = s1["close"].to_numpy()
    n_s1 = len(s1)

    # Delta-reversal state at each M1 close (same logic as DeltaEngine).
    delta = m1["delta"].to_numpy()
    rev_long = np.zeros(len(m1), dtype=bool)
    rev_short = np.zeros(len(m1), dtype=bool)
    if len(m1) >= 2:
        rev_long[1:] = (delta[1:] < 0) & (delta[:-1] < 0)
        rev_short[1:] = (delta[1:] > 0) & (delta[:-1] > 0)

    half = spread_points * tick_size / 2.0
    spread_price = spread_points * tick_size
    stop_dist = config.STOP_TICKS * tick_size
    tick_value_per_lot = tick_size * contract_size
    risk_value_per_lot = config.STOP_TICKS * tick_value_per_lot
    commission_R_side = (
        commission_per_lot_side / risk_value_per_lot if risk_value_per_lot > 0 else 0.0
    )
    stops_dist = stops_level_points * tick_size

    risk = RiskManager()
    # 1R = 1 unit of account; the 3% daily limit becomes 3R.
    risk.reset_day(100.0)

    trades: List[dict] = []
    rejected_invalid_stops = 0
    skipped_risk = 0
    last_exit_ns = 0
    open_until_ns = 0

    for ev in candidates:
        close_ns = int(ev["close_ns"])
        if close_ns < open_until_ns:
            continue
        close_dt = datetime.fromtimestamp(close_ns / 1e9, tz=timezone.utc)
        allowed, _reason = risk.can_trade(close_dt)
        if not allowed:
            skipped_risk += 1
            continue

        entry_idx = int(np.searchsorted(s1_time_ns, close_ns, side="left"))
        if entry_idx >= n_s1:
            break

        direction = ev["direction"]
        is_long = direction == "long"
        mid_open = float(s1_open[entry_idx])
        bid_open = round(mid_open - half, digits)
        ask_open = round(bid_open + spread_price, digits)

        entry_price = ask_open if is_long else bid_open
        price_eps = max(tick_size * 1e-5, 1e-7)
        if is_long:
            sl = round(entry_price - stop_dist, digits)
            tps = [round(entry_price + n * tick_size, digits)
                   for n in (config.TP1_TICKS, config.TP2_TICKS, config.TP3_TICKS)]
            valid_stop = sl < (bid_open - stops_dist - price_eps)
        else:
            sl = round(entry_price + stop_dist, digits)
            tps = [round(entry_price - n * tick_size, digits)
                   for n in (config.TP1_TICKS, config.TP2_TICKS, config.TP3_TICKS)]
            valid_stop = sl > (ask_open + stops_dist + price_eps)

        if not valid_stop:
            rejected_invalid_stops += 1
            if verbose and rejected_invalid_stops <= 5:
                print("  invalid stop example:", direction, "bid", bid_open, "ask", ask_open,
                      "sl", sl, "spread_pts", spread_points)
            continue

        remaining = 1.0
        stage = 0
        current_sl = sl
        realized_R = -commission_R_side  # entry commission on full size
        exit_value = 0.0
        realized_vol = 0.0
        exit_reason = "OPEN"
        exit_ns = None
        breakeven_moved = False
        prev_minute = int(s1_m1_idx[entry_idx])

        j = entry_idx
        while j < n_s1:
            m_idx = int(s1_m1_idx[j])
            if m_idx != prev_minute:
                # A new minute opened. Check delta reversal on the just-closed bar.
                prev_bar = m_idx - 1
                if (
                    stage >= 2
                    and remaining > 1e-9
                    and 0 <= prev_bar < len(rev_long)
                    and ((is_long and rev_long[prev_bar]) or ((not is_long) and rev_short[prev_bar]))
                ):
                    fill = round(float(s1_open[j]) - half, digits) if is_long else round(float(s1_open[j]) + half, digits)
                    sign = 1.0 if is_long else -1.0
                    pnl_r = remaining * sign * (fill - entry_price) / stop_dist - remaining * commission_R_side
                    realized_R += pnl_r
                    exit_value += fill * remaining
                    realized_vol += remaining
                    remaining = 0.0
                    exit_reason = "EMERGENCY(delta reversal)"
                    exit_ns = int(s1_time_ns[j])
                    break
                prev_minute = m_idx

            o = float(s1_open[j])
            h = float(s1_high[j])
            lo = float(s1_low[j])
            if is_long:
                bid_o = round(o - half, digits)
                bid_lo = lo - half
                bid_hi = h - half
                # SL is always checked before TP within the same second.
                if bid_lo <= current_sl + 1e-12:
                    fill = min(current_sl, bid_o) if bid_o < current_sl else current_sl
                    pnl_r = remaining * (fill - entry_price) / stop_dist - remaining * commission_R_side
                    realized_R += pnl_r
                    exit_value += fill * remaining
                    realized_vol += remaining
                    remaining = 0.0
                    exit_reason = "BREAKEVEN" if breakeven_moved and abs(current_sl - entry_price) < 1e-9 else "SL"
                    exit_ns = int(s1_time_ns[j])
                    break
                while stage < 3 and remaining > 1e-9 and bid_hi >= tps[stage] - 1e-12:
                    frac = (config.TP_SPLIT[stage] if stage < 2 else remaining)
                    fill = tps[stage]
                    pnl_r = frac * (fill - entry_price) / stop_dist - frac * commission_R_side
                    realized_R += pnl_r
                    exit_value += fill * frac
                    realized_vol += frac
                    remaining -= frac
                    stage += 1
                    if stage == 1:
                        current_sl = entry_price
                        breakeven_moved = True
                    if remaining <= 1e-9:
                        remaining = 0.0
                        exit_reason = "TP3"
                        exit_ns = int(s1_time_ns[j])
                        break
            else:
                ask_o = round(o + half, digits)
                ask_hi = h + half
                ask_lo = lo + half
                if ask_hi >= current_sl - 1e-12:
                    fill = max(current_sl, ask_o) if ask_o > current_sl else current_sl
                    pnl_r = remaining * (entry_price - fill) / stop_dist - remaining * commission_R_side
                    realized_R += pnl_r
                    exit_value += fill * remaining
                    realized_vol += remaining
                    remaining = 0.0
                    exit_reason = "BREAKEVEN" if breakeven_moved and abs(current_sl - entry_price) < 1e-9 else "SL"
                    exit_ns = int(s1_time_ns[j])
                    break
                while stage < 3 and remaining > 1e-9 and ask_lo <= tps[stage] + 1e-12:
                    frac = (config.TP_SPLIT[stage] if stage < 2 else remaining)
                    fill = tps[stage]
                    pnl_r = frac * (entry_price - fill) / stop_dist - frac * commission_R_side
                    realized_R += pnl_r
                    exit_value += fill * frac
                    realized_vol += frac
                    remaining -= frac
                    stage += 1
                    if stage == 1:
                        current_sl = entry_price
                        breakeven_moved = True
                    if remaining <= 1e-9:
                        remaining = 0.0
                        exit_reason = "TP3"
                        exit_ns = int(s1_time_ns[j])
                        break

            if remaining <= 1e-9:
                break
            j += 1

        if remaining > 1e-9:
            # End of data: close at the last available close.
            j = min(j, n_s1 - 1)
            close_price = round(float(s1_close[j]) - half, digits) if is_long else round(float(s1_close[j]) + half, digits)
            sign = 1.0 if is_long else -1.0
            realized_R += remaining * sign * (close_price - entry_price) / stop_dist - remaining * commission_R_side
            exit_value += close_price * remaining
            realized_vol += remaining
            remaining = 0.0
            exit_reason = "END"
            exit_ns = int(s1_time_ns[j])

        if exit_ns is None:
            exit_ns = int(s1_time_ns[min(j, n_s1 - 1)])
        exit_dt = datetime.fromtimestamp(exit_ns / 1e9, tz=timezone.utc)
        avg_exit = exit_value / realized_vol if realized_vol > 0 else entry_price
        risk.record_trade(realized_R, 1.0, current_time=exit_dt)
        trades.append({
            "entry_time": close_dt.isoformat(),
            "exit_time": exit_dt.isoformat(),
            "direction": direction,
            "signal_type": ev["signal_type"],
            "confidence": round(ev["confidence"], 4),
            "key_level": ev["key_level"],
            "confluences": ev["confluences"],
            "entry_price": entry_price,
            "stop_loss": sl,
            "tp1": tps[0],
            "tp2": tps[1],
            "tp3": tps[2],
            "avg_exit": avg_exit,
            "r_multiple": realized_R,
            "exit_reason": exit_reason,
            "spread_points": spread_points,
            "commission_per_lot_side": commission_per_lot_side,
        })
        open_until_ns = exit_ns
        last_exit_ns = exit_ns

    summary = summarize(trades, len(candidates), rejected_invalid_stops, skipped_risk)
    summary["scenario"] = {
        "spread_points": spread_points,
        "commission_per_lot_side": commission_per_lot_side,
    }
    return summary, trades


def empty_summary(candidates_count: int, rejected: int, skipped_risk: int) -> dict:
    return {
        "candidate_signals": candidates_count,
        "trades": 0,
        "rejected_invalid_stops": rejected,
        "skipped_by_risk": skipped_risk,
        "wins": 0,
        "losses": 0,
        "win_rate": None,
        "profit_factor": None,
        "expectancy_R": None,
        "total_R": 0.0,
        "gross_profit_R": 0.0,
        "gross_loss_R": 0.0,
        "avg_win_R": None,
        "avg_loss_R": None,
        "max_drawdown_R": 0.0,
    }


def summarize(trades: List[dict], candidates_count: int, rejected: int, skipped_risk: int) -> dict:
    if not trades:
        return empty_summary(candidates_count, rejected, skipped_risk)
    r = np.array([t["r_multiple"] for t in trades], dtype=float)
    wins = r[r > 0]
    losses = r[r <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (math.inf if gross_profit > 0 else 0.0)
    equity = np.cumsum(r)
    running_peak = np.maximum.accumulate(np.concatenate(([0.0], equity)))[1:]
    drawdown = running_peak - equity
    return {
        "candidate_signals": candidates_count,
        "trades": len(trades),
        "rejected_invalid_stops": rejected,
        "skipped_by_risk": skipped_risk,
        "wins": int(len(wins)),
        "losses": int(len(losses)),
        "win_rate": float(len(wins) / len(trades)),
        "profit_factor": float(profit_factor) if math.isfinite(profit_factor) else "inf",
        "expectancy_R": float(r.mean()),
        "total_R": float(r.sum()),
        "gross_profit_R": gross_profit,
        "gross_loss_R": gross_loss,
        "avg_win_R": float(wins.mean()) if len(wins) else None,
        "avg_loss_R": float(losses.mean()) if len(losses) else None,
        "max_drawdown_R": float(drawdown.max()),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def fmt_pct(value):
    return "n/a" if value is None else f"{value * 100:.1f}%"


def fmt_num(value, digits=2):
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    if not math.isfinite(value):
        return "inf"
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description="Backtest Order Flow Scalper on real 1s BTC data")
    parser.add_argument("--data", default=DATA_PATH)
    parser.add_argument("--url", default=DATA_URL)
    parser.add_argument("--start", default=None, help="First trading date in UTC (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Last trading date in UTC (YYYY-MM-DD, inclusive)")
    parser.add_argument("--profile-refresh-min", type=int, default=5)
    parser.add_argument("--no-iceberg", action="store_true")
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--tick-size", type=float, default=0.01)
    parser.add_argument("--contract-size", type=float, default=1.0)
    parser.add_argument("--digits", type=int, default=2)
    parser.add_argument("--stops-level-points", type=float, default=0.0)
    args = parser.parse_args()

    ensure_data(args.data, args.url)
    if args.start is None:
        args.start = "2026-11-02"
    if args.end is None:
        args.end = "2026-11-30"

    print(f"Loading {args.data} ...")
    s1 = load_seconds(args.data)
    m1 = build_m1(s1)
    print(f"Loaded {len(s1):,} 1-second bars, {len(m1):,} 1-minute bars, "
          f"{m1.index[0]} -> {m1.index[-1]}")

    # Map every 1-second bar to its M1 row.
    m1_index = pd.DatetimeIndex(m1.index)
    s1_m1_idx = m1_index.get_indexer(pd.DatetimeIndex(s1["minute"]))
    valid = s1_m1_idx >= 0
    if not valid.all():
        s1 = s1.loc[valid].reset_index(drop=True)
        s1_m1_idx = s1_m1_idx[valid]

    print("Building 1-second footprint proxy ...")
    fp_bars = build_footprint_bars(s1, m1, s1_m1_idx, args.tick_size, args.digits)
    k = precompute_key_arrays(m1)

    cache_path = candidate_cache_path(
        args.start, args.end, args.profile_refresh_min, not args.no_iceberg
    )
    if args.reuse_signals and os.path.exists(cache_path):
        print(f"Loading cached signals: {cache_path}")
        with open(cache_path, "rb") as fh:
            candidates = pickle.load(fh)
    else:
        print("Generating signals (this is the slow part) ...")
        candidates = generate_candidates(
            s1=s1, m1=m1, fp_bars=fp_bars, s1_m1_idx=s1_m1_idx, k=k,
            tick_size=args.tick_size, start_date=args.start, end_date=args.end,
            profile_refresh_min=args.profile_refresh_min,
            include_iceberg=not args.no_iceberg,
        )
        os.makedirs("backtest_data", exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(candidates, fh)
        print(f"Saved {len(candidates)} candidate signals -> {cache_path}")

    print(f"Candidate signals: {len(candidates)}")
    if candidates:
        counts = {}
        for c in candidates:
            counts[c["signal_type"]] = counts.get(c["signal_type"], 0) + 1
        print("Signal types:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))

    os.makedirs(RESULT_DIR, exist_ok=True)
    all_results = {
        "meta": {
            "data_file": args.data,
            "data_source": args.url,
            "data_note": "Binance BTCUSDT 1-second klines; 1s close used as trade price. "
                         "This is a 1-second footprint proxy, not true MT5 tick data.",
            "start_utc": args.start,
            "end_utc": args.end,
            "tick_size": args.tick_size,
            "contract_size": args.contract_size,
            "stop_ticks": config.STOP_TICKS,
            "tp_ticks": [config.TP1_TICKS, config.TP2_TICKS, config.TP3_TICKS],
            "tp_split": config.TP_SPLIT,
            "session_timezone": config.SESSION_TIMEZONE,
            "is_crypto": config.IS_CRYPTO,
            "profile_refresh_min": args.profile_refresh_min,
            "note": "Signals are evaluated at each M1 close; entries fill at the next 1-second open. "
                    "DOM confirmation is unavailable, so max confluence is 4/5.",
        },
        "scenarios": [],
    }

    print("\n" + "=" * 108)
    print("BACKTEST RESULTS (after spread and commission, in R units; 1R = initial stop risk)")
    print("=" * 108)
    header = (f"{'Scenario':<44} {'Trades':>6} {'Rejected':>8} {'Win%':>7} "
              f"{'PF':>7} {'Exp R':>8} {'Total R':>9} {'MaxDD R':>9}")
    print(header)
    print("-" * 108)

    for sc in SCENARIOS:
        summary, trades = simulate_scenario(
            candidates=candidates, m1=m1, s1=s1, s1_m1_idx=s1_m1_idx, k=k,
            spread_points=sc["spread_points"],
            commission_per_lot_side=sc["commission_per_lot_side"],
            tick_size=args.tick_size,
            contract_size=args.contract_size,
            stops_level_points=args.stops_level_points,
            digits=args.digits,
        )
        summary["name"] = sc["name"]
        summary["kind"] = sc["kind"]
        all_results["scenarios"].append(summary)
        print(
            f"{sc['name']:<44} {summary['trades']:>6} {summary['rejected_invalid_stops']:>8} "
            f"{fmt_pct(summary['win_rate']):>7} {fmt_num(summary['profit_factor']):>7} "
            f"{fmt_num(summary['expectancy_R']):>8} {fmt_num(summary['total_R']):>9} "
            f"{fmt_num(summary['max_drawdown_R']):>9}"
        )
        # Save trade-by-trade audit for every scenario.
        safe = "".join(ch if ch.isalnum() else "_" for ch in sc["name"].lower())
        safe = "_".join(part for part in safe.split("_") if part)
        pd.DataFrame(trades).to_csv(os.path.join(RESULT_DIR, f"trades_{safe}.csv"), index=False)

    print("=" * 108)
    with open(os.path.join(RESULT_DIR, "summary.json"), "w") as fh:
        json.dump(all_results, fh, indent=2, default=str)
    print(f"Saved {os.path.join(RESULT_DIR, 'summary.json')} and per-scenario trade CSVs.")


if __name__ == "__main__":
    main()

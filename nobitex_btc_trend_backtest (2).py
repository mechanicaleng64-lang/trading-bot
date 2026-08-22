"""Fetch Nobitex OHLC data and backtest the candle-color strategy."""
import os
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_URL = "https://apiv2.nobitex.ir/market/udf/history"
TIMEFRAME_MAP = {
    "1m": ("1", 60), "5m": ("5", 300), "15m": ("15", 900),
    "30m": ("30", 1800), "1h": ("60", 3600), "3h": ("180", 10800),
    "4h": ("240", 14400), "6h": ("360", 21600),
    "12h": ("720", 43200), "1d": ("D", 86400),
}


def safe_name(value):
    """Return a filename component that is safe on common filesystems."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "output"


def get_user_inputs():
    allowed = ", ".join(TIMEFRAME_MAP)
    symbol = input("Symbol [BTCUSDT]: ").strip().upper() or "BTCUSDT"
    timeframe = input("Timeframe (1m, 5m, 15m, 30m, 1h, 3h, 4h, 6h, 12h, 1d) [15m]: ").strip().lower() or "15m"
    count_text = input("Candle count [500]: ").strip() or "500"
    if not re.fullmatch(r"[A-Z0-9]+", symbol):
        raise ValueError("Symbol must contain only letters and digits.")
    if timeframe not in TIMEFRAME_MAP:
        raise ValueError("Unsupported timeframe. Choose one of: " + allowed)
    try:
        count = int(count_text)
    except ValueError:
        raise ValueError("Candle count must be an integer.")
    if count < 1 or count > 10000:
        raise ValueError("Candle count must be between 1 and 10000.")
    return symbol, timeframe, count


def _parse_udf(data):
    if not isinstance(data, dict):
        raise ValueError("Nobitex returned a non-object response.")
    if data.get("s") == "error":
        raise RuntimeError("Nobitex API error: %s" % data.get("errmsg", "unknown error"))
    if data.get("s") == "no_data":
        return []
    names = ("t", "o", "h", "l", "c", "v")
    arrays = [data.get(name) for name in names]
    if any(array is None for array in arrays):
        raise ValueError("Nobitex response is missing one or more OHLCV arrays.")
    lengths = [len(array) for array in arrays]
    if len(set(lengths)) != 1:
        raise ValueError("UDF arrays have unequal lengths: %s" % lengths)
    records = []
    for values in zip(*arrays):
        timestamp = float(values[0])
        if timestamp > 100000000000:  # tolerate millisecond UDF timestamps
            timestamp /= 1000.0
        record = [pd.to_datetime(timestamp, unit="s", utc=True)]
        try:
            record.extend(float(value) for value in values[1:])
        except (TypeError, ValueError):
            continue
        if all(np.isfinite(value) for value in record[1:]):
            records.append(record)
    return records


def fetch_ohlc(symbol, timeframe, count, session=None):
    """Fetch requested candles directly into a UTC-indexed DataFrame."""
    resolution, seconds = TIMEFRAME_MAP[timeframe]
    session = session or requests.Session()
    end = int(time.time())
    start = end - seconds * max(count * 2, 500)
    records = []
    seen_ranges = set()
    for page in range(1, 101):
        params = {"symbol": symbol, "resolution": resolution, "from": start,
                  "to": end, "page": page}
        try:
            response = session.get(BASE_URL, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError("Could not fetch Nobitex data: %s" % exc)
        batch = _parse_udf(data)
        if not batch:
            break
        records.extend(batch)
        batch_times = [item[0] for item in batch]
        signature = (batch_times[0], batch_times[-1], len(batch))
        if signature in seen_ranges:
            break
        seen_ranges.add(signature)
        if len(records) >= count:
            break
        # Some UDF deployments honor page; moving the range also handles those that do not.
        oldest = min(batch_times)
        end = int(oldest.timestamp()) - 1
        start = end - seconds * max(count * 2, 500)
        if len(batch) < 500 and page > 1:
            break

    if not records:
        raise ValueError("Nobitex returned no candles.")
    frame = pd.DataFrame(records, columns=["timestamp", "open", "high", "low", "close", "volume"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").tail(count)
    frame = frame.reset_index(drop=True)
    if len(frame) < 15:
        raise ValueError("At least 15 candles are required; received %d." % len(frame))
    return frame


def add_indicators(candles):
    out = candles.copy()
    previous_close = out["close"].shift(1)
    true_range = pd.concat([
        out["high"] - out["low"],
        (out["high"] - previous_close).abs(),
        (out["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    out["atr"] = true_range.rolling(14).mean()
    out["ema_fast"] = out["close"].ewm(span=8, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=21, adjust=False).mean()
    return out


def backtest(candles, sl_atr, tp_multiple):
    trades, position = [], None
    for i in range(14, len(candles)):
        row = candles.iloc[i]
        if position is not None:
            if position["side"] == "LONG" and (row.low <= position["sl"] or row.high >= position["tp"]):
                stop = row.low <= position["sl"]
                exit_price = position["sl"] if stop else position["tp"]
                reason = "SL" if stop else "TP"
            elif position is not None and position["side"] == "SHORT" and (row.high >= position["sl"] or row.low <= position["tp"]):
                stop = row.high >= position["sl"]
                exit_price = position["sl"] if stop else position["tp"]
                reason = "SL" if stop else "TP"
            else:
                exit_price = None
            if exit_price is not None:
                pnl = exit_price - position["entry"] if position["side"] == "LONG" else position["entry"] - exit_price
                trades.append(dict(position, exit_timestamp=row.timestamp, exit=float(exit_price),
                                   exit_reason=reason, pnl=float(pnl)))
                position = None
            if position is not None:
                continue
        if i >= len(candles) - 1 or not np.isfinite(row.atr) or row.close == row.open:
            continue
        side = "LONG" if row.close > row.open else "SHORT"
        entry = float(candles.iloc[i + 1].open)
        risk = sl_atr * float(row.atr)
        position = {"entry_timestamp": candles.iloc[i + 1].timestamp, "side": side, "entry": entry,
                    "sl": entry - risk if side == "LONG" else entry + risk,
                    "tp": entry + tp_multiple * risk if side == "LONG" else entry - tp_multiple * risk}
    if position is not None:
        last = candles.iloc[-1]
        pnl = last.close - position["entry"] if position["side"] == "LONG" else position["entry"] - last.close
        trades.append(dict(position, exit_timestamp=last.timestamp, exit=float(last.close),
                           exit_reason="EOD", pnl=float(pnl)))
    return pd.DataFrame(trades)


def forecast(candles):
    last = candles.iloc[-1]
    direction = "UP" if last.close > last.open else "DOWN" if last.close < last.open else "FLAT"
    moves = candles.close.diff().dropna()
    volatility = float(moves.tail(14).std()) if len(moves) > 1 else 0.0
    confidence = min(99.0, max(0.0, 50.0 + abs(last.close - last.open) / volatility * 10 if volatility else 50.0))
    return {"two_candle": direction, "three_candle": direction,
            "confidence": float(confidence), "trend_direction": direction}


def format_trade_results(result):
    if result.empty:
        return pd.DataFrame(columns=["entry_time", "exit_time", "entry_price", "exit_price", "direction", "pnl", "cumulative_pnl", "outcome"])
    out = result.copy()
    out["cumulative_pnl"] = out.pnl.cumsum()
    out["entry_time"], out["exit_time"] = out.entry_timestamp, out.exit_timestamp
    out["entry_price"], out["exit_price"], out["direction"] = out.entry, out.exit, out.side
    out["outcome"] = np.where(out.pnl > 0, "win", "loss")
    return out


def save_plot(candles, result, path, symbol, timeframe):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(candles.timestamp, candles.close, label="Close", color="steelblue", linewidth=1.2)
    for side, color, marker in (("LONG", "seagreen", "^"), ("SHORT", "crimson", "v")):
        subset = result[result.side == side] if not result.empty else result
        axes[0].scatter(subset.entry_timestamp, subset.entry, color=color, marker=marker, s=45, label=side + " entry")
    if not result.empty:
        axes[0].scatter(result.exit_timestamp, result.exit, color="black", marker="x", s=35, label="Exit")
        axes[1].plot(result.exit_timestamp, result.cumulative_pnl, color="darkgreen", marker="o", label="Equity curve")
    axes[0].set_title("%s %s candle strategy" % (symbol, timeframe)); axes[0].set_ylabel("Price")
    axes[1].set_title("Cumulative PnL"); axes[1].set_ylabel("PnL (price units)"); axes[1].axhline(0, color="black", linewidth=.7)
    for axis in axes:
        axis.grid(alpha=.25); axis.legend()
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    try:
        symbol, timeframe, count = get_user_inputs()
        print("Fetching %d %s candles for %s..." % (count, timeframe, symbol))
        candles = add_indicators(fetch_ohlc(symbol, timeframe, count))
        configs = {"A": (0.3, 1.5), "B": (0.5, 1.2)}
        compared = {name: backtest(candles, sl, tp) for name, (sl, tp) in configs.items()}
        chosen = max(compared, key=lambda name: compared[name].pnl.sum() if not compared[name].empty else -np.inf)
        result = format_trade_results(compared[chosen])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        stem = "nobitex_%s_%s_%d_%s" % (safe_name(symbol), safe_name(timeframe), count, stamp)
        csv_path, png_path = "/mnt/data/%s.csv" % stem, "/mnt/data/%s.png" % stem
        result.to_csv(csv_path, index=False, columns=["entry_time", "exit_time", "entry_price", "exit_price", "direction", "pnl", "cumulative_pnl", "outcome"])
        save_plot(candles, result, png_path, symbol, timeframe)
        total = float(result.pnl.sum()) if not result.empty else 0.0
        wins = int((result.pnl > 0).sum()) if not result.empty else 0
        print("Nobitex Trend Backtest")
        print("Forecast: %s" % forecast(candles))
        print("Option A PnL: %.6f (%d trades)" % (compared["A"].pnl.sum(), len(compared["A"])))
        print("Option B PnL: %.6f (%d trades)" % (compared["B"].pnl.sum(), len(compared["B"])))
        print("Selected option: %s" % chosen)
        print("Candles: %d | Trades: %d | Win rate: %.2f%% | Total PnL: %.6f" % (len(candles), len(result), 100.0 * wins / len(result) if len(result) else 0.0, total))
        print("Created: %s" % csv_path); print("Created: %s" % png_path)
    except (ValueError, RuntimeError, requests.RequestException) as exc:
        print("Error: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

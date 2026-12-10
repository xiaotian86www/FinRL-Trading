#!/usr/bin/env python
"""Fetch daily BTC-USDT spot klines from Binance and cache them as CSV.

Binance's /api/v3/klines returns at most 1000 candles per request, so this
script pages with startTime/endTime until the requested window is covered.
Only public market data is used: no API key is required.

Output columns (UTC dates):
    date, open, high, low, close, volume, quote_volume, trades

Example
    D:/miniconda/envs/finrl/python.exe scripts/fetch_btc_usdt.py \
        --start 2017-08-17 --end 2026-12-10
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
MS_PER_DAY = 86_400_000
COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--start", default="2017-08-17", help="first UTC date (inclusive)")
    p.add_argument("--end", default="", help="last UTC date (inclusive); default = today (UTC)")
    p.add_argument("--interval", default="1d", choices=["1d"])
    p.add_argument("--out", type=Path, default=ROOT / "data" / "crypto" / "BTCUSDT_1d.csv")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--retries", type=int, default=4)
    return p.parse_args()


def _get(url: str, params: dict, timeout: float, retries: int) -> list:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                raise ValueError(f"unexpected klines payload: {payload!r:.300}")
            return payload
        except Exception as exc:  # network hiccups: retry with backoff
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"klines request failed after {retries} attempts: {last_error}")


def fetch_klines(symbol: str, start: str, end: str, interval: str, timeout: float, retries: int) -> pd.DataFrame:
    start_ts = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ts = int((pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000) - 1
    if start_ts >= end_ts:
        raise SystemExit(f"start must be before end: {start} >= {end}")

    rows: list[list] = []
    cursor = start_ts
    while cursor <= end_ts:
        batch = _get(
            BINANCE_KLINES,
            {
                "symbol": symbol.upper(),
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ts,
                "limit": 1000,
            },
            timeout,
            retries,
        )
        if not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1][0]) + MS_PER_DAY
        if next_cursor <= cursor:  # defensive: never loop on a stuck cursor
            break
        cursor = next_cursor
        print(f"[fetch] {symbol}: {len(rows)} candles (up to {pd.to_datetime(batch[-1][0], unit='ms', utc=True).date()})")
        if len(batch) < 1000:
            break
        time.sleep(0.25)  # stay well inside the public rate limit

    if not rows:
        raise SystemExit(f"no klines returned for {symbol} {start}..{end}")

    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame = frame[
        ["open_time", "open", "high", "low", "close", "volume", "quote_volume", "trades"]
    ].copy()
    frame["date"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.tz_convert(None).dt.normalize()
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["trades"] = pd.to_numeric(frame["trades"], errors="coerce").astype("int64")
    frame = (
        frame.drop(columns=["open_time"])
        .dropna(subset=["open", "high", "low", "close"])
        .drop_duplicates("date")
        .sort_values("date")
        .reset_index(drop=True)
    )
    frame = frame[["date", "open", "high", "low", "close", "volume", "quote_volume", "trades"]]
    validate(frame)
    return frame


def validate(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise SystemExit("empty kline frame")
    if not frame["date"].is_monotonic_increasing:
        raise SystemExit("dates are not monotonically increasing")
    if frame["date"].duplicated().any():
        raise SystemExit("duplicate dates in kline frame")
    bad = frame[(frame["close"] <= 0) | (frame["high"] < frame["low"])]
    if not bad.empty:
        raise SystemExit(f"invalid OHLC rows: {bad.head(3).to_dict('records')}")
    gaps = frame["date"].diff().dt.days.dropna()
    if (gaps > 3).any():
        # Binance spot has no scheduled closures; a >3 day hole means missing pages.
        holes = frame.loc[gaps[gaps > 3].index, "date"]
        raise SystemExit(f"gaps larger than 3 days at {holes.head(3).dt.date.tolist()}")


def main() -> int:
    args = parse_args()
    end = args.end or pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    frame = fetch_klines(args.symbol, args.start, end, args.interval, args.timeout, args.retries)

    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    frame.to_csv(tmp, index=False, date_format="%Y-%m-%d")
    tmp.replace(out)
    print(
        f"[fetch] saved {len(frame)} rows to {out}: "
        f"{frame['date'].iloc[0].date()} .. {frame['date'].iloc[-1].date()}, "
        f"last close={frame['close'].iloc[-1]:,.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

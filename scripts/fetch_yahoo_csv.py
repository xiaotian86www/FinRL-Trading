#!/usr/bin/env python3
"""Download daily OHLCV data from Yahoo Finance's chart API into CSV files.

Each symbol becomes <SYMBOL>_daily.csv with the header
date,open,high,low,close,volume - the layout that
src/strategies/adaptive_rotation/data_preprocessor.py:load_daily_csv expects.

Usage (from the repo root):
    python scripts/fetch_yahoo_csv.py AAPL MSFT
    python scripts/fetch_yahoo_csv.py AAPL --start 2020-01-01 --end 2024-12-31
    python scripts/fetch_yahoo_csv.py AAPL --out data/fmp_daily --price-column adjclose

The default window (2014-12-31 .. 2026-09-13, as Unix timestamps) is the one this
script used before it was parameterised. Yahoo returns both close and adjclose;
adjclose (split + dividend adjusted) is only used when --price-column adjclose is
given, in which case it is still written under the 'close' header.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
DEFAULT_PERIOD1 = 1420000000  # 2014-12-31
DEFAULT_PERIOD2 = 1790000000  # 2026-09-13


def to_epoch(value: str | None, default: int) -> int:
    if value is None:
        return default
    return int(datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def fetch(symbol: str, period1: int, period2: int, price_column: str, timeout: float):
    query = urllib.parse.quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{query}"
        f"?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true"
    )
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)

    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise RuntimeError(f"Yahoo error: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        return []
    result = results[0]
    quote = result["indicators"]["quote"][0]
    prices = quote["close"]
    if price_column == "adjclose":
        adjusted = (result["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        if adjusted:
            prices = adjusted

    rows = []
    for i, stamp in enumerate(result["timestamp"]):
        close = prices[i]
        if close is None:
            continue
        rows.append(
            [
                time.strftime("%Y-%m-%d", time.gmtime(stamp)),
                quote["open"][i],
                quote["high"][i],
                quote["low"][i],
                close,
                quote["volume"][i],
            ]
        )
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch daily CSVs from Yahoo Finance")
    ap.add_argument("symbols", nargs="+", help="ticker symbols, e.g. AAPL MSFT ^GSPC")
    ap.add_argument("--out", default="data/fmp_daily", help="output directory (created if missing)")
    ap.add_argument("--start", help="inclusive start date, YYYY-MM-DD (default: 2014-12-31)")
    ap.add_argument("--end", help="exclusive end date, YYYY-MM-DD (default: 2026-09-13)")
    ap.add_argument(
        "--price-column",
        default="close",
        choices=("close", "adjclose"),
        help="which close series to write under the 'close' header (default: close)",
    )
    ap.add_argument("--timeout", type=float, default=40.0, help="per-request timeout in seconds")
    args = ap.parse_args(argv)

    period1 = to_epoch(args.start, DEFAULT_PERIOD1)
    period2 = to_epoch(args.end, DEFAULT_PERIOD2)
    if period2 <= period1:
        print("ERROR: --end must be after --start")
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = 0
    for symbol in args.symbols:
        try:
            rows = fetch(symbol, period1, period2, args.price_column, args.timeout)
        except Exception as exc:  # network/API errors are reported per symbol
            print(f"FAIL {symbol} {type(exc).__name__}: {str(exc)[:120]}")
            failed += 1
            continue
        if not rows:
            print(f"EMPTY {symbol}")
            failed += 1
            continue

        target = out_dir / f"{symbol.replace('/', '_')}_daily.csv"
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date", "open", "high", "low", "close", "volume"])
            for date, o, h, low, close, volume in rows:
                writer.writerow([date, o, h, low, close, "" if volume is None else int(volume)])
        print(f"OK {symbol} {len(rows)} {rows[0][0]} {rows[-1][0]} -> {target}")

    print(f"done: {len(args.symbols) - failed}/{len(args.symbols)} symbols written to {out_dir}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

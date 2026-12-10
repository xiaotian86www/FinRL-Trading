#!/usr/bin/env python3
"""Export the price_data table of a SQLite database to per-ticker CSV files.

Each ticker becomes <TICKER>_daily.csv with the header
date,open,high,low,close,volume - the layout that
src/strategies/adaptive_rotation/data_preprocessor.py:load_daily_csv expects.

Usage (from the repo root):
    python scripts/export_db_to_csv.py
    python scripts/export_db_to_csv.py --db data/db/finrl_trading.db --out data/fmp_daily
    python scripts/export_db_to_csv.py --price-column adj_close
    python scripts/export_db_to_csv.py --tickers AAPL MSFT

price_data carries both close (as traded) and adj_close (split/dividend
adjusted). Exactly one of them is exported, always under the 'close' header, so
downstream loaders keep working; --price-column selects which one. The default
(close) preserves the behaviour this script had before it was parameterised.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

FIELDS = ("open", "high", "low", "close", "volume")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export price_data from SQLite to CSV")
    ap.add_argument("--db", default="data/db/finrl_trading.db", help="SQLite database file")
    ap.add_argument("--out", default="data/fmp_daily", help="output directory for <TICKER>_daily.csv")
    ap.add_argument(
        "--price-column",
        default="close",
        choices=("close", "adj_close"),
        help="which price column to export under the 'close' header (default: close)",
    )
    ap.add_argument("--tickers", nargs="+", help="optional subset of tickers to export")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    out_dir = Path(args.out)
    if not db_path.is_file():
        print(f"ERROR: database not found: {db_path}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(db_path))
    try:
        available = [r[0] for r in con.execute("select distinct ticker from price_data order by ticker")]
    except sqlite3.Error as exc:
        print(f"ERROR: cannot read price_data from {db_path}: {exc}", file=sys.stderr)
        return 2

    tickers = available
    if args.tickers:
        wanted = {t.upper() for t in args.tickers}
        tickers = [t for t in available if t.upper() in wanted]
        missing = wanted - {t.upper() for t in tickers}
        if missing:
            print(f"WARNING: not in database: {', '.join(sorted(missing))}", file=sys.stderr)

    columns = ", ".join(("date",) + FIELDS)
    price_col = f"coalesce({args.price_column}, close)"
    query = (
        f"select date, open, high, low, {price_col} as close, volume "
        "from price_data where ticker = ? order by date"
    )

    exported = 0
    rows_total = 0
    for ticker in tickers:
        rows = con.execute(query, (ticker,)).fetchall()
        if not rows:
            continue
        target = out_dir / f"{ticker.replace('/', '_')}_daily.csv"
        with target.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["date"] + list(FIELDS))
            for date, o, h, low, close, volume in rows:
                writer.writerow([date, o, h, low, close, "" if volume is None else int(volume)])
        exported += 1
        rows_total += len(rows)
    con.close()

    print(f"exported {exported} tickers ({rows_total} rows) to {out_dir} "
          f"using {args.price_column} as close")
    return 0 if exported else 1


if __name__ == "__main__":
    sys.exit(main())

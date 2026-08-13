"""Entry point: fetch price data for the tracked tickers and build the ML dataset.

Examples:
    python run_scrape.py                  # fetch/update, then build parquet
    python run_scrape.py --dry-run        # show what would be fetched, no network
    python run_scrape.py --full-refresh   # ignore stored data, re-fetch from scratch
    python run_scrape.py --skip-build     # fetch raw CSVs only
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import yfinance as yf

import build_dataset
import config
import scraper


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", nargs="+", default=config.TICKERS,
                   help=f"Tickers to fetch (default: {' '.join(config.TICKERS)})")
    p.add_argument("--start", default=config.START_DATE,
                   help=f"Start date (default: {config.START_DATE})")
    p.add_argument("--end", default=config.END_DATE,
                   help=f"End date (default: {config.END_DATE or 'today'})")
    p.add_argument("--full-refresh", action="store_true",
                   help="Ignore stored data and re-fetch from scratch")
    p.add_argument("--skip-build", action="store_true",
                   help="Fetch raw CSVs only, do not build the parquet file")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the fetch plan without touching the network")
    p.add_argument("--no-strict", action="store_true",
                   help="Write the parquet file even if validation reports errors")
    return p.parse_args(argv)


def write_log(results: list[dict], validation_passed: bool | None) -> None:
    config.ensure_dirs()
    log = {
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yfinance_version": yf.__version__,
        "start_date": config.START_DATE,
        "interval": config.INTERVAL,
        "validation_passed": validation_passed,
        "tickers": {r["ticker"]: r for r in results},
    }
    config.SCRAPE_LOG_PATH.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Wrote {config.SCRAPE_LOG_PATH}")


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.dry_run:
        plan = scraper.plan_scrape(args.tickers, start=args.start,
                                   force_full=args.full_refresh)
        print("Fetch plan (dry run, no network access):\n")
        for item in plan:
            existing = (f"{item['existing_rows']} rows stored, through {item['existing_last']}"
                        if item["existing_rows"] else "no stored data")
            print(f"  {item['ticker']:<6} {item['mode']:<12} from {item['fetch_from']}"
                  f"   ({existing})")
        print(f"\n{len(plan)} tickers total. Drop --dry-run to fetch for real.")
        return 0

    print(f"Fetching {len(args.tickers)} tickers from {args.start} "
          f"to {args.end or 'today'} (yfinance {yf.__version__})\n")

    results = scraper.scrape_all(args.tickers, start=args.start, end=args.end,
                                 force_full=args.full_refresh)

    validation_passed = None
    if not args.skip_build:
        try:
            build_dataset.build(args.tickers, strict=not args.no_strict)
            validation_passed = True
        except SystemExit:
            validation_passed = False
            write_log(results, validation_passed)
            return 2

    write_log(results, validation_passed)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

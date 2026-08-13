"""Central configuration for the data pipeline."""

from pathlib import Path

# --- Data scope ---
# Mega-caps only, every one of them listed well before START_DATE, so all tickers
# share the same session count and check_coverage stays meaningful. Grouped by GICS
# sector: a single-sector universe would make the cross-sectional features that
# CONTRIBUTING.md suggests nearly useless.
TICKERS = [
    # The original benchmark five
    "AAPL", "MSFT", "GOOGL", "AMZN", "JPM",
    # Information Technology
    "NVDA", "AVGO", "ORCL",
    # Communication Services
    "META", "NFLX", "DIS",
    # Consumer Discretionary
    "TSLA", "HD", "MCD",
    # Consumer Staples
    "PG", "KO", "WMT",
    # Health Care
    "UNH", "JNJ", "LLY",
    # Energy
    "XOM", "CVX",
    # Financials
    "V", "MA",
    # Industrials
    "CAT",
]

START_DATE = "2017-01-01"
END_DATE = None  # None = today
INTERVAL = "1d"

# --- Incremental / drift detection ---
# Number of overlapping sessions to re-fetch, used to detect Yahoo restating history.
OVERLAP_DAYS = 30
# Relative tolerance before treating a price difference as drift.
DRIFT_TOLERANCE = 1e-4

# --- Network ---
REQUEST_DELAY = 1.5  # seconds between tickers, to avoid Yahoo throttling
MAX_RETRIES = 4
RETRY_BACKOFF_BASE = 2  # 2, 4, 8, 16 seconds

# --- Quality gate thresholds ---
# An |log return| above this must be explainable by a stock split.
EXTREME_RETURN_THRESHOLD = 0.25
# Maximum allowed row-count spread between tickers (as a ratio).
COVERAGE_TOLERANCE = 0.02
# Maximum allowed gap between consecutive sessions (calendar days).
MAX_CALENDAR_GAP_DAYS = 5

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
META_DIR = DATA_DIR / "metadata"

PARQUET_PATH = PROCESSED_DIR / "prices.parquet"
SCRAPE_LOG_PATH = META_DIR / "scrape_log.json"

# Required OHLCV columns; these must never contain NaN.
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
ACTION_COLUMNS = ["dividends", "stock_splits"]
RAW_COLUMNS = PRICE_COLUMNS + ACTION_COLUMNS


def ensure_dirs() -> None:
    """Create the data directories if they do not exist."""
    for d in (RAW_DIR, PROCESSED_DIR, META_DIR):
        d.mkdir(parents=True, exist_ok=True)


def raw_path(ticker: str) -> Path:
    return RAW_DIR / f"{ticker}.csv"

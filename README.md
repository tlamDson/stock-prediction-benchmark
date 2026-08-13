# Stock Price Prediction — Dataset & Benchmark

A cleaned daily stock price dataset plus a shared evaluation harness, so several
people can implement their own models and **get comparable results**.

**The task**: predict the 14-session log return of 25 US mega-caps across 10 sectors
(`AAPL`, `MSFT`, `GOOGL`, `AMZN`, `JPM`, `NVDA`, `AVGO`, `ORCL`, `META`, `NFLX`, `DIS`,
`TSLA`, `HD`, `MCD`, `PG`, `KO`, `WMT`, `UNH`, `JNJ`, `LLY`, `XOM`, `CVX`, `V`, `MA`, `CAT`).

| | |
|---|---|
| Data | 60,400 rows (25 tickers × 2,416 sessions), 2017-01-03 to 2026-08-13 |
| Source | Yahoo Finance via `yfinance` |
| Target | `log(adj_close[t+14] / adj_close[t])` |
| Metrics | RMSE · MAE · Directional Accuracy · Spearman IC |

The data is **already committed to the repo** — clone and start training, no scraping needed.

## Getting started

```bash
git clone <repo-url> && cd stock-prediction-benchmark
pip install -r requirements.txt

python task.py                               # inspect the task and the splits
python evaluate.py models/baseline_zero.py   # run a baseline
```

## Adding your model

**1.** Create `models/your_name.py`, subclassing `BaseModel`:

```python
import numpy as np, pandas as pd
from models.base import BaseModel

class MyModel(BaseModel):
    name = "my-model"

    def fit(self, train: pd.DataFrame) -> None:
        # train has every dataset column plus a 'target' column
        ...

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        # return a 1-D array of exactly len(df) values
        ...
```

**2.** Feature engineering is yours — the repo deliberately ships no feature library.
`fit`/`predict` receive raw DataFrames so you are free to build whatever you like.

**3.** Score it:

```bash
python evaluate.py models/your_name.py
```

**4.** Open a Pull Request against the **`develop`** branch (not `main`). Read
[CONTRIBUTING.md](CONTRIBUTING.md) first — especially the branching flow and the
leakage checklist.

## Layout

```
task.py             ★ task definition — DO NOT EDIT
evaluate.py         ★ scoring harness
models/base.py      ★ the interface you implement
models/baseline_*   baselines to compare against
docs/DATA_CARD.md   full dataset documentation and caveats

config.py           scrape configuration
scraper.py          data fetching (idempotent, with drift detection)
validate.py         8 data-quality gates
build_dataset.py    raw -> parquet
run_scrape.py       CLI for updating the data
export_datacard.py  regenerates DATA_CARD.md from the real data
```

## The data

| Column | Meaning |
|---|---|
| `date` `ticker` | Keys |
| `open` `high` `low` `close` `volume` | Base prices — split-adjusted, **not** dividend-adjusted |
| `adj_open` `adj_high` `adj_low` `adj_close` | **Use these** — fully adjusted |
| `adj_factor` `dividends` `stock_splits` | Adjustment factor and corporate actions |

Full details: [docs/DATA_CARD.md](docs/DATA_CARD.md).

## Four easy mistakes

**1. Use `adj_close`, not `close`.** `close` is not dividend-adjusted; the gap reaches
34% over the full period for tickers that pay regular dividends.

**2. Do not edit `task.py`.** Its constants (horizon, gap, split boundaries) are frozen so
that everyone's results are comparable. Changing them breaks that.

**3. The test split is for a single use.** `evaluate.py` scores against validation by
default. If you tune against the test score, the final number stops meaning anything.

**4. Beating the baseline by a lot is a warning sign.** At a 14-day horizon on highly
liquid stocks, losing to `baseline-zero` is a very common outcome. If you win big, look
for data leakage before concluding you have found alpha.

## Updating the data

Not needed for training — the data ships with the repo. If you want to anyway:

```bash
python run_scrape.py --dry-run   # show what would be fetched
python run_scrape.py             # fetch and rebuild the parquet
```

The script is idempotent; repeated runs produce identical results.

⚠️ **Yahoo restates historical prices retroactively.** Re-scraping can return different
historical values than the committed snapshot, which would make your results incomparable
with everyone else's. That is precisely why the data is committed. Only update by team
agreement.

## Tests

```bash
python -m pytest tests/ -v      # 31 tests, no network access
```

## Licence

Source code: [MIT](LICENSE).

The price data belongs to **Yahoo Finance** and is redistributed here for research and
educational purposes only, not for commercial use. For commercial use, obtain the data
from a properly licensed provider.

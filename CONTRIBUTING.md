# Contributing

## Branching flow

```
main                  <- stable, only ever updated by merging develop
└── develop           <- integration branch, ALL pull requests target this
    └── model/your-name
```

**Always open a Pull Request against `develop`.** Never commit or push directly to
`main` or `develop` — even if you have permission to.

`main` is only updated via a PR from `develop`.

Both branches have **branch protection** enabled, so direct pushes are rejected by
GitHub. That is a safety net, not an invitation to find a way around it: the
convention is still to open a PR.

## Rules

**1. Do not edit `task.py`.** It defines the target, the gap, and the train/val/test
boundaries. Those constants are frozen so that everyone's results stay comparable. If you
think one should change, open an issue to discuss it — don't change it inside a model PR.

**2. One model per file.** `evaluate.py` errors out if a file contains more than one
`BaseModel` subclass.

**3. Do not commit to `data/`.** The dataset is fixed. PRs touching `data/` will be
rejected unless they are an agreed data-update PR.

**4. Run `pytest` and `evaluate.py` before opening a PR.** CI must be green to merge.

## Workflow

```bash
# 1. Always branch from develop, not from main
git checkout develop
git pull origin develop
git checkout -b model/your-name

# 2. Write models/your_name.py

# 3. Check your work before pushing
python -m pytest tests/ -q
python evaluate.py models/your_name.py

# 4. Commit and push your branch
git add models/your_name.py
git commit -m "Add <name> model"
git push -u origin model/your-name
```

Then open the PR on GitHub with **base = `develop`** (GitHub usually defaults to `main`,
so remember to change it).

Paste your `evaluate.py` output into the PR description — run against **val**, not test.

Branch naming prefixes: `model/` for a new model, `fix/` for bug fixes, `docs/` for
documentation.

## Leakage checklist

`task.split()` handles the splitting correctly, but the `BaseModel` interface hands you a
raw DataFrame, so you can still leak data inside your own model. Check yourself before
opening a PR:

- [ ] **Scalers and imputers are fitted only in `fit()`**, and `transform` is used in
      `predict()`. Calling `fit_transform` inside `predict()` is leakage.
- [ ] **Rolling features use `.shift(1)` after `.rolling()`.** Without it, the window
      includes the very day being predicted.
- [ ] **The `target` column is not used as a feature.** It is present in the frame passed
      to `predict()` — using it is only cheating yourself.
- [ ] **No global statistics** (dataset-wide mean/std) computed outside the training split.
- [ ] **No tuning against the test score.** Select with val; touch test once, at the end.

A quick self-check: if your model beats `baseline-zero` by more than 10% RMSE, there is
almost certainly leakage. At a 14-day horizon on mega-cap stocks, a few percent is already
a good result.

## Interpreting results

| Metric | Meaning |
|---|---|
| RMSE / MAE | Prediction error. Lower is better |
| Directional Accuracy | Fraction of correct up/down calls. `0.5` = coin flip |
| Spearman IC | Rank correlation between prediction and outcome. `> 0.05` is decent |

Always read these next to the `baseline-zero` row. An RMSE of `0.062` sounds small until
you notice the baseline scores `0.064` — the absolute number says nothing on its own.

**On statistical significance**: the validation split has 5,850 rows but only about
**16 non-overlapping windows per ticker**, and the 25 tickers are correlated with one
another (mean pairwise daily-return correlation 0.34, up to 0.90 for close peers). A few
percent between two models is quite possibly noise. Don't claim model A beats model B on
the strength of a 1% RMSE difference.

## Model ideas

The repo deliberately ships no feature library — that is the interesting part. Some
directions:

- Lagged returns over several windows (1, 5, 10, 20 sessions)
- Moving averages, and price deviation from them
- Rolling volatility, RSI, MACD
- Volume relative to its own moving average
- Cross-sectional features: a ticker's return rank against the other four on the same day
- Calendar features: day of week, month, proximity to earnings dates

On algorithms: start with Ridge/Lasso before reaching for gradient boosting. Deep learning
will almost certainly overfit at this data size.

# FX Realized Volatility Forecasting

[![CI](https://github.com/arvindersingh39/fx-realized-volatility/actions/workflows/ci.yml/badge.svg)](https://github.com/arvindersingh39/fx-realized-volatility/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Forecasting **2-hour realized volatility** of FX pairs from 1-minute OHLC data, using
**HAR-RV** (Corsi, 2009) and **signed-semivariance HAR-RS** (Patton & Sheppard, 2015)
models evaluated with a strict **rolling walk-forward backtest**.

The pipeline covers raw data handling through to model diagnostics. It was applied to
**10 years of EUR/USD (2012–2021, 3.7M one-minute bars)**.

![EUR/USD 2-hour realized volatility, 2012–2021](docs/images/realized_volatility.png)

---

## Key results (EUR/USD, 2012–2021)

Out-of-sample: train on month *N*, test on month *N+1*, roll forward. That gives
119 test months and ~29k predictions. Error is the std of `log(actual vol / predicted vol)`, so lower is better.

| Model | Test log-ratio std | Overall R² (log-variance) |
|---|---|---|
| Exponential-decay baseline (fixed parameters) | 0.469 | — |
| Exponential-decay baseline (re-optimised monthly) | 0.355 | — |
| **HAR-RV** (2h / 24h / 1w lags) | **0.334** | **0.625** |
| HAR-RS (signed semivariances) | 0.394 | 0.488 |

**Findings**

- **HAR-RV is the best model.** Its error is ~6% lower than a baseline re-tuned every month, and ~29% lower than a fixed-parameter baseline. Train and test errors are almost identical (0.327 vs 0.334), so the model is not overfitting.
- **Weekly memory dominates.** The average coefficients are 0.31 (2h), 0.25 (24h) and **0.44 (1-week)**. This matches the long-memory behaviour HAR was designed to capture.
- **No leverage asymmetry in FX.** Negative semivariance outweighed positive in only 47.9% of months. The asymmetry Patton & Sheppard document for equities doesn't carry over to EUR/USD, and splitting the 2h term adds noise rather than signal.
- The COVID shock (March 2020) shows up as the largest volatility regime break in the sample.

<p align="center">
  <img src="docs/images/har_rv_alpha2.png" width="49%" alt="HAR-RV 2h coefficient over time">
  <img src="docs/images/baseline_prediction.png" width="49%" alt="Baseline actual vs predicted">
</p>

---

## What's inside

| Component | Description |
|---|---|
| `DataLoader` | Loads HistData semicolon CSVs or any merged OHLC CSV; auto-detects columns |
| `DataCleaner` | Removes duplicate timestamps, flat/stale bars; reindexes to a full minute grid |
| `ExploratoryAnalysis` | Missing-data patterns by weekday, hour and month |
| `RealizedVolatility` | Close-to-Close, **Garman-Klass** and **Rogers-Satchell** estimators; filters incomplete buckets |
| `VolatilityPredictor` | Exponential-decay baseline with parameter optimisation and walk-forward backtest |
| `CorrelationAnalysis` | ACF / PACF / CCF by time-of-day slice and rolling window |
| `SpikeAnalysis` | Spike detection, post-spike volatility paths, intraday peak timing |
| `LassoVolatilityModel` | Lasso regression on lagged volatility features |
| `HAR_RV_Model` | Log-variance HAR with 2h / 24h / 1-week lags, rolling walk-forward |
| `HAR_RS_Model` | HAR with the 2h term split into negative/positive semivariances |

## Project structure

```
fx-realized-volatility/
├── src/volatility_modelling.py        # the full pipeline (importable module)
├── notebooks/
│   └── fx_realized_volatility.ipynb   # end-to-end analysis with all plots
├── tests/test_pipeline.py             # tests on synthetic data
├── data/README.md                     # how to download the market data
├── docs/images/                       # figures used in this README
├── .github/workflows/ci.yml           # runs tests on every push
└── pyproject.toml
```

## Getting started

```bash
git clone https://github.com/arvindersingh39/fx-realized-volatility.git
cd fx-realized-volatility
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook,dev]"
```

1. Download 1-minute EUR/USD data into `data/` by following [data/README.md](data/README.md).
2. Open the notebook:
   ```bash
   jupyter lab notebooks/fx_realized_volatility.ipynb
   ```
3. Pick the dataset and settings in the **Configuration** cell (pair, years, bucket size, estimator), then run all cells.

### Quick example

```python
from volatility_modelling import DataLoader, DataCleaner, RealizedVolatility, HAR_RV_Model

raw = DataLoader.load_histdata_csv("data", pair="EURUSD", year_start=2012, year_end=2022)
clean = DataCleaner.full_clean(raw)

rv = RealizedVolatility(timeframe=120, vol_measure="Garman-Klass")
rvol = rv.calculate(clean, plot=False)

results = HAR_RV_Model().walk_forward_backtest(rvol, vol_col=rv.vol_title, period="M")
print(results["coefficients"].describe())
```

### Run tests

```bash
pytest
```

The tests use synthetic price data from `SampleDataGenerator`, so no market data is needed.

## Methodology

**Realized volatility.** Per 2-hour bucket, sum the per-minute variance contributions, then annualise.
Buckets with more than ~17% missing minutes are dropped.

**HAR-RV** (no intercept, in log-variance space):

$$\log RV^2_{t+2h} = \alpha_2 \log RV^2_{t-2h} + \alpha_3 \log RV^2_{t-24h} + \alpha_4 \log RV^2_{t-1w} + \varepsilon$$

**HAR-RS** replaces the 2h term with signed semivariances $RS^-$ and $RS^+$, built from negative and positive returns only.

**Evaluation.** Rolling single-period walk-forward. Coefficients are re-estimated every month
and used only on the following month, so there is no look-ahead.

## Roadmap

- [ ] Extend results to USD/JPY and XAU/USD
- [ ] Add HAR-RV-J (jump component) and HAR-Q (Bollerslev et al., 2016)
- [ ] Benchmark against GARCH(1,1) and a gradient-boosting model
- [ ] Split the single module into a package (`data/`, `features/`, `models/`)

## References

- Corsi, F. (2009). *A Simple Approximate Long-Memory Model of Realized Volatility.* Journal of Financial Econometrics.
- Patton, A. J., & Sheppard, K. (2015). *Good Volatility, Bad Volatility: Signed Jumps and the Persistence of Volatility.* Review of Economics and Statistics.
- Garman, M. B., & Klass, M. J. (1980). *On the Estimation of Security Price Volatilities from Historical Data.*
- Rogers, L. C. G., & Satchell, S. E. (1991). *Estimating Variance from High, Low and Closing Prices.*

## License

[MIT](LICENSE) © 2026 Arvinder Singh

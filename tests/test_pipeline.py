"""End-to-end and unit tests on synthetic minute data (no real market data needed)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from volatility_modelling import (
    DataCleaner,
    HAR_RS_Model,
    HAR_RV_Model,
    LogVarianceTransformer,
    RealizedVolatility,
    SampleDataGenerator,
)


@pytest.fixture(scope="module")
def clean_data():
    raw = SampleDataGenerator.generate(periods=60 * 24 * 100, seed=7)
    return DataCleaner.full_clean(raw.drop(columns="indicator"))


@pytest.fixture(scope="module")
def rvol(clean_data):
    calc = RealizedVolatility(timeframe=120)
    return calc, calc.calculate(clean_data, plot=False)


def test_cleaner_removes_duplicate_timestamps():
    raw = SampleDataGenerator.generate(periods=500, seed=0).drop(columns="indicator")
    dup = pd.concat([raw, raw.iloc[:50]], ignore_index=True)
    out = DataCleaner.remove_duplicate_timestamps(dup)
    assert out["DateTime"].is_unique
    assert len(out) == len(raw)


def test_realized_vol_one_row_per_2h_bucket(rvol):
    calc, df = rvol
    assert len(df) == 100 * 12
    assert (df[calc.vol_title] > 0).all()
    assert {"StartDateTime", "EndDateTime", "Prev_vol"} <= set(df.columns)


@pytest.mark.parametrize("measure", RealizedVolatility.VALID_MEASURES)
def test_all_vol_estimators_run(clean_data, measure):
    calc = RealizedVolatility(timeframe=120, vol_measure=measure)
    df = calc.calculate(clean_data.iloc[: 60 * 24 * 7], plot=False)
    assert np.isfinite(df[calc.vol_title]).all()


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError):
        RealizedVolatility(timeframe=90)
    with pytest.raises(ValueError):
        RealizedVolatility(vol_measure="Parkinson")


def test_log_variance_round_trip():
    vol = pd.Series([1.0, 5.5, 12.0, 40.0])
    back = LogVarianceTransformer.from_log_variance(
        LogVarianceTransformer.to_log_variance(vol)
    )
    np.testing.assert_allclose(back, vol, rtol=1e-4)


@pytest.mark.parametrize("model_cls", [HAR_RV_Model, HAR_RS_Model])
def test_har_walk_forward(rvol, model_cls):
    calc, df = rvol
    results = model_cls().walk_forward_backtest(
        df, vol_col=calc.vol_title, period="M", min_train_periods=1, verbose=False
    )
    assert {"predictions", "coefficients", "train_errors", "test_errors"} <= set(results)
    assert len(results["coefficients"]) >= 2
    preds = results["predictions"]
    assert np.isfinite(preds["predicted_log_var"]).all()
    np.testing.assert_allclose(
        preds["residual"], preds["actual_log_var"] - preds["predicted_log_var"]
    )

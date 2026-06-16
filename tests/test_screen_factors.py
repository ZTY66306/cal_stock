"""技术因子计算的单元测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grid_backtest.screen.factors import (
    DEFAULT_FACTORS,
    Factor,
    avg_amount_N,
    compute_factors,
    ma_cross,
    max_drawdown_N,
    momentum_N,
    volatility_N,
)


# ---------- 工具 ----------

def _make_df(closes: list[float], n: int | None = None, amount: float = 1e8) -> pd.DataFrame:
    n = n or len(closes)
    return pd.DataFrame(
        {
            "ts_code": "T",
            "trade_date": pd.bdate_range("2024-01-01", periods=n),
            "open": closes, "high": closes, "low": closes, "close": closes,
            "vol": 1_000_000,
            "amount": amount,
        }
    )


# ---------- momentum_N ----------

def test_momentum_positive_on_uptrend():
    df = _make_df([10 + 0.1 * i for i in range(25)])
    m = momentum_N(df, n=20)
    assert m > 0
    # (1 + 0.1*24) / (1 + 0.1*4) - 1 ≈ (3.4 / 1.4) - 1 ≈ 1.4286
    assert m == pytest.approx((10 + 0.1 * 24) / (10 + 0.1 * 4) - 1, rel=1e-3)


def test_momentum_negative_on_downtrend():
    df = _make_df([10 - 0.1 * i for i in range(25)])
    m = momentum_N(df, n=20)
    assert m < 0


def test_momentum_too_short_returns_nan():
    df = _make_df([10.0] * 10)
    assert np.isnan(momentum_N(df, n=20))


# ---------- ma_cross ----------

def test_ma_cross_above_zero_when_close_above_ma():
    closes = [10.0] * 19 + [11.0]
    df = _make_df(closes)
    v = ma_cross(df, window=20)
    assert v > 0


def test_ma_cross_below_zero_when_close_below_ma():
    closes = [10.0] * 19 + [9.0]
    df = _make_df(closes)
    v = ma_cross(df, window=20)
    assert v < 0


def test_ma_cross_too_short_returns_nan():
    df = _make_df([10.0] * 10)
    assert np.isnan(ma_cross(df, window=20))


# ---------- volatility_N ----------

def test_volatility_zero_on_constant_price():
    df = _make_df([10.0] * 30)
    v = volatility_N(df, n=20)
    assert v == pytest.approx(0.0)


def test_volatility_positive_on_changing_price():
    closes = [10 + 0.1 * i for i in range(30)]
    df = _make_df(closes)
    v = volatility_N(df, n=20)
    assert v > 0


def test_volatility_too_short_returns_nan():
    df = _make_df([10.0] * 5)
    assert np.isnan(volatility_N(df, n=20))


# ---------- max_drawdown_N ----------

def test_max_drawdown_close_to_zero_on_uptrend():
    df = _make_df([10 + 0.1 * i for i in range(60)])
    dd = max_drawdown_N(df, n=60)
    assert dd == pytest.approx(0.0, abs=1e-9)


def test_max_drawdown_close_to_minus_one_on_halving():
    closes = [10.0] * 30 + [5.0] * 30
    df = _make_df(closes)
    dd = max_drawdown_N(df, n=60)
    assert dd == pytest.approx(-0.5, abs=1e-9)


def test_max_drawdown_too_short_returns_nan():
    df = _make_df([10.0])
    assert np.isnan(max_drawdown_N(df, n=60))


# ---------- avg_amount_N ----------

def test_avg_amount_matches_constant():
    df = _make_df([10.0] * 30, amount=5e8)
    a = avg_amount_N(df, n=20)
    assert a == pytest.approx(5e8)


# ---------- compute_factors ----------

def test_compute_factors_returns_all_keys():
    df = _make_df([10 + 0.05 * i for i in range(60)], amount=2e8)
    out = compute_factors(df)
    assert set(out.keys()) == {f.name for f in DEFAULT_FACTORS}


def test_compute_factors_custom_subset():
    df = _make_df([10.0] * 60)
    out = compute_factors(df, factors=[Factor(name="x", fn=lambda d: 1.0)])
    assert out == {"x": 1.0}


def test_default_factors_have_unique_names():
    names = [f.name for f in DEFAULT_FACTORS]
    assert len(names) == len(set(names))
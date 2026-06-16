"""目标函数 (Objective / Normalizers) 的单元测试。"""

from __future__ import annotations

import math

import pytest

from grid_backtest.optimize import Normalizers, Objective


# ---------- Normalizers ----------

def test_normalizers_basic():
    n = Normalizers(mins={"x": 0.0, "y": -1.0}, maxs={"x": 1.0, "y": 1.0})
    assert n.normalize("x", 0.0) == 0.0
    assert n.normalize("x", 1.0) == 1.0
    assert n.normalize("x", 0.5) == 0.5
    # y 区间 [-1, 1]，0.5 归一化后应为 0.75
    assert n.normalize("y", 0.5) == pytest.approx(0.75)


def test_normalizers_zero_range_returns_half():
    n = Normalizers(mins={"x": 5.0}, maxs={"x": 5.0})
    assert n.normalize("x", 5.0) == 0.5
    assert n.normalize("x", 999) == 0.5  # 任意值


def test_normalizers_missing_key_returns_identity():
    n = Normalizers(mins={}, maxs={})
    assert n.normalize("anything", 42.0) == 0.5


# ---------- Objective 单指标 ----------

def test_objective_single_metric_returns_raw():
    obj = Objective(metric="sharpe", min_trades=1)
    raw = {"sharpe": 1.5, "total_return": 0.2, "n_trades": 10}
    assert obj.score(raw) == 1.5


def test_objective_unknown_metric_raises():
    with pytest.raises(ValueError):
        Objective(metric="bogus")


def test_objective_missing_key_returns_neginf():
    obj = Objective(metric="sharpe", min_trades=1)
    assert obj.score({"sharpe": None}) == -math.inf


# ---------- Objective min_trades 过滤 ----------

def test_min_trades_filter():
    obj = Objective(metric="sharpe", min_trades=5)
    raw = {"sharpe": 999.0, "n_trades": 2}  # 即便 sharpe 很高也不行
    assert obj.score(raw) == -math.inf


def test_min_trades_passed():
    obj = Objective(metric="sharpe", min_trades=5)
    raw = {"sharpe": 1.2, "n_trades": 5}
    assert obj.score(raw) == 1.2


# ---------- Objective composite ----------

def test_composite_score_uses_weights():
    obj = Objective(metric="composite", min_trades=1)
    norm = Normalizers(mins={"sharpe": 0.0, "total_return": 0.0, "max_drawdown": -0.5},
                       maxs={"sharpe": 2.0, "total_return": 0.4, "max_drawdown": 0.0})
    raw = {"sharpe": 1.0, "total_return": 0.2, "max_drawdown": -0.1, "n_trades": 10}
    # 归一化: sharpe 0.5, return 0.5, max_dd 0.8
    # score = 0.5*0.5 + 0.3*0.5 + 0.2*0.8 = 0.25 + 0.15 + 0.16 = 0.56
    assert obj.score(raw, norm) == pytest.approx(0.56)


def test_composite_requires_normalizer():
    obj = Objective(metric="composite", min_trades=1)
    with pytest.raises(ValueError):
        obj.score({"sharpe": 1.0, "n_trades": 10})


def test_composite_higher_better_wins():
    obj = Objective(metric="composite", min_trades=1)
    norm = Normalizers(mins={"sharpe": 0.0, "total_return": 0.0, "max_drawdown": -0.5},
                       maxs={"sharpe": 2.0, "total_return": 0.4, "max_drawdown": 0.0})
    good = {"sharpe": 1.5, "total_return": 0.3, "max_drawdown": -0.05, "n_trades": 10}
    bad  = {"sharpe": 0.3, "total_return": 0.05, "max_drawdown": -0.45, "n_trades": 10}
    assert obj.score(good, norm) > obj.score(bad, norm)


def test_composite_explain():
    obj = Objective(metric="composite")
    s = obj.explain()
    assert "composite" in s
    assert "sharpe" in s

    obj2 = Objective(metric="sharpe")
    assert obj2.explain() == "sharpe"

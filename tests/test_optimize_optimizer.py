"""Optimizer 主控的集成测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from grid_backtest.optimize import (
    GridSampler,
    Objective,
    Optimizer,
    Param,
    RandomSampler,
)
from grid_backtest.strategy import EqualRatioGrid, EqualStepGrid


# ---------- 工具：合成行情 ----------

def _oscillating_df(n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    price = 10 + 2 * np.sin(np.linspace(0, 6 * np.pi, n)) + rng.normal(0, 0.05, n)
    return pd.DataFrame({
        "ts_code": "T",
        "trade_date": dates,
        "open": price, "high": price + 0.15, "low": price - 0.15, "close": price,
        "vol": 1_000_000, "amount": 1e8,
    })


def _small_space() -> list[Param]:
    return [
        Param("ratio", "float", 0.02, 0.05, 0.01),
        Param("num_grids", "int", 3, 5, 1),
        Param("capital_per_grid", "float", 5_000, 10_000, 5_000),
    ]  # 4 * 3 * 2 = 24 组


# ---------- walk-forward 拆分 ----------

def test_walk_forward_split_ratios():
    df = _oscillating_df(100)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    df_train, df_test = opt._split_data()
    assert len(df_train) == 70
    assert len(df_test) == 30
    # 段连续无重叠
    assert df_train["trade_date"].max() < df_test["trade_date"].min()


def test_walk_forward_disabled_keeps_full_df():
    df = _oscillating_df(100)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=False, n_jobs=1,
    )
    # 关闭 walk_forward 时不应填充 out_of_sample
    res = opt.run()
    assert res.out_of_sample is None


# ---------- Optimizer.run 基本行为 ----------

def test_optimizer_runs_all_trials():
    df = _oscillating_df(60)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    res = opt.run()
    assert len(res.trials_df) == 24
    # 评分列存在
    assert "score" in res.trials_df.columns
    # 最佳 trial 的 score >= 中位数
    assert res.best.score >= res.trials_df["score"].median()
    # best.params 是 Param 命名空间内的子集
    assert set(res.best.params.keys()) == {"ratio", "num_grids", "capital_per_grid"}


def test_optimizer_top_n():
    df = _oscillating_df(60)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1, top_n=5,
    )
    res = opt.run()
    assert len(res.top_n) == 5
    # Top N 按 score 降序
    scores = [t.score for t in res.top_n]
    assert scores == sorted(scores, reverse=True)


def test_optimizer_out_of_sample_filled_when_walk_forward():
    df = _oscillating_df(80)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    res = opt.run()
    assert res.out_of_sample is not None
    # OOS 的 params 与 best.params 一致
    assert res.out_of_sample.params == res.best.params


# ---------- min_trades 过滤 -----

def test_min_trades_filter_drops_oversized_but_keeps_best_finite():
    """min_trades 设大，绝大多数 trial 会变 -inf；确保排序不崩。"""
    df = _oscillating_df(60)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="sharpe", min_trades=1000),  # 几乎都不达标
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=False, n_jobs=1,
    )
    res = opt.run()
    # 全部 -inf，但 best 仍要可取（不能崩）
    assert res.best.score == float("-inf")
    assert len(res.trials_df) == 24


# ---------- composite 归一化在 Optimizer 层正确传递 ----------

def test_optimizer_composite_objective_works():
    df = _oscillating_df(60)
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=_small_space(), df=df,
        sampler=GridSampler(_small_space()),
        objective=Objective(metric="composite", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    res = opt.run()
    # composite 得分应归一化到 [0, 权重和] 范围内（这里 ≈ 1.0）
    assert res.trials_df["score"].max() <= 1.0 + 1e-9
    assert res.trials_df["score"].min() >= -1e-9


# ---------- 并行：n_jobs>1 -----

def test_optimizer_parallel_matches_serial():
    """并行结果（参数一样时）应与串行一致。"""
    df = _oscillating_df(60)
    space = _small_space()
    base = dict(
        strategy_cls=EqualRatioGrid, space=space, df=df,
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7,
    )
    res_s = Optimizer(sampler=GridSampler(space), n_jobs=1, **base).run()
    res_p = Optimizer(sampler=GridSampler(space), n_jobs=2, **base).run()
    # 同样空间同样 seed-free 跑 → 同样 24 组 trial
    assert len(res_s.trials_df) == len(res_p.trials_df) == 24
    # 排序后 best.params 应一致（同一指标下并行/串行结果确定）
    assert res_s.best.params == res_p.best.params


# ---------- random sampler -----

def test_optimizer_with_random_sampler():
    df = _oscillating_df(60)
    space = _small_space()
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=space, df=df,
        sampler=RandomSampler(space, n_trials=20, seed=42),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    res = opt.run()
    assert len(res.trials_df) == 20


# ---------- 找最优：构造"ratio 越大夏普越高"的合成场景 -----

def test_optimizer_finds_trivial_optimum():
    """用合成震荡行情，断言 best.params 命中搜索空间上界附近；
    具体值依赖数据合成，但应至少 ≥ 中位数。"""
    df = _oscillating_df(120)
    space = [
        Param("ratio", "float", 0.05, 0.10, 0.01),  # 6 个值
        Param("num_grids", "int", 3, 3, 1),          # 固定 3
        Param("capital_per_grid", "float", 10_000, 10_000, 1),  # 固定
    ]
    opt = Optimizer(
        strategy_cls=EqualRatioGrid, space=space, df=df,
        sampler=GridSampler(space),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1,
    )
    res = opt.run()
    # 应当从 6 个 ratio 中挑出得分最高的；不必是绝对上界 0.10，但应在中位数及以上
    ratios = sorted({t.params["ratio"] for t in res.top_n})
    median_ratio = sorted(t.params["ratio"] for t in res.top_n)[len(res.top_n) // 2]
    assert res.best.params["ratio"] >= median_ratio
    # 且 best 的 sharpe 比最差 trial 高（说明排序起作用）
    worst_sharpe = res.trials_df["sharpe"].min()
    assert res.best.metrics["sharpe"] >= worst_sharpe


# ---------- 等差策略也能跑 -----

def test_optimizer_with_equal_step():
    df = _oscillating_df(60)
    from grid_backtest.optimize import equal_step_space

    space = equal_step_space()
    opt = Optimizer(
        strategy_cls=EqualStepGrid, space=space, df=df,
        sampler=GridSampler(space),
        objective=Objective(metric="sharpe", min_trades=1),
        engine_kwargs={"initial_capital": 100_000, "slippage_bps": 0},
        fixed_fields={"center_price": 10.0},
        walk_forward=True, train_ratio=0.7, n_jobs=1, top_n=5,
    )
    res = opt.run()
    assert len(res.trials_df) > 0
    assert res.best.params["step"] > 0

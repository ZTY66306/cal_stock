"""搜索空间与采样器的单元测试。"""

from __future__ import annotations

import pytest

from grid_backtest.optimize import (
    GridSampler,
    Param,
    RandomSampler,
    STRATEGY_SPACES,
    equal_ratio_space,
    equal_step_space,
    dynamic_space,
    breakout_space,
)


# ---------- Param.values_grid ----------

def test_param_float_grid_inclusive():
    p = Param("ratio", "float", 0.01, 0.05, 0.01)
    vals = p.values_grid()
    # 0.01, 0.02, 0.03, 0.04, 0.05
    assert vals == [0.01, 0.02, 0.03, 0.04, 0.05]


def test_param_int_grid_inclusive():
    p = Param("num_grids", "int", 3, 6, 1)
    assert p.values_grid() == [3, 4, 5, 6]


def test_param_choice_grid():
    p = Param("method", "choice", choices=("atr", "boll"))
    assert p.values_grid() == ["atr", "boll"]


def test_param_grid_missing_step_raises():
    p = Param("ratio", "float", 0.0, 1.0)
    with pytest.raises(ValueError):
        p.values_grid()


# ---------- 各策略默认空间 ----------

def test_all_strategy_spaces_have_param():
    """每个策略空间必须给出非空 Param 列表。"""
    for name in STRATEGY_SPACES:
        space = STRATEGY_SPACES[name]()
        assert space, f"{name} 空间为空"
        for p in space:
            assert isinstance(p, Param)
            assert p.name, f"{name} 出现无名 Param"


def test_equal_ratio_space_fields():
    space = equal_ratio_space()
    names = {p.name for p in space}
    assert {"ratio", "num_grids", "capital_per_grid"} <= names


def test_equal_step_space_fields():
    names = {p.name for p in equal_step_space()}
    assert {"step", "num_grids", "capital_per_grid"} <= names


def test_dynamic_space_includes_method_choice():
    method = next(p for p in dynamic_space() if p.name == "method")
    assert method.kind == "choice"
    assert set(method.choices) == {"atr", "boll"}


def test_breakout_space_fields():
    names = {p.name for p in breakout_space()}
    assert {"ratio", "num_grids", "capital_per_grid", "break_outside"} <= names


# ---------- GridSampler ----------

def test_grid_sampler_total_count():
    space = equal_ratio_space()
    # ratio 10 × num_grids 8 × capital 4 = 320
    assert len(GridSampler(space)) == 320


def test_grid_sampler_yields_dicts():
    space = equal_ratio_space()
    g = GridSampler(space)
    trials = list(g)
    assert all(isinstance(t, dict) for t in trials)
    assert all(set(t.keys()) == {"ratio", "num_grids", "capital_per_grid"} for t in trials)
    # 重复运行结果稳定
    assert list(GridSampler(space)) == trials


def test_grid_sampler_too_large_warning(monkeypatch):
    """空间 > 500 组时 CLI 会警告；这里只验证 sampler 仍能正确产出。"""
    space = [
        Param("a", "int", 1, 20, 1),
        Param("b", "int", 1, 30, 1),  # 20 * 30 = 600
    ]
    g = GridSampler(space)
    assert len(g) == 600
    assert len(list(g)) == 600


# ---------- RandomSampler ----------

def test_random_sampler_in_range():
    space = equal_ratio_space()
    rs = RandomSampler(space, n_trials=500, seed=0)
    for trial in rs:
        r = trial["ratio"]
        assert 0.01 <= r <= 0.10
        assert isinstance(trial["num_grids"], int)
        assert 3 <= trial["num_grids"] <= 10
        assert 5_000 <= trial["capital_per_grid"] <= 20_000


def test_random_sampler_seed_reproducible():
    space = equal_ratio_space()
    a = list(RandomSampler(space, n_trials=20, seed=42))
    b = list(RandomSampler(space, n_trials=20, seed=42))
    assert a == b


def test_random_sampler_choice_kind():
    space = [
        Param("method", "choice", choices=("atr", "boll")),
    ]
    rs = RandomSampler(space, n_trials=100, seed=1)
    seen = {t["method"] for t in rs}
    # 100 次随机应当至少覆盖两种
    assert seen == {"atr", "boll"}


def test_random_sampler_length():
    space = equal_ratio_space()
    assert len(RandomSampler(space, n_trials=37)) == 37

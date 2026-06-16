"""参数优化器主控。

负责：
    1. 调度采样器产出参数组合；
    2. 用 ``joblib`` 并行跑 ``BacktestEngine``；
    3. 收集全部 trial 的指标 → 计算 Normalizers → 打分 → 排序；
    4. 若 ``walk_forward`` 开启，则按 ``train_ratio`` 时间顺序拆分，
       在 train 上搜索，把 best params 拿到 test 段重跑得到样本外表现。
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from ..engine import BacktestEngine, BacktestResult
from ..strategy.base import GridStrategy
from . import Param
from .objective import Normalizers, Objective
from .sampler import Sampler

logger = logging.getLogger(__name__)


# ---------- 结果类型 ----------


@dataclass
class TrialResult:
    """一次试验的完整记录。"""

    params: dict[str, Any]
    metrics: dict[str, float]
    score: float


@dataclass
class OptimizationResult:
    best: TrialResult
    top_n: list[TrialResult]
    trials_df: pd.DataFrame  # 含 params / metrics / score
    out_of_sample: TrialResult | None = None  # walk-forward 时填


# ---------- 顶层辅助：单 trial 执行（picklable） ----------


def _run_one_trial(args: tuple) -> dict:
    """在子进程中跑一次回测，返回 ``{params, metrics}``。

    必须放在模块顶层才能被 ``ProcessPoolExecutor`` pickle。
    """
    strategy_cls, params, engine_kwargs, df, fixed_fields = args
    # DynamicGrid / BreakoutGrid 有实例级缓存，每组参数新建实例
    # ``fixed_fields`` 携带 ``center_price`` 等非可优化但策略必需的字段
    strategy: GridStrategy = strategy_cls(**fixed_fields, **params)
    engine = BacktestEngine(strategy=strategy, **engine_kwargs)
    result = engine.run(df)
    return {"params": dict(params), "metrics": result.summary()}


# ---------- 主控 ----------


@dataclass
class Optimizer:
    """参数优化器。

    Parameters
    ----------
    strategy_cls : type[GridStrategy]
    space : list[Param]
    df : pd.DataFrame
        完整数据集（含 OHLC）。
    sampler : Sampler
    objective : Objective
    engine_kwargs : dict
        透传给 ``BacktestEngine`` 的固定参数（含 ``initial_capital``、
        ``commission_rate`` 等）。同时可放 ``center_price`` 让策略构造时拿到。
    walk_forward : bool
        是否按 ``train_ratio`` 时间拆分；开启时仅 train 段参与打分。
    train_ratio : float
        walk-forward 切分比例（前段为训练）。
    top_n : int
        结果中保留的排名条数。
    n_jobs : int
        并行进程数；``1`` 走串行。
    progress_cb : callable | None
        ``progress_cb(done, total)``；外部用于进度条。
    """

    strategy_cls: type[GridStrategy]
    space: list[Param]
    df: pd.DataFrame
    sampler: Sampler
    objective: Objective = field(default_factory=Objective)
    engine_kwargs: dict = field(default_factory=dict)
    fixed_fields: dict = field(default_factory=dict)
    """策略需要的非可优化字段（如 ``center_price``），会与每组 params 合并构造。"""
    walk_forward: bool = True
    train_ratio: float = 0.7
    top_n: int = 10
    n_jobs: int = 1
    progress_cb: Callable[[int, int], None] | None = None

    # ---------- 公开 API ----------

    def run(self) -> OptimizationResult:
        df_train, df_test = self._split_data() if self.walk_forward else (self.df, None)

        trials: list[dict] = self._run_all_trials(df_train)

        # 计算归一化参考（仅 composite 需要）
        norm = self._make_normalizers(trials)
        scored: list[TrialResult] = [
            TrialResult(
                params=t["params"],
                metrics=t["metrics"],
                score=self.objective.score(t["metrics"], norm),
            )
            for t in trials
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        # 过滤掉 -inf 但保留以便诊断（直接打分用 -inf 也合理）
        best = scored[0]
        top_n = scored[: self.top_n]

        # 样本外评估
        oos: TrialResult | None = None
        if self.walk_forward and df_test is not None and not df_test.empty:
            oos_metrics = self._evaluate_single(best.params, df_test)
            oos = TrialResult(
                params=dict(best.params),
                metrics=oos_metrics,
                score=float(oos_metrics.get("sharpe", float("nan"))),
            )

        trials_df = pd.DataFrame(
            [
                {**t.params, **t.metrics, "score": t.score}
                for t in scored
            ]
        )
        return OptimizationResult(
            best=best, top_n=top_n, trials_df=trials_df, out_of_sample=oos
        )

    # ---------- 内部 ----------

    def _split_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = self.df.reset_index(drop=True)
        n = len(df)
        cut = max(1, int(round(n * self.train_ratio)))
        return df.iloc[:cut].copy(), df.iloc[cut:].copy()

    def _run_all_trials(self, df: pd.DataFrame) -> list[dict]:
        """对 sampler 中的每组参数跑一次回测；支持串行 / 并行。"""
        # 物化 sampler（避免 worker 进程里重复触发随机状态）
        param_list: list[dict] = list(self.sampler)
        total = len(param_list)
        logger.info("开始 %d 组 trial (jobs=%d, walk_forward=%s)",
                    total, self.n_jobs, self.walk_forward)

        args_iter = [
            (self.strategy_cls, params, self.engine_kwargs, df, self.fixed_fields)
            for params in param_list
        ]
        results: list[dict] = []
        if self.n_jobs and self.n_jobs > 1:
            with ProcessPoolExecutor(max_workers=self.n_jobs) as ex:
                for i, r in enumerate(ex.map(_run_one_trial, args_iter), start=1):
                    results.append(r)
                    if self.progress_cb:
                        self.progress_cb(i, total)
        else:
            for i, args in enumerate(args_iter, start=1):
                results.append(_run_one_trial(args))
                if self.progress_cb:
                    self.progress_cb(i, total)

        # 过滤掉失败的 trial（如果策略构造异常，metrics 可能缺字段）
        return [r for r in results if isinstance(r.get("metrics"), dict)]

    def _evaluate_single(self, params: dict, df: pd.DataFrame) -> dict[str, float]:
        """单组参数 + 单段数据 → 指标字典。"""
        return _run_one_trial((self.strategy_cls, params, self.engine_kwargs, df, self.fixed_fields))["metrics"]

    def _make_normalizers(self, trials: list[dict]) -> Normalizers:
        """按所有 trial 的 metrics 计算 min/max，composite 模式用作归一化。"""
        keys = set(self.objective.weights.keys()) if self.objective.metric == "composite" else set()
        keys &= {k for t in trials for k in t["metrics"]}  # 只保留实际存在的指标
        if not keys:
            return Normalizers(mins={}, maxs={})
        mins = {k: min(t["metrics"][k] for t in trials) for k in keys}
        maxs = {k: max(t["metrics"][k] for t in trials) for k in keys}
        return Normalizers(mins=mins, maxs=maxs)


__all__ = ["Optimizer", "OptimizationResult", "TrialResult"]

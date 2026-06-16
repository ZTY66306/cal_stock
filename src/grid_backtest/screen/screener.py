"""Screener 主控。

支持三种模式：
    * ``factor``   —— 按技术因子 composite 得分排名；
    * ``strategy`` —— 对每只股票跑一次默认网格策略，按网格 composite 得分排名；
    * ``both``     —— 同时输出两套得分（结果表中含两列 score）。

跨标的可并行（``joblib.Parallel`` + ``prefer="processes"``），
每只股票一个 worker，回测 / 因子计算都在 worker 内完成。
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..data import ParquetCache
from ..engine import BacktestEngine, BacktestResult
from ..strategy.base import GridStrategy
from .factors import DEFAULT_FACTORS, Factor, compute_factors
from .universe import Universe

logger = logging.getLogger(__name__)


# ---------- 顶层辅助：单标的计算（picklable）----------


def _eval_factor_only(args: tuple) -> dict:
    ts_code, df, factor_names, factor_fns = args
    out: dict[str, Any] = {"ts_code": ts_code, "factors": {}}
    for name, fn in zip(factor_names, factor_fns):
        try:
            out["factors"][name] = float(fn(df))
        except Exception:  # noqa: BLE001
            out["factors"][name] = float("nan")
    return out


def _eval_strategy_only(args: tuple) -> dict:
    ts_code, df, strategy_cls, params, fixed_fields, engine_kwargs = args
    out: dict[str, Any] = {"ts_code": ts_code, "metrics": {}}
    try:
        strategy: GridStrategy = strategy_cls(**fixed_fields, **params)
        engine = BacktestEngine(strategy=strategy, **engine_kwargs)
        result: BacktestResult = engine.run(df)
        out["metrics"] = result.summary()
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


def _eval_both(args: tuple) -> dict:
    ts_code, df, factor_names, factor_fns, strategy_cls, params, fixed_fields, engine_kwargs = args
    out = _eval_factor_only((ts_code, df, factor_names, factor_fns))
    strat = _eval_strategy_only((ts_code, df, strategy_cls, params, fixed_fields, engine_kwargs))
    out["metrics"] = strat.get("metrics", {})
    return out


# ---------- 结果类型 ----------


@dataclass
class ScreenResult:
    """选股结果。

    Attributes
    ----------
    df : pd.DataFrame
        排序后的结果，含 ``ts_code / name / industry / score / 因子 / 策略指标`` 列。
    mode : str
    n_universe : int
        universe 的标的数量。
    n_screened : int
        实际参与打分（即有有效数据）的标的数量。
    """

    df: pd.DataFrame
    mode: str
    n_universe: int
    n_screened: int


# ---------- 主控 ----------


@dataclass
class Screener:
    """选股器。

    Parameters
    ----------
    universe : Universe
    cache : ParquetCache
    start, end : pd.Timestamp
    mode : "factor" | "strategy" | "both"
    factors : list[Factor]
        factor 模式使用。
    factor_weights : dict | None
        factor 模式的加权权重；为 None 时等权；键缺失时按 ``higher_is_better`` 自动推断方向。
    strategy_cls : type | None
        strategy 模式使用的策略类。
    strategy_params : dict
        strategy 模式固定参数（含 center_price 通常在 fixed_fields 里）。
    fixed_fields : dict
        构造策略时注入的固定字段（如 ``center_price``）。
    engine_kwargs : dict
        透传给 ``BacktestEngine``。
    min_avg_amount : float | None
        流动性过滤：最近 N 日成交额均值低于此值的直接剔除（None 不过滤）。
    min_trades : int
        strategy 模式下，n_trades < 该值的标的剔除（避免噪声）。
    n_jobs : int
        并行进程数；1 走串行。
    """

    universe: Universe
    cache: ParquetCache
    start: pd.Timestamp
    end: pd.Timestamp
    mode: str = "factor"
    factors: list[Factor] = field(default_factory=lambda: list(DEFAULT_FACTORS))
    factor_weights: dict[str, float] | None = None
    strategy_cls: type | None = None
    strategy_params: dict = field(default_factory=dict)
    fixed_fields: dict = field(default_factory=dict)
    engine_kwargs: dict = field(default_factory=dict)
    min_avg_amount: float | None = None
    min_trades: int = 5
    n_jobs: int = 1

    # ---------- 公开 API ----------

    def __post_init__(self) -> None:
        if self.mode not in ("factor", "strategy", "both"):
            raise ValueError(f"mode 必须是 factor / strategy / both，当前: {self.mode}")

    def run(self) -> ScreenResult:
        symbols = self.universe.symbols()
        n_universe = len(symbols)

        # 1. 加载行情（已缓存的秒出；缺失逐个 fetch）
        #    为避免在 worker 内 pickle 整个 cache，把每只股票的 df 准备好后再分发。
        dfs: dict[str, pd.DataFrame] = {}
        for code in symbols:
            try:
                df = self.cache.load_or_fetch(code, self.start, self.end)
                if not df.empty:
                    dfs[code] = df
            except Exception as exc:  # noqa: BLE001
                logger.warning("跳过 %s: %s", code, exc)
        if not dfs:
            return ScreenResult(df=pd.DataFrame(), mode=self.mode,
                                n_universe=n_universe, n_screened=0)

        # 2. 流动性过滤（amount 列需可用）
        if self.min_avg_amount is not None:
            dfs = {c: d for c, d in dfs.items()
                   if float(d["amount"].astype(float).iloc[-20:].mean() or 0)
                   >= self.min_avg_amount}

        # 3. 并行 / 串行跑评估
        results = self._evaluate(dfs)

        # 4. 拼装 + 排序
        df = self._assemble(results)
        df = df.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)
        return ScreenResult(df=df, mode=self.mode, n_universe=n_universe, n_screened=len(dfs))

    # ---------- 内部 ----------

    def _evaluate(self, dfs: dict[str, pd.DataFrame]) -> list[dict]:
        """对每只股票调用 factor / strategy / both 的 worker。"""
        items = list(dfs.items())
        if self.mode == "factor":
            args_iter = [
                (code, df, [f.name for f in self.factors],
                 [_pickle_safe_fn(f) for f in self.factors])
                for code, df in items
            ]
            worker = _eval_factor_only
        elif self.mode == "strategy":
            assert self.strategy_cls is not None, "strategy 模式必须提供 strategy_cls"
            args_iter = [
                (code, df, self.strategy_cls, self.strategy_params,
                 self.fixed_fields, self.engine_kwargs)
                for code, df in items
            ]
            worker = _eval_strategy_only
        else:  # both
            assert self.strategy_cls is not None, "both 模式必须提供 strategy_cls"
            args_iter = [
                (code, df, [f.name for f in self.factors],
                 [_pickle_safe_fn(f) for f in self.factors],
                 self.strategy_cls, self.strategy_params,
                 self.fixed_fields, self.engine_kwargs)
                for code, df in items
            ]
            worker = _eval_both

        out: list[dict] = []
        if self.n_jobs and self.n_jobs > 1:
            with ProcessPoolExecutor(max_workers=self.n_jobs) as ex:
                for r in ex.map(worker, args_iter):
                    out.append(r)
        else:
            for a in args_iter:
                out.append(worker(a))
        return out

    def _assemble(self, results: list[dict]) -> pd.DataFrame:
        """把 worker 输出合并、按 mode 归一化打分、合并 universe 元数据。"""
        # 把 workers 输出整理成 DataFrame
        records = []
        for r in results:
            rec: dict[str, Any] = {"ts_code": r["ts_code"]}
            rec.update(r.get("factors", {}))
            for mk, mv in (r.get("metrics") or {}).items():
                rec[f"strat_{mk}"] = mv
            records.append(rec)
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)

        # 拼接 universe 元数据（name / industry / market / list_date）
        u = self.universe.df.drop_duplicates(subset=["ts_code"])
        # 防止 ``from_list`` 之类构造的 universe 没有这些列
        meta_cols = [c for c in ("name", "industry", "market", "exchange", "list_date")
                     if c in u.columns]
        df = df.merge(u[["ts_code"] + meta_cols], on="ts_code", how="left")

        # strategy 模式：过滤 n_trades 过低的标的
        if self.mode in ("strategy", "both"):
            n_trades_col = "strat_n_trades"
            if n_trades_col in df.columns:
                df = df.loc[df[n_trades_col].fillna(0) >= self.min_trades]

        # 计算 score
        if self.mode == "factor":
            df["score"] = self._composite_score(df, kind="factor")
        elif self.mode == "strategy":
            df["score"] = self._composite_score(df, kind="strategy")
        else:  # both
            df["score_factor"] = self._composite_score(df, kind="factor")
            df["score_strategy"] = self._composite_score(df, kind="strategy")
            # 整体 score：两套归一化得分的简单平均（避免 NaN）
            df["score"] = df[["score_factor", "score_strategy"]].mean(axis=1, skipna=True)

        # 列序：元数据 + score + 各指标
        front = ["ts_code"]
        for c in ("name", "industry", "market", "exchange", "list_date"):
            if c in df.columns:
                front.append(c)
        front.append("score")
        if self.mode == "both":
            front += ["score_factor", "score_strategy"]
        rest = [c for c in df.columns if c not in front]
        return df[front + rest]

    # ---------- 打分 ----------

    def _composite_score(self, df: pd.DataFrame, kind: str) -> pd.Series:
        """按 min-max 归一化 + 加权求和，返回每行的得分。

        * ``factor``  —— 读 ``self.factors`` 的 ``name`` 列；
        * ``strategy`` —— 读 ``strat_sharpe`` / ``strat_total_return`` / ``strat_max_drawdown`` 三列。
        """
        if kind == "factor":
            items = [(f.name, f.higher_is_better, self.factor_weights.get(f.name) if self.factor_weights else None)
                     for f in self.factors]
        else:
            # strategy: 默认权重 sharpe=0.5, total_return=0.3, max_drawdown=0.2
            weights = {"strat_sharpe": 0.5, "strat_total_return": 0.3, "strat_max_drawdown": 0.2}
            items = [
                ("strat_sharpe", True, weights["strat_sharpe"]),
                ("strat_total_return", True, weights["strat_total_return"]),
                ("strat_max_drawdown", False, weights["strat_max_drawdown"]),
            ]

        # 过滤掉 DataFrame 里没有的列
        items = [it for it in items if it[0] in df.columns]
        if not items:
            return pd.Series([float("nan")] * len(df))

        # 等权默认
        cols = [it[0] for it in items]
        weights = np.array([
            it[2] if it[2] is not None else 1.0 / len(items) for it in items
        ])
        weights = weights / weights.sum()  # 归一化到和为 1

        # 缺失值处理：用列中位数填充（避免 NaN 污染）
        mat = df[cols].astype(float).copy()
        for c in cols:
            med = mat[c].median(skipna=True)
            mat[c] = mat[c].fillna(med if not pd.isna(med) else 0.0)

        norm = pd.DataFrame(index=mat.index)
        for (col, hib, _), w in zip(items, weights):
            lo, hi = mat[col].min(), mat[col].max()
            if hi == lo:
                norm[col] = 0.5
                continue
            v = (mat[col] - lo) / (hi - lo)
            if not hib:
                v = 1.0 - v
            norm[col] = v * w

        return norm.sum(axis=1)


def _pickle_safe_fn(factor: Factor):
    """``joblib`` 跨进程需要可 pickle 的 callable；``lambda`` 不行，所以走 Factor.name 间接调用。"""
    # 直接返回 ``compute_factors`` 的局部路径：worker 端会用同名字重新 import
    # 这里改用顶层函数路径
    from .factors import compute_factors  # noqa: F401

    # 简单做法：把 ``Factor.fn`` 改成顶层函数（默认因子已经是），lambda 类型也能 pickle
    return factor.fn


__all__ = ["Screener", "ScreenResult"]
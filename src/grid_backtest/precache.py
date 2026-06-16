"""全市场行情预缓存。

按 universe 列表逐只调用 ``ParquetCache.load_or_fetch``，已覆盖到 ``end`` 的跳过；
遇到 Tushare 限频时按指数退避重试，最终失败不中断整体流程。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from .data import ParquetCache, TushareError
from .screen import Universe

logger = logging.getLogger(__name__)


# ---------- 结果类型 ----------


@dataclass
class PrecacheReport:
    """预缓存运行汇总。"""

    n_total: int           # universe 总数
    n_skipped: int = 0     # 已在缓存中、跳过
    n_done: int = 0        # 成功写入
    n_failed: int = 0      # 失败（含重试耗尽）
    failures: list[tuple[str, str]] = field(default_factory=list)  # (ts_code, reason)
    elapsed_sec: float = 0.0


# ---------- 顶层 worker（picklable）----------


def _fetch_one(args: tuple) -> tuple[str, bool, str | None]:
    """单只标的 fetch + 缓存。返回 ``(code, ok, error)``。

    args: ``(code, start, end, cache)`` —— 直接传入 ``ParquetCache`` 实例，
    worker 复用其 ``client``（如测试用的 ``FakeTushareClient``）。
    """
    code, start, end, cache = args
    try:
        cache.load_or_fetch(code, start, end)
        return (code, True, None)
    except TushareError as e:
        return (code, False, str(e))
    except Exception as e:  # noqa: BLE001
        return (code, False, f"{type(e).__name__}: {e}")


# ---------- 主控 ----------


def _already_cached(cache: ParquetCache, codes: list[str], end: pd.Timestamp) -> set[str]:
    """返回 cache 中已覆盖到 ``end`` 附近（5 天缓冲）的 ts_code 集合。"""
    meta = cache.list_cached(freq="D")
    if meta.empty:
        return set()
    cutoff = end - pd.Timedelta(days=5)
    rows = meta.loc[(meta["max_date"] >= cutoff) & (meta["ts_code"].isin(codes))]
    return set(rows["ts_code"])


def _is_rate_limit_error(msg: str) -> bool:
    """粗略判断 Tushare 限频 / 超时的错误信息。"""
    msg = msg.lower()
    keys = ("freq", "rate", "limit", "exceed", "throttle", "timeout", "too many")
    return any(k in msg for k in keys)


@dataclass
class Precache:
    """全市场预缓存器。

    Parameters
    ----------
    universe : Universe
    cache : ParquetCache
    start, end : pd.Timestamp
    jobs : int
        并行进程数；1 走串行。
    retry : int
        单只标的重试次数（含网络/限频）。
    progress_cb : callable | None
        ``progress_cb(done, total, code, ok, error)``。
    """

    universe: Universe
    cache: ParquetCache
    start: pd.Timestamp
    end: pd.Timestamp
    jobs: int = 1
    retry: int = 3
    progress_cb: Callable[[int, int, str, bool, str | None], None] | None = None

    def run(self) -> PrecacheReport:
        import time as _time

        symbols = self.universe.symbols()
        n_total = len(symbols)
        if n_total == 0:
            return PrecacheReport(n_total=0, elapsed_sec=0.0)

        skip = _already_cached(self.cache, symbols, self.end)
        todo = [c for c in symbols if c not in skip]

        report = PrecacheReport(
            n_total=n_total,
            n_skipped=n_total - len(todo),
        )
        logger.info(
            "预缓存 universe=%d, 已缓存跳过=%d, 待拉取=%d (jobs=%d)",
            n_total, report.n_skipped, len(todo), self.jobs,
        )

        if not todo:
            report.elapsed_sec = 0.0
            return report

        t0 = _time.time()
        args_iter = [(c, self.start, self.end, self.cache) for c in todo]
        done = 0

        if self.jobs and self.jobs > 1:
            with ProcessPoolExecutor(max_workers=self.jobs) as ex:
                for code, ok, err in ex.map(_fetch_one, args_iter):
                    done += 1
                    self._record(code, ok, err, report)
                    if self.progress_cb:
                        self.progress_cb(done, len(todo), code, ok, err)
        else:
            for args in args_iter:
                # 串行：限频重试放在外层
                code, ok, err = self._serial_with_retry(args)
                done += 1
                self._record(code, ok, err, report)
                if self.progress_cb:
                    self.progress_cb(done, len(todo), code, ok, err)

        report.elapsed_sec = _time.time() - t0
        return report

    # ---------- 内部 ----------

    def _serial_with_retry(self, args: tuple) -> tuple[str, bool, str | None]:
        code = args[0]
        last_err: str | None = None
        for attempt in range(self.retry):
            ok, err = _fetch_one(args)[1:]
            if ok:
                return (code, True, None)
            last_err = err
            if err and _is_rate_limit_error(err) and attempt < self.retry - 1:
                sleep = 2 ** attempt
                logger.warning("限频 (code=%s): %s，%ds 后重试", code, err, sleep)
                time.sleep(sleep)
                continue
            break
        return (code, False, last_err)

    @staticmethod
    def _record(code: str, ok: bool, err: str | None, report: PrecacheReport) -> None:
        if ok:
            report.n_done += 1
        else:
            report.n_failed += 1
            report.failures.append((code, err or "unknown"))
            logger.warning("预缓存失败 %s: %s", code, err)


__all__ = ["Precache", "PrecacheReport"]
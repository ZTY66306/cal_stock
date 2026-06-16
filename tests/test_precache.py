"""Precache 模块的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from conftest import FakeTushareClient
from grid_backtest.data import ParquetCache, TushareError
from grid_backtest.precache import (
    Precache,
    PrecacheReport,
    _already_cached,
    _is_rate_limit_error,
    _fetch_one,
)
from grid_backtest.screen import Universe


# ---------- 工具 ----------

def _make_df(code: str, n: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    closes = 10 + rng.normal(0, 0.1, n).cumsum()
    return pd.DataFrame({
        "ts_code": code,
        "trade_date": dates,
        "open": closes, "high": closes + 0.1, "low": closes - 0.1, "close": closes,
        "vol": 1_000_000, "amount": 1e8,
    })


def _3_codes():
    return ["000001.SZ", "600519.SH", "300750.SZ"]


# ---------- _is_rate_limit_error ----------

def test_is_rate_limit_error_matches_keywords():
    assert _is_rate_limit_error("freq exceed")
    assert _is_rate_limit_error("rate limit reached")
    assert _is_rate_limit_error("too many requests")
    assert not _is_rate_limit_error("connection refused")
    assert not _is_rate_limit_error("")


# ---------- _already_cached ----------

def test_already_cached_detects_covered_codes(tmp_path: Path):
    fake = FakeTushareClient({c: _make_df(c, n=100) for c in _3_codes()})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    end = pd.Timestamp("2024-04-30")
    # 预填 2 只
    for c in _3_codes()[:2]:
        cache.load_or_fetch(c, "2024-01-01", "2024-06-30")  # 覆盖到 2024-05-10

    covered = _already_cached(cache, _3_codes(), end)
    # 5 天缓冲：end - 5 = 2024-04-25；cache 的 max_date 约 2024-05-10 ≥ 2024-04-25 → 算覆盖
    assert "000001.SZ" in covered
    assert "600519.SH" in covered
    assert "300750.SZ" not in covered  # 未缓存


def test_already_cached_empty_when_no_cache(tmp_path: Path):
    cache = ParquetCache(cache_dir=tmp_path)
    assert _already_cached(cache, _3_codes(), pd.Timestamp("2024-04-30")) == set()


# ---------- _fetch_one ----------

def test_fetch_one_writes_to_cache(tmp_path: Path):
    fake = FakeTushareClient({"000001.SZ": _make_df("000001.SZ", n=80)})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    # 第一次：fake 注入；之后 _fetch_one 自己构造 cache 应当读不到 client
    code, ok, err = _fetch_one(("000001.SZ", pd.Timestamp("2024-01-01"),
                                pd.Timestamp("2024-04-30"), cache))
    assert ok, f"expected ok, got err={err}"
    assert err is None
    # 验证文件已落盘
    assert (tmp_path / "D" / "000001.SZ.parquet").exists()


def test_fetch_one_returns_error_on_empty_data(tmp_path: Path):
    """fake 返回空 df → load_or_fetch 抛 TushareError。"""
    fake = FakeTushareClient({"000001.SZ": _make_df("000001.SZ", n=80)})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    code, ok, err = _fetch_one(("600519.SH", pd.Timestamp("2024-01-01"),
                                pd.Timestamp("2024-04-30"), cache))
    assert not ok
    assert "未拉取到" in err or "empty" in err.lower()


# ---------- Precache.run ----------

def test_precache_serial_skips_already_cached(tmp_path: Path):
    """已缓存的 2 只应跳过；只拉第 3 只。"""
    fake = FakeTushareClient({c: _make_df(c, n=100) for c in _3_codes()})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    # 预填 2 只到 2024-06-30（覆盖 end=2024-04-30 + 5 天缓冲）
    for c in _3_codes()[:2]:
        cache.load_or_fetch(c, "2024-01-01", "2024-06-30")

    u = Universe.from_list(_3_codes())
    pc = Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        jobs=1, retry=1,
    )
    report = pc.run()

    assert report.n_total == 3
    assert report.n_skipped == 2
    assert report.n_done == 1
    assert report.n_failed == 0
    # 第 3 只（300750.SZ）现在应已落盘
    assert (tmp_path / "D" / "300750.SZ.parquet").exists()


def test_precache_records_failures_but_continues(tmp_path: Path):
    """其中一只 fake 缺数据 → n_failed=1，其它 2 只仍成功。"""
    fake = FakeTushareClient({
        "000001.SZ": _make_df("000001.SZ", n=80),
        "600519.SH": _make_df("600519.SH", n=80),
        # 300750.SZ 故意缺失
    })
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(_3_codes())
    pc = Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        jobs=1, retry=1,
    )
    report = pc.run()
    assert report.n_total == 3
    assert report.n_done == 2
    assert report.n_failed == 1
    assert any(c == "300750.SZ" for c, _ in report.failures)


def test_precache_parallel_matches_serial(tmp_path: Path):
    """并行与串行结果应一致（同一 fake + 同一 universe）。"""
    fake_s = FakeTushareClient({c: _make_df(c, n=80) for c in _3_codes()})
    fake_p = FakeTushareClient({c: _make_df(c, n=80) for c in _3_codes()})
    cache_s = ParquetCache(cache_dir=tmp_path / "s", client=fake_s)
    cache_p = ParquetCache(cache_dir=tmp_path / "p", client=fake_p)
    u = Universe.from_list(_3_codes())
    common = dict(
        universe=u, start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        retry=1,
    )
    r_s = Precache(cache=cache_s, jobs=1, **common).run()
    r_p = Precache(cache=cache_p, jobs=2, **common).run()
    assert r_s.n_done == r_p.n_done == 3
    assert r_s.n_failed == r_p.n_failed == 0


def test_precache_empty_universe(tmp_path: Path):
    fake = FakeTushareClient({})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list([])
    report = Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
    ).run()
    assert report.n_total == 0
    assert report.n_done == 0


def test_precache_progress_callback_invoked(tmp_path: Path):
    fake = FakeTushareClient({c: _make_df(c, n=80) for c in _3_codes()})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(_3_codes())
    calls: list[tuple] = []

    def cb(done, total, code, ok, err):
        calls.append((done, total, code, ok))

    Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        progress_cb=cb,
    ).run()
    assert len(calls) == 3
    # done 单调递增
    dones = [c[0] for c in calls]
    assert dones == sorted(dones)
    assert dones[-1] == 3


def test_precache_serial_retry_on_rate_limit(monkeypatch, tmp_path: Path):
    """模拟首次返回限频错误 → 重试 → 成功。"""
    fake = FakeTushareClient({"000001.SZ": _make_df("000001.SZ", n=80)})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(["000001.SZ"])

    calls = {"n": 0}
    real_fetch = _fetch_one

    def flaky_fetch(args):
        calls["n"] += 1
        if calls["n"] == 1:
            return ("000001.SZ", False, "rate limit exceeded")
        return real_fetch(args)

    monkeypatch.setattr("grid_backtest.precache._fetch_one", flaky_fetch)

    # 抑制真实 sleep
    import grid_backtest.precache as pcmod
    monkeypatch.setattr(pcmod.time, "sleep", lambda s: None)

    pc = Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        jobs=1, retry=3,
    )
    report = pc.run()
    assert report.n_done == 1
    assert report.n_failed == 0
    assert calls["n"] >= 2  # 至少 2 次调用（1 次失败 + 1 次成功）


def test_precache_serial_retry_exhausted(monkeypatch, tmp_path: Path):
    """始终返回限频 → 重试用尽 → 计入失败。"""
    fake = FakeTushareClient({"000001.SZ": _make_df("000001.SZ", n=80)})
    cache = ParquetCache(cache_dir=tmp_path, client=fake)
    u = Universe.from_list(["000001.SZ"])

    def always_fail(args):
        return ("000001.SZ", False, "rate limit")

    monkeypatch.setattr("grid_backtest.precache._fetch_one", always_fail)

    import grid_backtest.precache as pcmod
    monkeypatch.setattr(pcmod.time, "sleep", lambda s: None)

    pc = Precache(
        universe=u, cache=cache,
        start=pd.Timestamp("2024-01-01"), end=pd.Timestamp("2024-04-30"),
        jobs=1, retry=2,
    )
    report = pc.run()
    assert report.n_failed == 1
    assert report.n_done == 0
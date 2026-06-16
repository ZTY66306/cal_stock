"""集中读取环境变量与全局配置。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 在导入时一次性加载 .env，避免子模块重复读取
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """运行时配置。"""

    tushare_token: str | None
    cache_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        token = os.getenv("TUSHARE_TOKEN") or None
        cache = Path(os.getenv("GRID_BACKTEST_CACHE_DIR", "./data/cache")).resolve()
        return cls(tushare_token=token, cache_dir=cache)


def get_settings() -> Settings:
    """每次调用都从环境重新读取，方便测试时覆盖。"""
    return Settings.from_env()

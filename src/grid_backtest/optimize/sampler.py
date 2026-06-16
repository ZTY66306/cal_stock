"""参数采样器：网格 / 随机。

统一接口：``iter(sampler)`` 产出 ``dict[str, Any]`` 的参数组合；
支持 ``len(sampler)`` 用于预估耗时 / 进度展示。
"""

from __future__ import annotations

import itertools
import random
from abc import ABC, abstractmethod
from typing import Any, Iterator

from . import Param


class Sampler(ABC):
    """采样器抽象基类。"""

    space: list[Param]

    def __init__(self, space: list[Param]):
        self.space = space

    @abstractmethod
    def __iter__(self) -> Iterator[dict[str, Any]]:
        """每步 yield 一组形如 ``{"ratio": 0.03, "num_grids": 5}`` 的参数。"""

    @abstractmethod
    def __len__(self) -> int:
        """返回总试验数；用于预估耗时。"""


class GridSampler(Sampler):
    """网格搜索：对每个参数的所有取值做笛卡尔积。"""

    def __iter__(self) -> Iterator[dict[str, Any]]:
        # 顺序固定，方便结果可重现
        names = [p.name for p in self.space]
        value_lists = [p.values_grid() for p in self.space]
        for combo in itertools.product(*value_lists):
            yield dict(zip(names, combo, strict=True))

    def __len__(self) -> int:
        n = 1
        for p in self.space:
            n *= len(p.values_grid())
        return n


class RandomSampler(Sampler):
    """随机采样：每步独立抽取，浮点走 uniform、整数走 randint、choice 走 random.choice。"""

    def __init__(self, space: list[Param], n_trials: int = 200, seed: int | None = None):
        super().__init__(space)
        self.n_trials = n_trials
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rng = random.Random(self.seed)
        for _ in range(self.n_trials):
            yield self._sample_one(rng)

    def __len__(self) -> int:
        return self.n_trials

    def _sample_one(self, rng: random.Random) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for p in self.space:
            if p.kind == "choice":
                out[p.name] = rng.choice(p.choices)
            elif p.kind == "int":
                lo, hi = int(p.low), int(p.high)
                out[p.name] = rng.randint(lo, hi)
            else:  # float
                out[p.name] = rng.uniform(float(p.low), float(p.high))
        return out


__all__ = ["Sampler", "GridSampler", "RandomSampler"]

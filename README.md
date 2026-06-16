# grid-backtest

基于 [Tushare](https://tushare.pro) 数据源的网格交易策略回测工具，支持日 K 线粒度下的多种网格模型与本地 Parquet 缓存。

## 功能

- **数据源**：Tushare Pro（`daily` / `pro_bar`），首次拉取后落地为 Parquet，避免重复调用接口
- **网格模型**：
  - 等比网格（几何步长）
  - 等额/等差网格（算术步长）
  - 动态网格（基于 ATR 或布林带自适应中心价/宽度）
  - 条件单/突破网格（区间外停止交易或反向开仓）
- **回测粒度**：日 K（OHLC 推断日内路径）
- **指标**：年化收益、最大回撤、夏普、胜率、网格触发次数、平均单笔收益
- **交付**：可作为 Python 包 import；同时提供 `grid-backtest` CLI

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # 填入 TUSHARE_TOKEN
```

## 快速开始

```bash
# 1. 下载并缓存历史数据
grid-backtest fetch 000001.SZ --start 2020-01-01 --end 2024-12-31

# 2. 运行等比网格回测
grid-backtest backtest 000001.SZ \
  --strategy equal_ratio \
  --center 12.50 --ratio 0.03 --grids 10 \
  --capital 100000 --start 2020-01-01 --end 2024-12-31

# 3. 查看已缓存数据
grid-backtest list-cache
```

## 在 Python 中使用

```python
from grid_backtest.data import TushareClient, ParquetCache
from grid_backtest.strategy import EqualRatioGrid
from grid_backtest.engine import BacktestEngine

cache = ParquetCache("./data/cache")
df = cache.load_or_fetch("000001.SZ", start="2020-01-01", end="2024-12-31")

strategy = EqualRatioGrid(center_price=12.5, ratio=0.03, num_grids=10)
result = BacktestEngine(strategy=strategy, initial_capital=100_000).run(df)
print(result.summary())
```

## 项目结构

```
src/grid_backtest/
├── cli.py              # 命令行入口
├── config.py           # 配置加载
├── data/               # Tushare 客户端 + Parquet 缓存
├── strategy/           # 4 种网格策略
├── engine.py           # 回测引擎
├── metrics.py          # 业绩指标
└── reporter.py         # 报表输出
```

## 批量预缓存 (precache)

首次使用建议先把数据落到本地 Parquet，避免后续每次回测 / 选股都触发接口：

```bash
# 全 A 主板（默认含创业板、科创板），缓存 2024 全年日线
grid-backtest precache \
  --start 2024-01-01 --end 2024-12-31 \
  --markets "主板,创业板,科创板" \
  --exclude-st \
  --min-list-days 60 \
  --jobs 4

# 仅缓存指定子集
grid-backtest precache --symbols 000001.SZ,600519.SH,300750.SZ \
  --start 2024-01-01 --end 2024-12-31
```

特性：

- **跳过已覆盖**：依据本地 `_meta.parquet` 索引，`max_date >= end - 5 天` 的标的直接跳过
- **失败隔离**：单只失败不中断整体流程；最终输出失败明细表（前 20 条）
- **限频重试**：串行模式下识别 Tushare `freq` / `rate limit` 类错误，按 2^attempt 秒指数退避
- **可断点续传**：再次执行相同命令会自动跳过已缓存的标的

输出含：

- 进度日志（每 N 只打印一行，`--progress-every` 可调）
- 完成时的汇总表（universe / 已缓存跳过 / 成功写入 / 失败 / 吞吐）

## ## 智能回测（参数优化）

`grid-backtest optimize` 会在指定的搜索空间里自动搜索「收益 + 风险」综合最优的网格参数。

```bash
# 等比网格：在 ratio/num_grids/capital_per_grid 三个维度上做网格搜索
grid-backtest optimize 000001.SZ   --strategy equal_ratio   --search grid   --metric composite   --train-ratio 0.7   --top 10   --jobs 4   --start 2020-01-01 --end 2024-12-31

# 随机搜索 + 单目标（夏普）
grid-backtest optimize 000001.SZ   --strategy equal_ratio   --search random --n-trials 300   --metric sharpe   --start 2020-01-01 --end 2024-12-31

# 自定义权重
grid-backtest optimize 000001.SZ   --strategy dynamic --metric composite   --weights \"sharpe=0.6,total_return=0.2,max_drawdown=0.2\"   --export trials.csv
```

输出包含：

- **最佳参数** + 训练段全套指标
- **Top N 排名表**（按 score 降序）
- **Walk-forward 样本外表现**（默认开启：前 70% 训练、后 30% 验证）
- 可选 `--export <path>` 把全部 trial 落 CSV

在 Python 中使用：

```python
from grid_backtest.optimize import (
    Optimizer, GridSampler, RandomSampler, Objective,
    equal_ratio_space,
)
from grid_backtest.strategy import EqualRatioGrid

opt = Optimizer(
    strategy_cls=EqualRatioGrid,
    space=equal_ratio_space(),
    df=df,                                     # 含 OHLC 的日 K
    sampler=GridSampler(),                     # 或 RandomSampler(space, n_trials=200)
    objective=Objective(metric="composite"), # 默认 sharpe=0.5/return=0.3/max_dd=0.2 加权
    engine_kwargs={"initial_capital": 100_000, "slippage_bps": 1.0},
    fixed_fields={"center_price": float(df.iloc[0]["close"])},
    walk_forward=True, train_ratio=0.7,
    n_jobs=4,
)
res = opt.run()
print(res.best.params, res.best.metrics, res.best.score)
print(res.out_of_sample.metrics)  # 样本外
```

## 注意事项

- 日 K 粒度下无法精确还原日内路径，引擎采用「OHLC 关键点遍历」近似：对每个网格价位，假设价格在 `[open, high, low, close]` 关键点之间单调走一遍，按价格触发顺序撮合
- Tushare `daily` 接口单次最多返回 6000 行；超过需手动分页或调 `pro_bar`
- 本工具仅用于研究，不构成任何投资建议

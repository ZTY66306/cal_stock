"""命令行入口。"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from rich.table import Table

from .config import get_settings
from .data import ParquetCache, TushareClient, TushareError
from .engine import BacktestEngine
from .reporter import console, print_fills, print_metrics
from .strategy import (
    BreakMode,
    BreakoutGrid,
    DynamicGrid,
    EqualRatioGrid,
    EqualStepGrid,
)
from .optimize import (
    GridSampler,
    Objective,
    Optimizer,
    Param,
    RandomSampler,
    STRATEGY_SPACES,
)
from .screen import (
    Screener,
    Universe,
)
from .screen.reporter import export_csv, print_screen
from .precache import Precache, PrecacheReport

logger = logging.getLogger("grid_backtest")


# ---------- 子命令实现 ----------


def _build_strategy(args: argparse.Namespace):
    name = args.strategy
    if name == "equal_ratio":
        return EqualRatioGrid(
            center_price=args.center,
            ratio=args.ratio,
            num_grids=args.grids,
            capital_per_grid=args.per_grid,
        )
    if name == "equal_step":
        return EqualStepGrid(
            center_price=args.center,
            step=args.step,
            num_grids=args.grids,
            capital_per_grid=args.per_grid,
        )
    if name == "dynamic":
        return DynamicGrid(
            method=args.method,
            lookback=args.lookback,
            atr_mult=args.atr_mult,
            band_mult=args.band_mult,
            num_grids=args.grids,
            capital_per_grid=args.per_grid,
            center_ma=args.center_ma,
        )
    if name == "breakout":
        return BreakoutGrid(
            center_price=args.center,
            ratio=args.ratio,
            num_grids=args.grids,
            capital_per_grid=args.per_grid,
            break_outside=args.break_outside,
            on_break=BreakMode(args.on_break),
        )
    raise SystemExit(f"未知策略：{name}")


def cmd_fetch(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not settings.tushare_token and not args.no_token_check:
        console.print("[red]未配置 TUSHARE_TOKEN，请先在 .env 中设置。[/red]")
        return 1
    client = TushareClient(token=settings.tushare_token)
    cache = ParquetCache(cache_dir=settings.cache_dir, client=client)
    df = cache.load_or_fetch(
        ts_code=args.ts_code,
        start_date=args.start,
        end_date=args.end,
        adj=args.adj,
        asset=args.asset,
    )
    console.print(f"[green]已缓存[/green] {args.ts_code}: {len(df)} 条, "
                  f"{df['trade_date'].min().date()} ~ {df['trade_date'].max().date()}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    settings = get_settings()
    cache = ParquetCache(cache_dir=settings.cache_dir)
    df = cache.load_or_fetch(
        ts_code=args.ts_code,
        start_date=args.start,
        end_date=args.end,
        adj=args.adj,
        asset=args.asset,
    )

    # 中心价缺省时取回测区间首日收盘
    if args.center is None:
        args.center = float(df.iloc[0]["close"])

    strategy = _build_strategy(args)
    engine = BacktestEngine(
        strategy=strategy,
        initial_capital=args.capital,
        commission_rate=args.commission_rate,
        stamp_tax=args.stamp_tax,
        slippage_bps=args.slippage,
    )
    result = engine.run(df)

    print_metrics(result, ts_code=args.ts_code, strategy_name=strategy.name)
    if args.show_fills:
        print_fills(result, limit=args.fill_limit)
    if args.plot:
        out = Path(args.plot) if args.plot not in (True, "show") else None
        from .reporter import plot_equity

        plot_equity(result, args.ts_code, path=str(out) if out else None)
    return 0


def cmd_list_cache(args: argparse.Namespace) -> int:
    settings = get_settings()
    cache = ParquetCache(cache_dir=settings.cache_dir)
    meta = cache.list_cached(freq="D")
    if meta.empty:
        console.print("[yellow]缓存为空[/yellow]")
        return 0
    from rich.table import Table

    table = Table(title=f"已缓存标的 (dir={settings.cache_dir})")
    for c in ("ts_code", "min_date", "max_date", "rows"):
        table.add_column(c)
    for _, row in meta.iterrows():
        table.add_row(
            row["ts_code"],
            str(pd.Timestamp(row["min_date"]).date()),
            str(pd.Timestamp(row["max_date"]).date()),
            str(int(row["rows"])),
        )
    console.print(table)
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    """智能搜索最优参数。"""
    settings = get_settings()
    cache = ParquetCache(cache_dir=settings.cache_dir)
    df = cache.load_or_fetch(
        ts_code=args.ts_code,
        start_date=args.start,
        end_date=args.end,
        adj=args.adj,
        asset=args.asset,
    )

    # 中心价缺省时取首日收盘
    center = args.center if args.center is not None else float(df.iloc[0]["close"])

    # 选策略类
    strategy_cls = {
        "equal_ratio": EqualRatioGrid,
        "equal_step": EqualStepGrid,
        "dynamic": DynamicGrid,
        "breakout": BreakoutGrid,
    }[args.strategy]

    # 取搜索空间
    space = STRATEGY_SPACES[args.strategy]()

    # 大空间提醒
    if args.search == "grid":
        g = GridSampler(space)
        if len(g) > 500:
            console.print(
                f"[yellow]提示：当前网格搜索将产生 {len(g)} 组参数，"
                f"建议改用 --search random[/yellow]"
            )

    # 选采样器
    if args.search == "grid":
        sampler = GridSampler(space)
    else:
        sampler = RandomSampler(space, n_trials=args.n_trials, seed=args.seed)

    # 解析权重
    weights = None
    if args.metric == "composite":
        from .optimize.objective import DEFAULT_WEIGHTS

        if args.weights:
            try:
                weights = {}
                for tok in args.weights.split(","):
                    k, v = tok.split("=")
                    weights[k.strip()] = float(v)
            except ValueError:
                console.print("[red]--weights 格式应为 k1=v1,k2=v2[/red]")
                return 4
        else:
            weights = dict(DEFAULT_WEIGHTS)

    objective = Objective(metric=args.metric, weights=weights, min_trades=args.min_trades)

    console.print(
        f"[bold]智能回测[/bold]  标的={args.ts_code}  策略={args.strategy}  "
        f"采样={args.search}  目标={objective.explain()}  "
        f"walk_forward={not args.no_walk_forward}  trials={len(sampler)}"
    )

    fixed_fields: dict = {"center_price": center}
    # breakout 策略额外需要 on_break
    if args.strategy == "breakout":
        fixed_fields["on_break"] = BreakMode(args.on_break)

    opt = Optimizer(
        strategy_cls=strategy_cls,
        space=space,
        df=df,
        sampler=sampler,
        objective=objective,
        engine_kwargs={
            "initial_capital": args.capital,
            "commission_rate": args.commission_rate,
            "stamp_tax": args.stamp_tax,
            "slippage_bps": args.slippage,
        },
        fixed_fields=fixed_fields,
        walk_forward=not args.no_walk_forward,
        train_ratio=args.train_ratio,
        top_n=args.top,
        n_jobs=args.jobs,
    )
    res = opt.run()

    # 输出：最佳参数
    console.print()
    from rich.table import Table

    best_table = Table(title=f"最佳参数 · {args.ts_code} · {args.strategy}")
    best_table.add_column("字段", style="bold cyan")
    best_table.add_column("值", justify="right")
    for k, v in res.best.params.items():
        if isinstance(v, float):
            best_table.add_row(k, f"{v:.4f}")
        else:
            best_table.add_row(k, str(v))
    for k, v in res.best.metrics.items():
        best_table.add_row(f"[dim]metric: {k}[/dim]", f"[dim]{v:.4f}[/dim]")
    best_table.add_row("[bold]score[/bold]", f"[bold]{res.best.score:.4f}[/bold]")
    console.print(best_table)

    # 输出：Top N
    if args.top > 1 and len(res.top_n) > 1:
        top_table = Table(title=f"Top {len(res.top_n)} 排名")
        cols = list(res.top_n[0].params.keys()) + ["sharpe", "return", "max_dd", "score"]
        for c in cols:
            top_table.add_column(c, justify="right")
        for tr in res.top_n:
            row = []
            for c in cols[:-4]:
                v = tr.params[c]
                row.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            row.append(f"{tr.metrics.get('sharpe', 0):.2f}")
            row.append(f"{tr.metrics.get('total_return', 0) * 100:.2f}%")
            row.append(f"{tr.metrics.get('max_drawdown', 0) * 100:.2f}%")
            row.append(f"{tr.score:.3f}")
            top_table.add_row(*row)
        console.print(top_table)

    # 样本外
    if res.out_of_sample is not None:
        console.print()
        oos = res.out_of_sample
        oos_table = Table(title="Walk-forward 样本外表现（test 段）")
        oos_table.add_column("指标", style="bold cyan")
        oos_table.add_column("值", justify="right")
        for k, v in oos.metrics.items():
            oos_table.add_row(k, f"{v:.4f}")
        console.print(oos_table)

    # 导出
    if args.export:
        res.trials_df.to_csv(args.export, index=False)
        console.print(f"[green]已导出 {len(res.trials_df)} 条 trial 到 {args.export}[/green]")

    return 0


def cmd_screen(args: argparse.Namespace) -> int:
    """从全 A / 子集里按技术因子或网格策略回测得分选股。"""
    settings = get_settings()
    if not settings.tushare_token and not args.no_token_check:
        console.print("[red]未配置 TUSHARE_TOKEN，请先在 .env 中设置。[/red]")
        return 1

    client = TushareClient(token=settings.tushare_token)
    cache = ParquetCache(cache_dir=settings.cache_dir, client=client)

    # 1. 构造 universe
    if args.symbols:
        # argparse 不会自动 split，逗号分隔字符串需手动拆
        codes = [s.strip() for s in args.symbols.split(",") if s.strip()]
        universe = Universe.from_list(codes)
    else:
        try:
            universe = Universe.from_tushare(client, list_status="L")
        except TushareError as e:
            console.print(f"[red]{e}[/red]")
            return 2

    n0 = len(universe)
    if args.exclude_st:
        universe = universe.exclude_st()
    if args.markets:
        universe = universe.by_market(args.markets.split(","))
    if args.exchanges:
        universe = universe.by_exchange(args.exchanges.split(","))
    if args.industries:
        universe = universe.by_industry(args.industries.split(","))
    universe = universe.min_list_days(args.min_list_days, pd.Timestamp(args.end))

    console.print(
        f"[bold]选股[/bold]  universe={n0} → 过滤后={len(universe)}  mode={args.mode}  "
        f"区间=[{args.start}, {args.end}]"
    )
    if len(universe) == 0:
        console.print("[yellow]过滤后 universe 为空，请放宽过滤条件[/yellow]")
        return 0

    # 2. 选 strategy（用于 strategy / both 模式）
    strategy_cls = None
    strategy_params: dict = {}
    fixed_fields: dict = {}
    if args.mode in ("strategy", "both"):
        strategy_cls = {
            "equal_ratio": EqualRatioGrid,
            "equal_step": EqualStepGrid,
            "dynamic": DynamicGrid,
            "breakout": BreakoutGrid,
        }[args.strategy]
        # 默认参数 + 命令行覆盖
        defaults = {
            "equal_ratio": {"ratio": 0.03, "num_grids": 10, "capital_per_grid": 10_000.0},
            "equal_step":  {"step": 0.5, "num_grids": 10, "capital_per_grid": 10_000.0},
            "dynamic":     {"method": "atr", "lookback": 20, "atr_mult": 2.0,
                            "num_grids": 8, "capital_per_grid": 10_000.0, "center_ma": 20},
            "breakout":    {"ratio": 0.03, "num_grids": 10, "capital_per_grid": 10_000.0,
                            "break_outside": 2, "on_break": BreakMode(args.on_break)},
        }
        strategy_params = dict(defaults[args.strategy])
        if args.strategy_params:
            try:
                for tok in args.strategy_params.split(","):
                    k, v = tok.split("=")
                    k = k.strip()
                    if k in strategy_params:
                        old = strategy_params[k]
                        strategy_params[k] = type(old)(v)
                    else:
                        strategy_params[k] = v
            except ValueError:
                console.print("[red]--strategy-params 格式应为 k1=v1,k2=v2[/red]")
                return 4
        # center_price 走动态注入（每只股票首日收盘），不进 strategy_params
        # breakout 的 on_break 已是枚举，保留在 strategy_params
        if args.strategy == "breakout":
            fixed_fields["on_break"] = strategy_params.pop("on_break")

    screener = Screener(
        universe=universe,
        cache=cache,
        start=pd.Timestamp(args.start),
        end=pd.Timestamp(args.end),
        mode=args.mode,
        strategy_cls=strategy_cls,
        strategy_params=strategy_params,
        fixed_fields=fixed_fields,
        engine_kwargs={
            "initial_capital": args.capital,
            "commission_rate": args.commission_rate,
            "stamp_tax": args.stamp_tax,
            "slippage_bps": args.slippage,
        },
        min_avg_amount=args.min_avg_amount if args.min_avg_amount > 0 else None,
        min_trades=args.min_trades,
        n_jobs=args.jobs,
    )
    res = screener.run()

    print_screen(res, top=args.top)
    if args.export:
        export_csv(res, args.export)
    return 0


def cmd_precache(args: argparse.Namespace) -> int:
    """批量预缓存全市场（或子集）日线到本地 Parquet。"""
    settings = get_settings()
    if not settings.tushare_token and not args.no_token_check:
        console.print("[red]未配置 TUSHARE_TOKEN，请先在 .env 中设置。[/red]")
        return 1

    client = TushareClient(token=settings.tushare_token)
    cache = ParquetCache(cache_dir=settings.cache_dir, client=client)

    # 1. 构造 universe
    if args.symbols:
        codes = [s.strip() for s in args.symbols.split(",") if s.strip()]
        universe = Universe.from_list(codes)
    else:
        try:
            universe = Universe.from_tushare(client, list_status="L")
        except TushareError as e:
            console.print(f"[red]{e}[/red]")
            return 2

    n0 = len(universe)
    if args.exclude_st:
        universe = universe.exclude_st()
    if args.markets:
        universe = universe.by_market(args.markets.split(","))
    if args.exchanges:
        universe = universe.by_exchange(args.exchanges.split(","))
    if args.industries:
        universe = universe.by_industry(args.industries.split(","))
    universe = universe.min_list_days(args.min_list_days, pd.Timestamp(args.end))

    console.print(
        f"[bold]预缓存[/bold]  universe={n0} → 过滤后={len(universe)}  "
        f"区间=[{args.start}, {args.end}]  jobs={args.jobs}"
    )
    if len(universe) == 0:
        console.print("[yellow]过滤后 universe 为空，请放宽过滤条件[/yellow]")
        return 0

    # 2. 进度回调（每 50 只打印一行）
    counter = {"done": 0, "last_print": 0}

    def on_progress(done: int, total: int, code: str, ok: bool, err: str | None) -> None:
        counter["done"] = done
        if done - counter["last_print"] >= args.progress_every or done == total:
            counter["last_print"] = done
            mark = "[green]✓[/green]" if ok else "[red]✗[/red]"
            detail = "" if ok else f"  ({err[:60] if err else ''})"
            console.print(f"  [{done}/{total}] {mark} {code}{detail}")

    pc = Precache(
        universe=universe,
        cache=cache,
        start=pd.Timestamp(args.start),
        end=pd.Timestamp(args.end),
        jobs=args.jobs,
        retry=args.retry,
        progress_cb=on_progress,
    )
    report = pc.run()

    # 3. 汇总
    console.print()
    summary_table = Table(title=f"预缓存完成 · 耗时 {report.elapsed_sec:.1f}s")
    summary_table.add_column("指标", style="bold cyan")
    summary_table.add_column("值", justify="right")
    summary_table.add_row("universe", str(report.n_total))
    summary_table.add_row("已缓存跳过", f"[green]{report.n_skipped}[/green]")
    summary_table.add_row("成功写入", f"[green]{report.n_done}[/green]")
    summary_table.add_row("失败", f"[red]{report.n_failed}[/red]")
    summary_table.add_row("吞吐", f"{report.n_done / max(report.elapsed_sec, 1e-3):.2f} 只/秒")
    console.print(summary_table)

    if report.failures:
        fail_table = Table(title=f"失败明细（前 {min(20, len(report.failures))} 条）")
        fail_table.add_column("ts_code", style="bold")
        fail_table.add_column("错误", overflow="fold")
        for code, err in report.failures[:20]:
            fail_table.add_row(code, err[:120])
        console.print(fail_table)
        if len(report.failures) > 20:
            console.print(f"[dim]… 其余 {len(report.failures) - 20} 条省略[/dim]")
    return 0


# ---------- argparse ----------


def _add_data_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("ts_code", help="如 000001.SZ / 600519.SH")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--adj", choices=["qfq", "hfq", "不复权"], default="不复权")
    p.add_argument("--asset", default="E", help="E=股票 I=指数 FD=基金")


def _add_strategy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--strategy",
        required=True,
        choices=["equal_ratio", "equal_step", "dynamic", "breakout"],
    )
    p.add_argument("--center", type=float, default=None, help="中心价；缺省=首日收盘")
    p.add_argument("--grids", type=int, default=10, help="上下各挂的档数")
    p.add_argument("--per-grid", type=float, default=10_000.0, help="每档分配资金")
    p.add_argument("--ratio", type=float, default=0.03, help="等比/突破 步长比例")
    p.add_argument("--step", type=float, default=0.5, help="等差 价差")
    p.add_argument("--method", choices=["atr", "boll"], default="atr")
    p.add_argument("--lookback", type=int, default=20)
    p.add_argument("--atr-mult", type=float, default=2.0)
    p.add_argument("--band-mult", type=float, default=2.0)
    p.add_argument("--center-ma", type=int, default=20)
    p.add_argument("--break-outside", type=int, default=2)
    p.add_argument("--on-break", choices=[m.value for m in BreakMode], default="stop")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grid-backtest",
        description="基于 Tushare 的网格交易回测工具",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="下载/刷新行情缓存")
    _add_data_args(p_fetch)
    p_fetch.add_argument("--no-token-check", action="store_true")
    p_fetch.set_defaults(func=cmd_fetch)

    p_bt = sub.add_parser("backtest", help="运行回测")
    _add_data_args(p_bt)
    _add_strategy_args(p_bt)
    p_bt.add_argument("--capital", type=float, default=100_000.0)
    p_bt.add_argument("--commission-rate", type=float, default=0.00025)
    p_bt.add_argument("--stamp-tax", type=float, default=0.0005)
    p_bt.add_argument("--slippage", type=float, default=1.0, help="滑点 bp")
    p_bt.add_argument("--show-fills", action="store_true")
    p_bt.add_argument("--fill-limit", type=int, default=20)
    p_bt.add_argument(
        "--plot",
        nargs="?",
        const="show",
        default=None,
        help="附带图表，传入路径则保存到文件",
    )
    p_bt.set_defaults(func=cmd_backtest)

    p_ls = sub.add_parser("list-cache", help="查看已缓存的标的")
    p_ls.set_defaults(func=cmd_list_cache)

    p_opt = sub.add_parser("optimize", help="智能搜索最优网格参数")
    _add_data_args(p_opt)
    p_opt.add_argument(
        "--strategy",
        required=True,
        choices=["equal_ratio", "equal_step", "dynamic", "breakout"],
    )
    p_opt.add_argument("--center", type=float, default=None, help="中心价；缺省=首日收盘")
    p_opt.add_argument("--capital", type=float, default=100_000.0)
    p_opt.add_argument("--commission-rate", type=float, default=0.00025)
    p_opt.add_argument("--stamp-tax", type=float, default=0.0005)
    p_opt.add_argument("--slippage", type=float, default=1.0, help="滑点 bp")
    p_opt.add_argument(
        "--search", choices=["grid", "random"], default="grid", help="搜索方式"
    )
    p_opt.add_argument("--n-trials", type=int, default=200, help="random 模式的采样数")
    p_opt.add_argument("--seed", type=int, default=None, help="random 模式随机种子")
    p_opt.add_argument(
        "--metric",
        choices=[
            "composite",
            "sharpe",
            "total_return",
            "annualized_return",
            "max_drawdown",
            "win_rate",
        ],
        default="composite",
        help="优化目标",
    )
    p_opt.add_argument(
        "--weights",
        default=None,
        help="composite 模式下的权重，如 sharpe=0.5,total_return=0.3,max_drawdown=0.2",
    )
    p_opt.add_argument("--min-trades", type=int, default=5, help="成交笔数下限")
    p_opt.add_argument("--no-walk-forward", action="store_true", help="关闭 train/test 拆分")
    p_opt.add_argument("--train-ratio", type=float, default=0.7, help="walk-forward 训练段比例")
    p_opt.add_argument("--top", type=int, default=10, help="结果展示的 Top N")
    p_opt.add_argument("--jobs", type=int, default=1, help="并行进程数")
    p_opt.add_argument("--on-break", choices=[m.value for m in BreakMode], default="stop")
    p_opt.add_argument("--export", default=None, help="导出全部 trial 到 CSV")
    p_opt.set_defaults(func=cmd_optimize)

    p_screen = sub.add_parser("screen", help="从全 A / 子集里按因子或策略回测得分选股")
    p_screen.add_argument("--start", default="2024-01-01")
    p_screen.add_argument("--end", default="2024-12-31")
    p_screen.add_argument("--no-token-check", action="store_true")
    p_screen.add_argument("--mode", choices=["factor", "strategy", "both"], default="factor")
    p_screen.add_argument("--markets", default="主板,创业板,科创板",
                          help="按 market 字段过滤；逗号分隔；空串=不过滤")
    p_screen.add_argument("--exchanges", default=None,
                          help="按 exchange 字段过滤（SSE/SZSE/BSE），逗号分隔")
    p_screen.add_argument("--industries", default=None, help="行业过滤，逗号分隔")
    p_screen.add_argument("--exclude-st", action="store_true")
    p_screen.add_argument("--min-list-days", type=int, default=60, help="上市满 N 天")
    p_screen.add_argument("--min-avg-amount", type=float, default=0.0,
                          help="最近 20 日成交额均值下限（元）；0=不过滤")
    p_screen.add_argument("--symbols", default=None,
                          help="指定 ts_code 列表（逗号分隔）；不走 stock_basic")
    p_screen.add_argument("--top", type=int, default=20)
    p_screen.add_argument("--strategy", default="equal_ratio",
                          choices=["equal_ratio", "equal_step", "dynamic", "breakout"])
    p_screen.add_argument("--strategy-params", default=None,
                          help="如 ratio=0.03,num_grids=10,capital_per_grid=10000")
    p_screen.add_argument("--on-break", choices=[m.value for m in BreakMode], default="stop")
    p_screen.add_argument("--capital", type=float, default=100_000.0)
    p_screen.add_argument("--commission-rate", type=float, default=0.00025)
    p_screen.add_argument("--stamp-tax", type=float, default=0.0005)
    p_screen.add_argument("--slippage", type=float, default=1.0, help="滑点 bp")
    p_screen.add_argument("--min-trades", type=int, default=5)
    p_screen.add_argument("--jobs", type=int, default=1)
    p_screen.add_argument("--export", default=None, help="全量结果 CSV 路径")
    p_screen.set_defaults(func=cmd_screen)

    p_pc = sub.add_parser("precache", help="批量预缓存全市场（或子集）日线")
    p_pc.add_argument("--start", default="2024-01-01")
    p_pc.add_argument("--end", default="2024-12-31")
    p_pc.add_argument("--no-token-check", action="store_true")
    p_pc.add_argument("--markets", default="主板,创业板,科创板",
                      help="按 market 字段过滤；空串=不过滤")
    p_pc.add_argument("--exchanges", default=None, help="按 exchange 过滤，逗号分隔")
    p_pc.add_argument("--industries", default=None, help="行业过滤，逗号分隔")
    p_pc.add_argument("--exclude-st", action="store_true")
    p_pc.add_argument("--min-list-days", type=int, default=60, help="上市满 N 天")
    p_pc.add_argument("--symbols", default=None,
                      help="指定 ts_code 列表；跳过 stock_basic")
    p_pc.add_argument("--jobs", type=int, default=1, help="并行进程数")
    p_pc.add_argument("--retry", type=int, default=3, help="单标的失败重试次数")
    p_pc.add_argument("--progress-every", type=int, default=50, help="每 N 只打印一行进度")
    p_pc.set_defaults(func=cmd_precache)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except TushareError as e:
        console.print(f"[red]Tushare 错误：{e}[/red]")
        return 2
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        return 3


if __name__ == "__main__":
    sys.exit(main())

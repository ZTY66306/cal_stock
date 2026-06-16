"""允许 `python -m grid_backtest ...` 调用。"""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

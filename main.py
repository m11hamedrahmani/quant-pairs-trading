"""
main.py
-------
Entry point: run the full pairs trading pipeline end-to-end.

Usage
-----
    python main.py

Edit the CONFIG section below to change the pair, dates, or thresholds.
For an interactive version, run:  streamlit run app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.data_loader import load_pair, DataError
from src.pipeline import BacktestConfig, run_backtest
from src.backtest import print_metrics, plot_results

# ── CONFIG ────────────────────────────────────────────────────────────────────
TICKER1 = "GS"          # Goldman Sachs
TICKER2 = "MS"          # Morgan Stanley
START   = "2018-01-01"
END     = "2024-01-01"

ZSCORE_WINDOW      = 60    # rolling window for z-score (trading days)
ENTRY_THRESHOLD    = 2.0
EXIT_THRESHOLD     = 0.5
STOP_THRESHOLD     = 3.5

TRAIN_FRAC = 0.5    # fit the hedge ratio on the first 50% of days, trade the rest (0 = in-sample)
COST_BPS   = 0.0    # transaction cost per dollar traded, in basis points
# ─────────────────────────────────────────────────────────────────────────────


def main():
    config = BacktestConfig(
        zscore_window=ZSCORE_WINDOW,
        entry_threshold=ENTRY_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        stop_threshold=STOP_THRESHOLD,
        train_frac=TRAIN_FRAC,
        cost_bps=COST_BPS,
    )

    print(f"\n[1/3] Loading data for {TICKER1} and {TICKER2} ({START} → {END})...")
    try:
        prices = load_pair(TICKER1, TICKER2, START, END)
    except DataError as exc:
        sys.exit(f"  ✗ {exc}")
    print(f"      {len(prices)} trading days loaded.\n")

    print("[2/3] Fitting and backtesting...")
    try:
        result = run_backtest(prices, config)
    except ValueError as exc:
        sys.exit(f"  ✗ {exc}")

    t1, t2 = result.ticker1, result.ticker2
    if result.train_end is not None:
        print(f"      Fitting period : {prices.index[0]:%Y-%m-%d} → {result.train_end:%Y-%m-%d}")
        print(f"      Trading period : {result.signals.index[0]:%Y-%m-%d} → {result.signals.index[-1]:%Y-%m-%d}")
    print(f"      Coint p-value  : {result.coint['pvalue']:.4f}")
    print(f"      Hedge ratio    : {result.hedge_ratio:.4f}")
    print(f"      ADF p-value    : {result.adf_fit['pvalue']:.4f} (fitting period)")
    if result.adf_trade is not None:
        print(f"      ADF p-value    : {result.adf_trade['pvalue']:.4f} (trading period)")

    signals = result.signals
    print(f"      Long entries   : {(signals['signal'] == 'entry_long').sum()}")
    print(f"      Short entries  : {(signals['signal'] == 'entry_short').sum()}")
    print(f"      Stops hit      : {(signals['signal'] == 'stop').sum()}\n")

    for warning in result.warnings:
        print(f"  ⚠  {warning}")

    print("\n[3/3] Performance metrics (trading period):")
    print_metrics(result.metrics, t1, t2)

    print("Generating chart...")
    plot_results(
        prices=prices,
        spread=result.spread,
        zscore=result.zscore,
        signals=signals,
        pnl=result.pnl,
        ticker1=t1,
        ticker2=t2,
        save_path="results/strategy_chart.png",
        zscore_window=config.zscore_window,
        entry_threshold=config.entry_threshold,
        exit_threshold=config.exit_threshold,
        stop_threshold=config.stop_threshold,
        train_end=result.train_end,
    )


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()

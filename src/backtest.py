"""
backtest.py
-----------
Performance analytics and visualisation for the pairs trading strategy.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ── Performance metrics ──────────────────────────────────────────────────────

def sharpe_ratio(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Annualised Sharpe ratio (risk-free rate = 0)."""
    if pnl.std() == 0:
        return 0.0
    return (pnl.mean() / pnl.std()) * np.sqrt(periods_per_year)


def max_drawdown(pnl: pd.Series) -> float:
    """Maximum drawdown of the cumulative P&L curve."""
    cum = pnl.cumsum()
    rolling_max = cum.cummax()
    drawdown = cum - rolling_max
    return drawdown.min()


def win_rate(pnl: pd.Series, in_market: pd.Series = None) -> float:
    """
    Fraction of in-market days with positive P&L.

    Days with no position are excluded: counting them would treat every
    flat day as a loss. ``in_market`` is a boolean mask of the days a
    position was held; without it, days with non-zero P&L are used.
    """
    if in_market is None:
        in_market = pnl != 0
    held = pnl[in_market.reindex(pnl.index, fill_value=False)]
    if len(held) == 0:
        return float("nan")
    return (held > 0).sum() / len(held)


def compute_metrics(pnl: pd.Series, positions: pd.Series = None, trades: pd.DataFrame = None) -> dict:
    """
    Aggregate all performance metrics into a single dictionary.

    Parameters
    ----------
    pnl       : daily strategy P&L
    positions : optional daily position (+1 / -1 / 0), held from that day's close.
                Used to find the days a position was held.
    trades    : optional trade list from ``strategy.extract_trades``.

    Returns
    -------
    dict with keys:
        total_pnl, annualised_sharpe, max_drawdown, win_rate, num_days,
        avg_daily_pnl, days_in_market, exposure,
        and, when ``trades`` is given: num_trades, trade_win_rate
    """
    in_market = None
    if positions is not None:
        in_market = positions.shift(1, fill_value=0).reindex(pnl.index, fill_value=0) != 0
    days_in_market = int(in_market.sum()) if in_market is not None else int((pnl != 0).sum())

    metrics = {
        "total_pnl": pnl.sum(),
        "annualised_sharpe": sharpe_ratio(pnl),
        "max_drawdown": max_drawdown(pnl),
        "win_rate": win_rate(pnl, in_market),
        "num_days": len(pnl),
        "avg_daily_pnl": pnl.mean(),
        "days_in_market": days_in_market,
        "exposure": days_in_market / len(pnl) if len(pnl) else float("nan"),
    }

    if trades is not None:
        closed = trades[trades["exit_reason"] != "open"]
        metrics["num_trades"] = len(trades)
        metrics["trade_win_rate"] = (closed["pnl"] > 0).mean() if len(closed) else float("nan")

    return metrics


def print_metrics(metrics: dict, ticker1: str = "S1", ticker2: str = "S2") -> None:
    """Pretty-print strategy performance metrics."""
    print(f"\n{'='*50}")
    print(f"  Pairs Trading Strategy: {ticker1} / {ticker2}")
    print(f"{'='*50}")
    print(f"  Total P&L            : {metrics['total_pnl']:.4f}")
    print(f"  Annualised Sharpe    : {metrics['annualised_sharpe']:.3f}")
    print(f"  Max Drawdown         : {metrics['max_drawdown']:.4f}")
    print(f"  Win Rate (days held) : {metrics['win_rate']:.1%}")
    if "trade_win_rate" in metrics:
        print(f"  Trades               : {metrics['num_trades']}")
        print(f"  Win Rate (trades)    : {metrics['trade_win_rate']:.1%}")
    print(f"  Trading Days         : {metrics['num_days']}")
    print(f"  Time in Market       : {metrics['exposure']:.1%}")
    print(f"  Avg Daily P&L        : {metrics['avg_daily_pnl']:.6f}")
    print(f"{'='*50}\n")


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_results(
    prices: pd.DataFrame,
    spread: pd.Series,
    zscore: pd.Series,
    signals: pd.DataFrame,
    pnl: pd.Series,
    ticker1: str,
    ticker2: str,
    save_path: str = None,
    zscore_window: int = 60,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 3.5,
    train_end=None,
) -> None:
    """
    Four-panel chart:
      1. Normalised prices of the two assets
      2. Spread with rolling mean ± 1 std band
      3. Z-score with entry/exit thresholds and trade signals
      4. Cumulative P&L

    Threshold lines and the rolling band use the values passed in. When
    ``train_end`` is given, the fitting period is shaded on the first three panels.
    """
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)
    fig.suptitle(
        f"Pairs Trading Strategy: {ticker1} / {ticker2}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ── Panel 1: Normalised prices ──
    ax1 = axes[0]
    norm = prices / prices.iloc[0] * 100
    ax1.plot(norm.index, norm.iloc[:, 0], label=ticker1, color="#1f77b4", linewidth=1.2)
    ax1.plot(norm.index, norm.iloc[:, 1], label=ticker2, color="#ff7f0e", linewidth=1.2)
    ax1.set_ylabel("Normalised Price (base 100)")
    ax1.set_title("Asset Prices")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Spread ──
    ax2 = axes[1]
    roll_mean = spread.rolling(zscore_window).mean()
    roll_std = spread.rolling(zscore_window).std()
    ax2.plot(spread.index, spread, label="Spread", color="#2ca02c", linewidth=1.0)
    ax2.plot(roll_mean.index, roll_mean, color="black", linewidth=1.0, linestyle="--", label="Rolling Mean")
    ax2.fill_between(
        spread.index,
        (roll_mean - roll_std),
        (roll_mean + roll_std),
        alpha=0.15,
        color="gray",
        label="±1 Std",
    )
    ax2.set_ylabel("Log Spread")
    ax2.set_title(f"Spread with {zscore_window}-day Rolling Mean ± 1 Std")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: Z-score + signals ──
    ax3 = axes[2]
    ax3.plot(zscore.index, zscore, label="Z-score", color="#9467bd", linewidth=1.0)
    ax3.axhline(entry_threshold,  color="red",   linestyle="--", linewidth=0.9, label=f"Entry ±{entry_threshold:g}")
    ax3.axhline(-entry_threshold, color="red",   linestyle="--", linewidth=0.9)
    ax3.axhline(exit_threshold,   color="green", linestyle=":",  linewidth=0.9, label=f"Exit ±{exit_threshold:g}")
    ax3.axhline(-exit_threshold,  color="green", linestyle=":",  linewidth=0.9)
    ax3.axhline(stop_threshold,   color="black", linestyle="-.", linewidth=0.9, label=f"Stop ±{stop_threshold:g}")
    ax3.axhline(-stop_threshold,  color="black", linestyle="-.", linewidth=0.9)
    ax3.axhline(0,    color="gray",  linestyle="-",  linewidth=0.5)

    # Plot entry/exit markers
    entries_long  = signals[signals["signal"] == "entry_long"].index
    entries_short = signals[signals["signal"] == "entry_short"].index
    exits         = signals[signals["signal"].isin(["exit", "stop"])].index

    ax3.scatter(entries_long,  zscore.reindex(entries_long),  marker="^", color="blue",  s=40, zorder=5, label="Long Entry")
    ax3.scatter(entries_short, zscore.reindex(entries_short), marker="v", color="red",   s=40, zorder=5, label="Short Entry")
    ax3.scatter(exits,         zscore.reindex(exits),         marker="x", color="black", s=40, zorder=5, label="Exit/Stop")

    ax3.set_ylabel("Z-score")
    ax3.set_title("Z-score and Trade Signals")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.grid(True, alpha=0.3)

    # ── Panel 4: Cumulative P&L ──
    ax4 = axes[3]
    cum_pnl = pnl.cumsum()
    ax4.plot(cum_pnl.index, cum_pnl, label="Cumulative P&L", color="#d62728", linewidth=1.5)
    ax4.axhline(0, color="black", linewidth=0.6)
    ax4.fill_between(cum_pnl.index, cum_pnl, 0, where=(cum_pnl >= 0), alpha=0.2, color="green")
    ax4.fill_between(cum_pnl.index, cum_pnl, 0, where=(cum_pnl < 0),  alpha=0.2, color="red")
    ax4.set_ylabel("Cumulative P&L (log spread units)")
    ax4.set_title("Strategy Cumulative P&L")
    ax4.legend(loc="upper left")
    ax4.grid(True, alpha=0.3)

    if train_end is not None:
        for ax in (ax1, ax2, ax3):
            ax.axvspan(prices.index[0], train_end, color="gray", alpha=0.08, label="_nolegend_")
            ax.axvline(train_end, color="gray", linestyle="--", linewidth=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Chart saved to {save_path}")
    else:
        plt.show()

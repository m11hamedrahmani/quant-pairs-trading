"""
pipeline.py
-----------
The full backtest as one function, shared by the command line (main.py)
and the web app (app.py).

Out-of-sample testing
---------------------
Fitting the hedge ratio on the same data the strategy then trades on lets
the backtest see the future. With ``train_frac`` > 0 the sample is split:

  - fitting period : the first ``train_frac`` of the days. The cointegration
                     test and the hedge ratio use these days only.
  - trading period : the rest. Signals, P&L and metrics cover these days only.

The rolling z-score only looks backwards, so the trading period can use the
end of the fitting period as its warm-up. ``train_frac = 0`` fits and trades
on the whole sample (the original in-sample backtest).
"""

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.cointegration import test_cointegration, compute_spread, compute_zscore, adf_test
from src.strategy import generate_signals, compute_returns, trading_costs, extract_trades
from src.backtest import compute_metrics

MIN_FIT_DAYS = 60
MIN_TRADE_DAYS = 20


@dataclass
class BacktestConfig:
    zscore_window: int = 60       # rolling window for z-score (trading days)
    entry_threshold: float = 2.0
    exit_threshold: float = 0.5
    stop_threshold: float = 3.5
    train_frac: float = 0.5       # share of days used to fit; 0 = fit and trade on everything
    cost_bps: float = 0.0         # cost per dollar traded, in basis points

    def validate(self) -> None:
        if self.zscore_window < 2:
            raise ValueError("The z-score window must be at least 2 days.")
        if not 0 <= self.exit_threshold < self.entry_threshold < self.stop_threshold:
            raise ValueError(
                "Thresholds must satisfy 0 ≤ exit < entry < stop "
                f"(got exit {self.exit_threshold:g}, entry {self.entry_threshold:g}, "
                f"stop {self.stop_threshold:g})."
            )
        if not 0 <= self.train_frac < 1:
            raise ValueError("The fitting share must be between 0 and 1 (exclusive of 1).")
        if self.cost_bps < 0:
            raise ValueError("Trading costs cannot be negative.")


@dataclass
class BacktestResult:
    ticker1: str
    ticker2: str
    config: BacktestConfig
    prices: pd.DataFrame          # full sample
    train_end: Optional[pd.Timestamp]  # last fitting day; None when in-sample
    coint: dict                   # Engle-Granger result on the fitting period
    adf_fit: dict                 # ADF on the spread over the fitting period
    adf_trade: Optional[dict]     # ADF on the spread over the trading period (None when in-sample)
    spread: pd.Series             # full sample, using the fitted hedge ratio
    zscore: pd.Series             # full sample
    signals: pd.DataFrame         # trading period
    pnl: pd.Series                # trading period, net of costs
    gross_pnl: pd.Series          # trading period, before costs
    costs: pd.Series              # trading period
    trades: pd.DataFrame
    metrics: dict
    warnings: list = field(default_factory=list)

    @property
    def hedge_ratio(self) -> float:
        return self.coint["hedge_ratio"]


def run_backtest(prices: pd.DataFrame, config: BacktestConfig = None) -> BacktestResult:
    """
    Run the pairs trading backtest on a two-column price DataFrame.

    The first column is S1, the second S2. Raises ValueError with a readable
    message when the settings or the data cannot produce a backtest.
    """
    config = config or BacktestConfig()
    config.validate()

    if prices.shape[1] != 2:
        raise ValueError("Expected prices for exactly two tickers.")
    prices = prices.dropna()
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive to take logs.")
    ticker1, ticker2 = prices.columns

    n = len(prices)
    in_sample = config.train_frac == 0
    n_fit = n if in_sample else int(n * config.train_frac)

    if n_fit < MIN_FIT_DAYS:
        raise ValueError(
            f"Only {n_fit} trading days to fit on; at least {MIN_FIT_DAYS} are needed. "
            "Pick a longer period or a larger fitting share."
        )
    n_trade_with_z = (n - n_fit) if not in_sample else (n - config.zscore_window + 1)
    if n_trade_with_z < MIN_TRADE_DAYS:
        raise ValueError(
            f"Only {max(n_trade_with_z, 0)} days left to trade with a valid z-score; "
            f"at least {MIN_TRADE_DAYS} are needed. Pick a longer period, a smaller "
            "fitting share, or a shorter z-score window."
        )
    if not in_sample and config.zscore_window > n_fit:
        raise ValueError(
            f"The z-score window ({config.zscore_window} days) is longer than the "
            f"fitting period ({n_fit} days)."
        )

    fit = prices.iloc[:n_fit]
    coint = test_cointegration(fit[ticker1], fit[ticker2])
    hedge_ratio = coint["hedge_ratio"]

    spread = compute_spread(prices[ticker1], prices[ticker2], hedge_ratio)
    zscore = compute_zscore(spread, window=config.zscore_window)

    trade_index = prices.index if in_sample else prices.index[n_fit:]
    train_end = None if in_sample else fit.index[-1]

    adf_fit = adf_test(spread.iloc[:n_fit])
    adf_trade = None if in_sample else adf_test(spread.loc[trade_index])

    signals = generate_signals(
        zscore.loc[trade_index],
        entry_threshold=config.entry_threshold,
        exit_threshold=config.exit_threshold,
        stop_threshold=config.stop_threshold,
    )
    gross_pnl = compute_returns(spread, signals, hedge_ratio, net=False)
    costs = trading_costs(signals, hedge_ratio, config.cost_bps)
    pnl = (gross_pnl - costs).rename("pnl")
    trades = extract_trades(signals, pnl)
    metrics = compute_metrics(pnl, signals["position"], trades)
    metrics["total_costs"] = costs.sum()

    warnings = []
    if not coint["cointegrated"]:
        warnings.append(
            f"{ticker1} and {ticker2} are not cointegrated at the 5% level over the "
            f"fitting period (p = {coint['pvalue']:.3f}). The spread may not revert."
        )
    if adf_trade is not None and not adf_trade["stationary"]:
        warnings.append(
            f"The spread is not stationary over the trading period (ADF p = "
            f"{adf_trade['pvalue']:.3f}): the relationship may have broken down."
        )
    if len(trades) == 0:
        warnings.append("No trades: the z-score never crossed the entry threshold.")
    if in_sample:
        warnings.append(
            "In-sample backtest: the hedge ratio was fitted on the same days it trades, "
            "so results are optimistic."
        )

    return BacktestResult(
        ticker1=ticker1,
        ticker2=ticker2,
        config=config,
        prices=prices,
        train_end=train_end,
        coint=coint,
        adf_fit=adf_fit,
        adf_trade=adf_trade,
        spread=spread,
        zscore=zscore,
        signals=signals,
        pnl=pnl,
        gross_pnl=gross_pnl,
        costs=costs,
        trades=trades,
        metrics=metrics,
        warnings=warnings,
    )

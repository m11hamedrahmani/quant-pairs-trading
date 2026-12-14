"""
strategy.py
-----------
Signal generation for the mean-reversion pairs trading strategy.

Entry / Exit logic
------------------
  - LONG  spread (buy S1, sell S2) when z-score < -entry_threshold
  - SHORT spread (sell S1, buy S2) when z-score >  entry_threshold
  - EXIT position                  when |z-score| < exit_threshold
  - STOP  position                 when |z-score| > stop_threshold  (risk control)
"""

import pandas as pd
import numpy as np


def generate_signals(
    zscore: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_threshold: float = 3.5,
) -> pd.DataFrame:
    """
    Generate long/short/flat signals from the z-score.

    Parameters
    ----------
    zscore           : pd.Series
    entry_threshold  : float  — enter trade when |z| crosses this level
    exit_threshold   : float  — close trade when |z| falls below this level
    stop_threshold   : float  — hard stop-loss when |z| exceeds this level

    Returns
    -------
    pd.DataFrame with columns:
        - 'zscore'   : original z-score
        - 'position' : +1 (long spread), -1 (short spread), 0 (flat),
                       held from the close of that day
        - 'signal'   : trade trigger at each bar ('entry_long', 'entry_short', 'exit', 'stop', '')
    """
    z_values = zscore.to_numpy(dtype=float)
    n = len(z_values)
    positions = np.zeros(n, dtype=int)
    signals = np.full(n, "", dtype=object)

    position = 0
    for i in range(n):
        z = z_values[i]

        if np.isnan(z):
            # No valid z-score yet (warm-up): stay flat.
            position = 0
            positions[i] = 0
            continue

        # --- Stop loss ---
        if position != 0 and abs(z) > stop_threshold:
            position = 0
            signals[i] = "stop"

        # --- Exit ---
        elif position != 0 and abs(z) < exit_threshold:
            position = 0
            signals[i] = "exit"

        # --- Entry ---
        elif position == 0:
            if z < -entry_threshold:
                position = 1          # long spread
                signals[i] = "entry_long"
            elif z > entry_threshold:
                position = -1         # short spread
                signals[i] = "entry_short"

        positions[i] = position

    return pd.DataFrame(
        {"zscore": z_values, "position": positions, "signal": signals},
        index=zscore.index,
    )


def compute_returns(
    spread: pd.Series,
    signals: pd.DataFrame,
    hedge_ratio: float = 1.0,
    cost_bps: float = 0.0,
    net: bool = True,
) -> pd.Series:
    """
    Compute daily strategy P&L from spread changes and position.

    The spread return on day t is:
        r_t = spread_t - spread_{t-1}
    The gross strategy return is:
        gross_t = position_{t-1} * r_t

    Holding one unit of spread means $1 in S1 against $β in S2, so changing
    the position by one unit trades (1 + |β|) dollars of notional. With
    ``cost_bps`` basis points charged per dollar traded:
        cost_t = |position_t - position_{t-1}| * (1 + |β|) * cost_bps / 10_000

    Returns
    -------
    pd.Series of daily P&L (in spread units), indexed like ``signals``.
    Net of costs when ``net`` is True (the default), gross otherwise.
    """
    position = signals["position"]
    prev_position = position.shift(1, fill_value=0)

    spread_returns = spread.diff().reindex(signals.index).fillna(0.0)
    pnl = prev_position * spread_returns

    if net:
        pnl = pnl - trading_costs(signals, hedge_ratio, cost_bps)

    pnl.name = "pnl"
    return pnl


def trading_costs(signals: pd.DataFrame, hedge_ratio: float, cost_bps: float) -> pd.Series:
    """Daily transaction costs in spread units (see ``compute_returns``)."""
    position = signals["position"]
    turnover = (position - position.shift(1, fill_value=0)).abs()
    costs = turnover * (1.0 + abs(hedge_ratio)) * cost_bps / 10_000
    costs.name = "costs"
    return costs


def extract_trades(signals: pd.DataFrame, pnl: pd.Series) -> pd.DataFrame:
    """
    Turn the daily signals and P&L into a list of round-trip trades.

    A trade's P&L covers every day the position was held, plus the costs
    charged on its entry and exit days. A trade still open on the last day
    is reported with exit_reason 'open'.

    Returns
    -------
    pd.DataFrame with columns:
        entry_date, exit_date, direction, entry_z, exit_z,
        exit_reason, days_held, pnl
    """
    columns = ["entry_date", "exit_date", "direction", "entry_z",
               "exit_z", "exit_reason", "days_held", "pnl"]
    trades = []
    current = None

    for date, row in signals.iterrows():
        day_pnl = pnl.get(date, 0.0)
        sig = row["signal"]

        if current is not None:
            # P&L of a day belongs to the position held coming into it,
            # including the exit cost charged on the exit day.
            current["pnl"] += day_pnl
            current["days_held"] += 1
            if sig in ("exit", "stop"):
                current.update(exit_date=date, exit_z=row["zscore"], exit_reason=sig)
                trades.append(current)
                current = None
            continue

        if sig in ("entry_long", "entry_short"):
            current = {
                "entry_date": date,
                "exit_date": pd.NaT,
                "direction": "long" if sig == "entry_long" else "short",
                "entry_z": row["zscore"],
                "exit_z": np.nan,
                "exit_reason": "open",
                "days_held": 0,
                "pnl": day_pnl,  # entry-day cost
            }

    if current is not None:
        trades.append(current)

    return pd.DataFrame(trades, columns=columns)

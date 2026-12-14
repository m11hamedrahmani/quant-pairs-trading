import numpy as np
import pandas as pd
import pytest

from src.strategy import generate_signals, compute_returns, trading_costs, extract_trades
from src.backtest import compute_metrics, win_rate
from src.pipeline import BacktestConfig, run_backtest
from src.cointegration import test_cointegration as eg_test


def test_signals_follow_thresholds():
    z = pd.Series([np.nan, 0.0, -2.5, -1.0, -0.2, 2.6, 3.0, 4.0, 1.0, 0.0],
                  index=pd.bdate_range("2020-01-01", periods=10))
    s = generate_signals(z, entry_threshold=2.0, exit_threshold=0.5, stop_threshold=3.5)
    assert s["position"].tolist() == [0, 0, 1, 1, 0, -1, -1, 0, 0, 0]
    assert s["signal"].tolist() == ["", "", "entry_long", "", "exit",
                                    "entry_short", "", "stop", "", ""]


def test_costs_charged_per_position_change():
    idx = pd.bdate_range("2020-01-01", periods=5)
    signals = pd.DataFrame({"position": [0, 1, 1, 0, -1], "signal": [""] * 5}, index=idx)
    costs = trading_costs(signals, hedge_ratio=-1.5, cost_bps=10)
    # changes of 1, 1, 1 units; each unit trades (1 + 1.5) dollars at 10 bps
    assert costs.tolist() == pytest.approx([0, 0.0025, 0, 0.0025, 0.0025])


def test_pnl_uses_previous_position():
    idx = pd.bdate_range("2020-01-01", periods=4)
    spread = pd.Series([0.0, 0.1, 0.3, 0.2], index=idx)
    signals = pd.DataFrame({"position": [1, 1, -1, 0], "signal": [""] * 4}, index=idx)
    pnl = compute_returns(spread, signals)
    assert pnl.tolist() == pytest.approx([0.0, 0.1, 0.2, 0.1])


def test_win_rate_ignores_flat_days():
    pnl = pd.Series([0.0, 0.0, 0.01, -0.01, 0.02, 0.0])
    held = pd.Series([False, False, True, True, True, False])
    assert win_rate(pnl, held) == pytest.approx(2 / 3)


def test_trade_pnls_add_up_to_total(pair):
    result = run_backtest(pair, BacktestConfig(cost_bps=5))
    assert len(result.trades) > 3
    assert result.trades["pnl"].sum() == pytest.approx(result.pnl.sum())
    assert result.metrics["total_pnl"] == pytest.approx(result.gross_pnl.sum() - result.costs.sum())


def test_costs_reduce_pnl(pair):
    free = run_backtest(pair, BacktestConfig(cost_bps=0))
    costly = run_backtest(pair, BacktestConfig(cost_bps=10))
    assert costly.metrics["total_pnl"] < free.metrics["total_pnl"]
    assert costly.gross_pnl.sum() == pytest.approx(free.pnl.sum())


def test_out_of_sample_fits_on_first_part_only(pair):
    result = run_backtest(pair, BacktestConfig(train_frac=0.5))
    n_fit = len(pair) // 2
    expected = eg_test(pair.iloc[:n_fit, 0], pair.iloc[:n_fit, 1])["hedge_ratio"]
    assert result.hedge_ratio == pytest.approx(expected)
    assert result.train_end == pair.index[n_fit - 1]
    assert result.signals.index[0] == pair.index[n_fit]
    assert len(result.pnl) == len(pair) - n_fit
    # warm-up comes from the fitting period, so trading can start on day one
    assert result.signals["zscore"].notna().all()
    assert 1.0 < result.hedge_ratio < 1.4


def test_in_sample_mode_trades_everything(pair):
    result = run_backtest(pair, BacktestConfig(train_frac=0))
    assert result.train_end is None
    assert len(result.signals) == len(pair)
    assert any("In-sample" in w for w in result.warnings)


@pytest.mark.parametrize("cfg, message", [
    (BacktestConfig(entry_threshold=1.0, exit_threshold=1.5), "exit < entry < stop"),
    (BacktestConfig(stop_threshold=1.5), "exit < entry < stop"),
    (BacktestConfig(train_frac=1.0), "between 0 and 1"),
    (BacktestConfig(cost_bps=-1), "negative"),
])
def test_bad_settings_are_rejected(pair, cfg, message):
    with pytest.raises(ValueError, match=message):
        run_backtest(pair, cfg)


def test_too_little_data_is_rejected(pair):
    with pytest.raises(ValueError, match="trading days to fit on"):
        run_backtest(pair.iloc[:100], BacktestConfig(train_frac=0.5))
    with pytest.raises(ValueError, match="days left to trade"):
        run_backtest(pair.iloc[:150], BacktestConfig(train_frac=0.9))


def test_metrics_report_trades(pair):
    result = run_backtest(pair)
    m = result.metrics
    assert m["num_trades"] == len(result.trades)
    assert 0 <= m["trade_win_rate"] <= 1
    assert 0 < m["exposure"] < 1
    assert m["days_in_market"] == int((result.signals["position"].shift(1, fill_value=0) != 0).sum())

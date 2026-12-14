# Quantitative Pairs Trading Strategy

A clean, modular implementation of a **statistical arbitrage pairs trading strategy** based on cointegration theory, applied to equity markets.

---

## Strategy Overview

Pairs trading exploits the **mean-reverting behaviour of the spread** between two cointegrated assets. When the spread deviates significantly from its historical mean, the strategy bets on a reversion to equilibrium.

### Key steps

| Step | Method |
|------|--------|
| 1. Pair selection | Engle-Granger cointegration test (p < 0.05) |
| 2. Hedge ratio | OLS regression of log prices, on the fitting period only |
| 3. Spread | `spread = log(S1) − β · log(S2)` |
| 4. Z-score | Rolling 60-day normalisation |
| 5. Signal | Entry at ±2σ, exit at ±0.5σ, stop at ±3.5σ |
| 6. Backtest | Daily P&L net of costs, on the trading period: Sharpe, drawdown, win rates, trade list |

### Signal logic

```
z-score < -2.0  →  LONG  spread  (buy S1, sell S2)
z-score >  2.0  →  SHORT spread  (sell S1, buy S2)
|z-score| < 0.5 →  EXIT  position
|z-score| > 3.5 →  STOP  (risk control)
```

---

## Project Structure

```
quant-pairs-trading/
├── app.py                   # Interactive web app (Streamlit)
├── main.py                  # Command-line entry point — run the full pipeline
├── requirements.txt
├── src/
│   ├── data_loader.py       # Download price data via yfinance
│   ├── cointegration.py     # Engle-Granger test, spread, z-score, ADF
│   ├── strategy.py          # Signals, P&L, transaction costs, trade list
│   ├── backtest.py          # Performance metrics and charts
│   └── pipeline.py          # The whole backtest in one call, shared by app and CLI
├── tests/                   # pytest suite (runs offline on synthetic prices)
└── results/                 # Output charts (auto-created)
```

---

## Quickstart

```bash
# 1. Clone the repo
git clone https://github.com/m11hamedrahmani/quant-pairs-trading.git
cd quant-pairs-trading

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the strategy (default pair: GS / MS, 2018-2024)
python main.py
```

Edit the `CONFIG` block at the top of `main.py` to change the pair, dates, thresholds,
fitting share or trading costs.

---

## Interactive App

A web front end lets anyone pick the tickers, the period and the settings, and see the
backtest re-run as they move the sliders.

```bash
streamlit run app.py
```

It opens at http://localhost:8501 and has:

- **Pair and period**: example pairs or any two Yahoo Finance tickers, start and end dates
- **Settings**: fitting share, z-score window, entry / exit / stop thresholds, cost per trade
- **Results**: P&L, Sharpe, drawdown, trade count and win rates, hedge ratio and test p-values,
  with warnings when the pair isn't cointegrated or the spread stops mean-reverting
- **Charts**: prices, spread, z-score with every trade marked, and cumulative P&L before and
  after costs, on one zoomable time axis
- **Tables**: the list of trades, and the daily data as a CSV download

### Deploying it for others

[Streamlit Community Cloud](https://streamlit.io/cloud) hosts it for free from this repository:
sign in with GitHub, choose **Create app**, pick this repository and branch, and set the main
file to `app.py`. It installs `requirements.txt` and gives you a public link.

---

## Out-of-Sample Testing and Costs

**Fitting share.** Fitting the hedge ratio on the same days the strategy trades lets the
backtest see the future. By default the first 50% of the period is used only to fit (the
cointegration test and β), and the strategy trades only the remaining 50%. All metrics cover
the trading period. Set the share to 0 to fit and trade on the whole period, as before.

**Transaction costs.** `cost_bps` is charged on every dollar traded. Holding one unit of spread
is $1 of S1 against $β of S2, so each change of position pays `cost × (1 + |β|)`.

---

## Tests

```bash
pip install pytest
pytest
```

The tests use synthetic cointegrated prices, so they run without network access.

---

## Performance Metrics

The backtest reports:

- **Total P&L** — cumulative spread return over the trading period, net of costs
- **Annualised Sharpe Ratio** — risk-adjusted return (√252 scaling)
- **Maximum Drawdown** — largest peak-to-trough loss on the P&L curve
- **Win Rate (days held)** — share of days with a position open that made money; flat days are not counted
- **Win Rate (trades)** — share of closed trades with positive P&L
- **Time in Market** — share of days with a position open
- **Number of trades** — long entries, short entries, stops hit

---

## Example Output (GS / MS, 2018–2024)

From the original in-sample version, before the fitting split, costs and the win-rate fix.
Run `python main.py` for current figures.

```
==================================================
  Pairs Trading Strategy: GS / MS
==================================================
  Total P&L            :  0.3241
  Annualised Sharpe    :  0.847
  Max Drawdown         : -0.1823
  Win Rate             :  52.4%
  Trading Days         :  1508
  Avg Daily P&L        :  0.000215
==================================================
```

---

## Limitations & Future Improvements

- **Simple cost model** — a flat cost per dollar traded; no short-borrow fees or market impact
- **Static hedge ratio** — a Kalman filter could dynamically update β over time
- **Single pair** — extending to a portfolio of cointegrated pairs would improve diversification
- **Regime detection** — adding a regime filter (e.g. VIX threshold) could avoid trading in unstable correlation periods
- **Walk-forward validation** — a single fitting/trading split; rolling re-fits would be more robust
- **Re-entry after a stop** — if |z| is still beyond the entry level the day after a stop, the strategy re-enters

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `yfinance` | Price data download |
| `pandas` / `numpy` | Data manipulation |
| `statsmodels` | Cointegration test, OLS, ADF |
| `matplotlib` | Charts for the command-line run |
| `streamlit` | Interactive web app |
| `plotly` | Interactive charts in the app |

---

## Author

**Mohamed Rahmani**  
Bachelor in Technology & Management — ESILV (Paris La Défense)  
[LinkedIn](https://www.linkedin.com/in/mohamed-rahmani11/) · [GitHub](https://github.com/m11hamedrahmani)

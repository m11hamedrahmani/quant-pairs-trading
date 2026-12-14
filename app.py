"""
app.py
------
Interactive web front end for the pairs trading backtest.

Run locally:
    streamlit run app.py
"""

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.data_loader import load_pair, DataError
from src.pipeline import BacktestConfig, run_backtest

st.set_page_config(page_title="Pairs Trading Backtester", page_icon="📈", layout="wide")

# ── Chart colours (one system for every panel) ───────────────────────────────
SERIES_1 = "#257de0"      # ticker 1 / main series
SERIES_2 = "#f47230"      # ticker 2
LONG_MARK = "#008a17"     # long entry (▲)
SHORT_MARK = "#f47230"    # short entry (▼)
STOP_MARK = "#ec4647"     # stop (✕)
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FIT_SHADE = "rgba(102,102,102,0.08)"

EXAMPLE_PAIRS = {
    "Goldman Sachs / Morgan Stanley": ("GS", "MS"),
    "Coca-Cola / PepsiCo": ("KO", "PEP"),
    "Exxon Mobil / Chevron": ("XOM", "CVX"),
    "Visa / Mastercard": ("V", "MA"),
    "Home Depot / Lowe's": ("HD", "LOW"),
    "Gold ETF / Gold miners ETF": ("GLD", "GDX"),
}


@st.cache_data(ttl=6 * 60 * 60, show_spinner="Downloading prices…")
def get_prices(ticker1: str, ticker2: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    return load_pair(ticker1, ticker2, start.isoformat(), end.isoformat())


def apply_example():
    t1, t2 = EXAMPLE_PAIRS[st.session_state.example]
    st.session_state.ticker1 = t1
    st.session_state.ticker2 = t2


# ── Sidebar: settings ────────────────────────────────────────────────────────
st.session_state.setdefault("ticker1", "GS")
st.session_state.setdefault("ticker2", "MS")

with st.sidebar:
    st.header("Pair")
    st.selectbox(
        "Example pairs",
        list(EXAMPLE_PAIRS),
        key="example",
        on_change=apply_example,
        help="Fills in the two tickers below. You can also type any Yahoo Finance symbols.",
    )
    c1, c2 = st.columns(2)
    ticker1 = c1.text_input("Ticker 1 (S1)", key="ticker1").strip().upper()
    ticker2 = c2.text_input("Ticker 2 (S2)", key="ticker2").strip().upper()

    st.header("Period")
    today = dt.date.today()
    start = st.date_input("Start", dt.date(2018, 1, 1), min_value=dt.date(1990, 1, 1), max_value=today)
    end = st.date_input("End", dt.date(2024, 1, 1), min_value=dt.date(1990, 1, 1), max_value=today)

    train_pct = st.slider(
        "Fitting share (%)",
        0, 90, 50, step=5,
        help=(
            "The hedge ratio and cointegration test use the first part of the period; "
            "the strategy trades only the rest. 0 fits and trades on the same days "
            "(in-sample), which looks better than it would in real life."
        ),
    )

    st.header("Signals")
    window = st.slider("Z-score window (days)", 10, 250, 60, step=5)
    entry = st.slider("Entry |z|", 0.5, 4.0, 2.0, step=0.1, help="Open a trade when |z| goes above this.")
    exit_ = st.slider("Exit |z|", 0.0, 3.0, 0.5, step=0.1, help="Close the trade when |z| comes back below this.")
    stop = st.slider("Stop |z|", 1.0, 6.0, 3.5, step=0.1, help="Close the trade at a loss when |z| goes above this.")

    st.header("Costs")
    cost_bps = st.number_input(
        "Cost per trade (bps of notional)",
        0.0, 100.0, 0.0, step=1.0,
        help=(
            "Charged on every dollar bought or sold, on both legs. "
            "5 bps ≈ a liquid large-cap stock with commission and half the bid-ask spread."
        ),
    )

# ── Header ───────────────────────────────────────────────────────────────────
st.title("Pairs Trading Backtester")
st.caption(
    "Mean-reversion on the spread `log(S1) − β·log(S2)` of two cointegrated stocks. "
    "Pick a pair and a period, move the settings, and the backtest re-runs."
)

# ── Validate inputs, load data, run ──────────────────────────────────────────
if not ticker1 or not ticker2:
    st.info("Enter two tickers in the sidebar.")
    st.stop()
if ticker1 == ticker2:
    st.error("Pick two different tickers.")
    st.stop()
if start >= end:
    st.error("The start date must be before the end date.")
    st.stop()

config = BacktestConfig(
    zscore_window=window,
    entry_threshold=entry,
    exit_threshold=exit_,
    stop_threshold=stop,
    train_frac=train_pct / 100,
    cost_bps=cost_bps,
)
try:
    config.validate()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    prices = get_prices(ticker1, ticker2, start, end)
except DataError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # network trouble, Yahoo outages, ...
    st.error(f"Could not download prices: {exc}")
    st.stop()

try:
    result = run_backtest(prices, config)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

m = result.metrics
trade_start, trade_end = result.signals.index[0], result.signals.index[-1]

if result.train_end is not None:
    st.markdown(
        f"**Fitting:** {prices.index[0]:%d %b %Y} → {result.train_end:%d %b %Y} · "
        f"**Trading:** {trade_start:%d %b %Y} → {trade_end:%d %b %Y} "
        f"({len(result.signals)} days)"
    )
else:
    st.markdown(f"**Fitting and trading (in-sample):** {trade_start:%d %b %Y} → {trade_end:%d %b %Y}")

for warning in result.warnings:
    st.warning(warning, icon="⚠️")


# ── Metrics ──────────────────────────────────────────────────────────────────
def pct(x, digits=1):
    return "–" if pd.isna(x) else f"{x:.{digits}%}"


st.subheader("Performance over the trading period")
cols = st.columns(6)
cols[0].metric("Total P&L", pct(m["total_pnl"]),
               help=f"Sum of daily P&L, per $1 held in {ticker1}, net of costs.")
cols[1].metric("Sharpe (annualised)", f"{m['annualised_sharpe']:.2f}")
cols[2].metric("Max drawdown", pct(m["max_drawdown"]))
cols[3].metric("Trades", f"{m['num_trades']}")
cols[4].metric("Winning trades", pct(m["trade_win_rate"], 0),
               help="Share of closed trades with positive P&L.")
cols[5].metric("Time in market", pct(m["exposure"], 0))

cols = st.columns(6)
cols[0].metric("Hedge ratio β", f"{result.hedge_ratio:.3f}",
               help=f"Hold ${abs(result.hedge_ratio):.2f} of {ticker2} against each $1 of {ticker1}.")
cols[1].metric("Cointegration p", f"{result.coint['pvalue']:.3f}",
               help="Engle-Granger test on the fitting period. Below 0.05 suggests the pair is cointegrated.")
adf = result.adf_trade or result.adf_fit
cols[2].metric("Spread ADF p", f"{adf['pvalue']:.3f}",
               help="Augmented Dickey-Fuller test on the spread over the trading period. "
                    "Below 0.05 suggests the spread is stationary (mean-reverting).")
cols[3].metric("Winning days held", pct(m["win_rate"], 0),
               help="Share of days with a position open that made money. Flat days are not counted.")
cols[4].metric("Costs paid", pct(m["total_costs"], 2))
cols[5].metric("Gross P&L", pct(result.gross_pnl.sum()), help="Total P&L before costs.")


# ── Chart: four panels sharing one time axis ─────────────────────────────────
def build_chart(r) -> go.Figure:
    cfg = r.config
    t1, t2 = r.ticker1, r.ticker2
    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.25, 0.22, 0.28, 0.25],
        subplot_titles=(
            "Prices (rebased to 100)",
            f"Spread with {cfg.zscore_window}-day mean ± 1 std",
            "Z-score and trades",
            "Cumulative P&L (trading period)",
        ),
    )

    # 1. Prices
    norm = r.prices / r.prices.iloc[0] * 100
    for col, color in ((t1, SERIES_1), (t2, SERIES_2)):
        fig.add_trace(go.Scatter(
            x=norm.index, y=norm[col], name=col, line=dict(color=color, width=2),
            hovertemplate="%{y:.1f}", legendgroup="prices",
        ), row=1, col=1)

    # 2. Spread
    mean = r.spread.rolling(cfg.zscore_window).mean()
    std = r.spread.rolling(cfg.zscore_window).std()
    fig.add_trace(go.Scatter(x=std.index, y=mean + std, line=dict(width=0), showlegend=False,
                             hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=std.index, y=mean - std, line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.12)", name="± 1 std", hoverinfo="skip",
                             showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=mean.index, y=mean, name="Rolling mean", showlegend=False,
                             line=dict(color=INK_2, width=1.5, dash="dash"),
                             hovertemplate="mean %{y:.3f}"), row=2, col=1)
    fig.add_trace(go.Scatter(x=r.spread.index, y=r.spread, name="Spread", showlegend=False,
                             line=dict(color=SERIES_1, width=2), hovertemplate="%{y:.3f}"),
                  row=2, col=1)

    # 3. Z-score, thresholds and trade markers
    fig.add_trace(go.Scatter(x=r.zscore.index, y=r.zscore, name="Z-score", showlegend=False,
                             line=dict(color=SERIES_1, width=1.5), hovertemplate="z %{y:.2f}"),
                  row=3, col=1)
    for level, dash, label in ((cfg.entry_threshold, "dash", "entry"),
                               (cfg.exit_threshold, "dot", "exit"),
                               (cfg.stop_threshold, "dashdot", "stop")):
        for sign in (1, -1):
            fig.add_hline(y=sign * level, line=dict(color=INK_2, width=1, dash=dash), row=3, col=1)
        fig.add_annotation(x=1, xref="x3 domain", y=level, yref="y3", text=f"{label} ±{level:g}",
                           showarrow=False, xanchor="left", font=dict(size=11, color=INK_2))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1), row=3, col=1)

    sig = r.signals
    markers = (
        ("entry_long", "Long entry", "triangle-up", LONG_MARK),
        ("entry_short", "Short entry", "triangle-down", SHORT_MARK),
        ("exit", "Exit", "circle-open", INK),
        ("stop", "Stop", "x", STOP_MARK),
    )
    for code, name, symbol, color in markers:
        pts = sig[sig["signal"] == code]
        fig.add_trace(go.Scatter(
            x=pts.index, y=pts["zscore"], mode="markers", name=name, legendgroup="trades",
            marker=dict(symbol=symbol, size=10, color=color,
                        line=dict(width=2 if symbol in ("circle-open", "x") else 1,
                                  color=color if symbol == "circle-open" else "#ffffff")),
            hovertemplate=f"{name}: z %{{y:.2f}}<extra></extra>",
        ), row=3, col=1)

    # 4. Cumulative P&L
    net = r.pnl.cumsum()
    fig.add_trace(go.Scatter(x=net.index, y=net, name="Net P&L",
                             line=dict(color=SERIES_1, width=2),
                             hovertemplate="net %{y:.1%}", legendgroup="pnl"), row=4, col=1)
    if r.config.cost_bps > 0:
        gross = r.gross_pnl.cumsum()
        fig.add_trace(go.Scatter(x=gross.index, y=gross, name="Before costs",
                                 line=dict(color=INK_2, width=1.5, dash="dot"),
                                 hovertemplate="gross %{y:.1%}", legendgroup="pnl"), row=4, col=1)
    fig.add_hline(y=0, line=dict(color=AXIS, width=1), row=4, col=1)

    # Fitting period shading
    if r.train_end is not None:
        for row in (1, 2, 3):
            fig.add_vrect(x0=r.prices.index[0], x1=r.train_end, fillcolor=FIT_SHADE,
                          line_width=0, layer="below", row=row, col=1)
        fig.add_annotation(x=r.prices.index[0], y=1, xref="x", yref="y domain", text="fitting period",
                           showarrow=False, xanchor="left", yanchor="top",
                           font=dict(size=11, color=INK_2))

    fig.update_layout(
        height=950,
        margin=dict(l=60, r=90, t=40, b=40),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0,
                    traceorder="normal", font=dict(color=INK_2)),
    )
    fig.update_annotations(font_color=INK_2)
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=INK_2),
                     showspikes=True, spikecolor=AXIS, spikethickness=1, spikedash="solid")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=INK_2))
    fig.update_yaxes(tickformat=".0%", row=4, col=1)
    return fig


st.plotly_chart(build_chart(result), width="stretch", theme=None)

# ── Details ──────────────────────────────────────────────────────────────────
tab_trades, tab_daily, tab_method = st.tabs(["Trades", "Daily data", "How it works"])

with tab_trades:
    if result.trades.empty:
        st.info("No trades in this period with these settings.")
    else:
        trades = result.trades.copy()
        trades["entry_date"] = trades["entry_date"].dt.date
        trades["exit_date"] = trades["exit_date"].dt.date
        trades["pnl"] = trades["pnl"] * 100
        st.dataframe(
            trades,
            hide_index=True,
            width="stretch",
            column_config={
                "entry_date": "Entry",
                "exit_date": "Exit",
                "direction": "Direction",
                "entry_z": st.column_config.NumberColumn("Entry z", format="%.2f"),
                "exit_z": st.column_config.NumberColumn("Exit z", format="%.2f"),
                "exit_reason": "Closed by",
                "days_held": "Days held",
                "pnl": st.column_config.NumberColumn("P&L", format="%.2f%%"),
            },
        )

with tab_daily:
    daily = pd.DataFrame({
        ticker1: result.prices[ticker1],
        ticker2: result.prices[ticker2],
        "spread": result.spread,
        "zscore": result.zscore,
    }).join(result.signals[["position", "signal"]]).join(
        pd.DataFrame({"gross_pnl": result.gross_pnl, "costs": result.costs, "pnl": result.pnl})
    )
    daily.index.name = "date"
    st.dataframe(daily, width="stretch")
    st.download_button(
        "Download CSV",
        daily.to_csv().encode(),
        file_name=f"pairs_{ticker1}_{ticker2}_{start}_{end}.csv",
        mime="text/csv",
    )

with tab_method:
    st.markdown(f"""
**1. Fit.** On the fitting period, an Engle-Granger test checks that `log({ticker1})` and
`log({ticker2})` are cointegrated, and an OLS regression gives the hedge ratio β.

**2. Spread and z-score.** `spread = log({ticker1}) − β·log({ticker2})`, normalised with a rolling
{window}-day mean and standard deviation. The rolling window only looks back, so the trading
period uses the end of the fitting period as its warm-up.

**3. Signals.** Long the spread (buy {ticker1}, sell β of {ticker2}) when z < −{entry:g}; short it
when z > {entry:g}; close when |z| < {exit_:g}; stop out when |z| > {stop:g}. Trades are placed
at the day's close and earn from the next day.

**4. P&L.** Daily change in the spread times yesterday's position, per $1 held in {ticker1}.
Each change of position pays `cost × (1 + |β|)`, since both legs trade.

**Not modelled:** borrow fees for the short leg, slippage beyond the cost setting, and
dividends beyond Yahoo's adjusted prices. After a stop, the strategy can re-enter the next day
if |z| is still beyond the entry level.
""")

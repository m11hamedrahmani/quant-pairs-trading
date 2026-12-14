"""
data_loader.py
--------------
Downloads and preprocesses historical price data using yfinance.
"""

import yfinance as yf
import pandas as pd


class DataError(ValueError):
    """Raised when price data cannot be loaded or is unusable."""


def load_prices(tickers: list, start: str, end: str) -> pd.DataFrame:
    """
    Download adjusted closing prices for a list of tickers.

    Parameters
    ----------
    tickers : list of str
        e.g. ['GS', 'MS']
    start : str
        Start date in 'YYYY-MM-DD' format
    end : str
        End date in 'YYYY-MM-DD' format

    Returns
    -------
    pd.DataFrame
        DataFrame with dates as index and tickers as columns, in the order given.

    Raises
    ------
    DataError
        If a ticker returns no data, or the tickers share no trading days.
    """
    tickers = [t.strip().upper() for t in tickers]
    if any(not t for t in tickers):
        raise DataError("Ticker symbols cannot be empty.")
    if len(set(tickers)) != len(tickers):
        raise DataError("Pick two different tickers.")

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)

    if raw is None or raw.empty:
        raise DataError(
            f"No price data returned for {', '.join(tickers)} between {start} and {end}. "
            "Check the ticker symbols and the date range."
        )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    missing = [t for t in tickers if t not in prices.columns or prices[t].dropna().empty]
    if missing:
        raise DataError(
            f"No price data for {', '.join(missing)} between {start} and {end}. "
            "Check the ticker symbol (Yahoo Finance format, e.g. BRK-B, SHEL.L)."
        )

    prices = prices[tickers].dropna()
    if prices.empty:
        raise DataError(f"{' and '.join(tickers)} have no trading days in common in this period.")
    return prices


def load_pair(ticker1: str, ticker2: str, start: str, end: str) -> pd.DataFrame:
    """
    Convenience wrapper: load prices for exactly two tickers.
    """
    return load_prices([ticker1, ticker2], start=start, end=end)

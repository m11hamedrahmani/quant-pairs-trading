import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_pair(n=1500, beta=1.2, seed=0, names=("AAA", "BBB")):
    """Two synthetic price series whose log spread is mean-reverting (cointegrated)."""
    rng = np.random.default_rng(seed)
    log2 = np.log(50) + np.cumsum(rng.normal(0, 0.015, n))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.95 * ou[i - 1] + rng.normal(0, 0.01)
    log1 = 0.3 + beta * log2 + ou
    index = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({names[0]: np.exp(log1), names[1]: np.exp(log2)}, index=index)


def fake_download_factory(prices_by_ticker):
    """A stand-in for yfinance.download that serves synthetic prices."""

    def fake_download(tickers, start=None, end=None, **kwargs):
        frames = {t: prices_by_ticker[t] for t in tickers if t in prices_by_ticker}
        index = next(iter(prices_by_ticker.values())).index
        close = pd.DataFrame({t: frames.get(t, pd.Series(np.nan, index=index)) for t in tickers})
        close = close.loc[(close.index >= pd.Timestamp(start)) & (close.index < pd.Timestamp(end))]
        if close.isna().all().all():
            return pd.DataFrame()
        close.columns = pd.MultiIndex.from_product([["Close"], close.columns])
        return close

    return fake_download


@pytest.fixture
def pair():
    return make_pair()


@pytest.fixture
def fake_yahoo(monkeypatch):
    p = make_pair(names=("GS", "MS"))
    q = make_pair(seed=1, names=("KO", "PEP"))
    data = {c: p[c] for c in p} | {c: q[c] for c in q}
    import yfinance
    monkeypatch.setattr(yfinance, "download", fake_download_factory(data))
    return data

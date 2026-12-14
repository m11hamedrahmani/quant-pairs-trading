import pytest

from src.data_loader import load_pair, DataError


def test_loads_both_tickers_in_order(fake_yahoo):
    prices = load_pair("ms", "GS", "2016-01-01", "2019-01-01")
    assert list(prices.columns) == ["MS", "GS"]
    assert len(prices) > 500


def test_unknown_ticker_is_named(fake_yahoo):
    with pytest.raises(DataError, match="No price data for NOPE"):
        load_pair("GS", "NOPE", "2016-01-01", "2019-01-01")


def test_empty_period(fake_yahoo):
    with pytest.raises(DataError, match="No price data returned"):
        load_pair("GS", "MS", "1995-01-01", "1996-01-01")


def test_same_ticker_twice(fake_yahoo):
    with pytest.raises(DataError, match="two different"):
        load_pair("GS", "gs", "2016-01-01", "2019-01-01")

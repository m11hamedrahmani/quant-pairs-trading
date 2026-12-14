from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run_app(**changes):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    for key, value in changes.items():
        at.text_input(key=key).set_value(value)
    if changes:
        at.run()
    return at


def test_default_run_shows_results(fake_yahoo):
    at = run_app()
    assert not at.exception
    assert not at.error
    labels = [m.label for m in at.metric]
    assert "Total P&L" in labels and "Hedge ratio β" in labels


def test_bad_ticker_shows_error(fake_yahoo):
    at = run_app(ticker2="NOPE")
    assert not at.exception
    assert any("NOPE" in e.value for e in at.error)


def test_example_pair_switches_tickers(fake_yahoo):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.selectbox(key="example").set_value("Coca-Cola / PepsiCo").run()
    assert not at.exception
    assert at.text_input(key="ticker1").value == "KO"
    assert at.text_input(key="ticker2").value == "PEP"


def test_threshold_conflict_shows_error(fake_yahoo):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.slider[3].set_value(2.5).run()   # exit above entry
    assert not at.exception
    assert any("exit < entry < stop" in e.value for e in at.error)

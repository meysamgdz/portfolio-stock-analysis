"""Runs the Streamlit pages against a temporary data folder and a fake Yahoo download."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yfinance as yf
from streamlit.testing.v1 import AppTest

from modules.ModernPortfolioTheory import ModernPortfolioTheory

ROOT = Path(__file__).resolve().parents[2]
VOLS = {"ZZZ": 0.03, "MMM": 0.03, "AAA": 0.002}  # deliberately not alphabetical


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    pd.DataFrame({
        "company": ["Zed", "Mid", "Ace"], "ticker": list(VOLS), "purchase_date": [""] * 3,
    }).to_csv(tmp_path / "data" / "company_ticker.csv", index=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def fake_download(tickers, start=None, end=None, **kwargs):
    """Like yfinance: (field, ticker) columns, sorted by ticker."""
    tickers = sorted([tickers] if isinstance(tickers, str) else tickers)
    rng = np.random.default_rng(1)
    dates = pd.bdate_range(start, end)
    close = {("Close", t): 100 * np.cumprod(1 + rng.normal(0.0005, VOLS[t], len(dates)))
             for t in tickers}
    return pd.DataFrame(close, index=dates)


def empty_download(*args, **kwargs):
    return pd.DataFrame()


def failing_download(*args, **kwargs):
    raise ConnectionError("offline")


def load(page):
    return AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300).run()


def by_label(elements, label):
    return next(e for e in elements if label in e.label)


@pytest.mark.parametrize("download", [empty_download, failing_download])
@pytest.mark.parametrize("page", ["Individual_Stock_Analysis.py", "Portfolio_Analysis.py"])
def test_page_reports_missing_data(workdir, monkeypatch, page, download):
    monkeypatch.setattr(yf, "download", download)
    at = load(page)
    assert not at.exception
    assert any("No data available" in e.value for e in at.error)


def test_stock_page_renders_metrics(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", fake_download)
    at = load("Individual_Stock_Analysis.py")
    assert not at.exception
    assert not at.error


@pytest.mark.parametrize("unit, offset", [
    ("week", pd.DateOffset(weeks=54)), ("month", pd.DateOffset(months=24))])
def test_stock_page_time_range_is_in_calendar_time(workdir, monkeypatch, unit, offset):
    starts = []
    monkeypatch.setattr(yf, "download",
                        lambda *args, start, end: (starts.append(start), pd.DataFrame())[1])
    at = load("Individual_Stock_Analysis.py")
    by_label(at.sidebar.radio, "Time Unit").set_value(unit).run()
    expected = pd.Timestamp.now().normalize() - offset
    assert abs(pd.Timestamp(starts[-1]) - expected) <= pd.Timedelta(days=2)


def run_portfolio(at):
    by_label(at.sidebar.slider, "Paths").set_value(500)
    by_label(at.sidebar.slider, "Portfolios").set_value(2000)
    by_label(at.sidebar.slider, "Loss Tolerance").set_value(35)
    return by_label(at.button, "Run Markowitz").click().run()


def test_weights_are_shown_next_to_their_own_ticker(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", fake_download)
    np.random.seed(0)
    at = run_portfolio(load("Portfolio_Analysis.py"))
    assert not at.exception
    normal_table = at.dataframe[0].value.set_index("ticker")
    assert normal_table["opt_weights"].idxmax() == "AAA"  # by far the least volatile


def test_sliders_reach_the_model(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", fake_download)
    models, paths = [], []
    plot, sample = ModernPortfolioTheory.plot_frontier, ModernPortfolioTheory.sample_mixed_returns
    monkeypatch.setattr(ModernPortfolioTheory, "plot_frontier",
                        lambda self: (models.append(self), plot(self))[1])
    monkeypatch.setattr(ModernPortfolioTheory, "sample_mixed_returns",
                        lambda self: (paths.append(1), sample(self))[1])
    at = run_portfolio(load("Portfolio_Analysis.py"))
    assert not at.exception
    assert [m._results.shape[1] for m in models] == [2000, 2000]
    assert [m.big_loss for m in models] == [0.35, 0.35]
    assert len(paths) == 2 * 500


def test_unreachable_min_return_shows_an_error(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", fake_download)
    at = load("Portfolio_Analysis.py")
    by_label(at.sidebar.slider, "Minimum Annual Return").set_value(100)
    at = run_portfolio(at)
    assert not at.exception
    assert any("minimum return" in e.value for e in at.error)


def edit_list(at, button, company="", ticker=""):
    by_label(at.sidebar.text_input, "Company").set_value(company)
    by_label(at.sidebar.text_input, "Ticker").set_value(ticker)
    return by_label(at.sidebar.button, button).click().run()


def saved_tickers(workdir):
    return pd.read_csv(workdir / "data" / "company_ticker.csv")["ticker"].tolist()


def test_company_list_can_be_edited(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", empty_download)
    at = edit_list(load("Individual_Stock_Analysis.py"), "Add", "New", "NEW")
    assert saved_tickers(workdir) == ["NEW", "ZZZ", "MMM", "AAA"]
    at = edit_list(at, "Add", "Other name", "NEW")  # duplicate ticker
    assert saved_tickers(workdir) == ["NEW", "ZZZ", "MMM", "AAA"]
    edit_list(at, "Del", ticker="NEW")
    assert saved_tickers(workdir) == ["ZZZ", "MMM", "AAA"]


def test_deleting_an_unknown_company_warns(workdir, monkeypatch):
    monkeypatch.setattr(yf, "download", empty_download)
    at = edit_list(load("Individual_Stock_Analysis.py"), "Del", "Nobody")
    assert any("not found" in w.value for w in at.warning)

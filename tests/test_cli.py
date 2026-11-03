import pandas as pd

from portfolio_performance import cli, data
from portfolio_performance.pipeline import Dataset

from conftest import synthetic_monthly, synthetic_panel, synthetic_rates


def test_run_from_a_sample_folder(tmp_path, capsys):
    monthly = synthetic_monthly(start="2014-01-31", months=150)
    fx, tbill, deposit = synthetic_rates(start="2013-12-31", months=151)
    panel = synthetic_panel()
    latest = panel[panel["quarter"] == panel["quarter"].max()]
    peers = pd.DataFrame({"vintage": latest["initial_date"].dt.year, "irr": latest["irr"], "tvpi": latest["multiple"]})
    data.save_sample(Dataset(monthly, fx, tbill, deposit, panel, peers), tmp_path / "sample")
    loaded = data.load_sample(tmp_path / "sample")
    assert loaded.monthly.shape == monthly.shape
    assert len(loaded.panel) == len(panel)
    code = cli.main(["run", "--sample", "--sample-dir", str(tmp_path / "sample"), "--out", str(tmp_path / "out")])
    assert code == 0
    assert "Quarterly review to" in capsys.readouterr().out
    report = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert report.startswith("<!doctype html>")
    for name in ("performance.csv", "attribution_quarters.csv", "private_equity_horizons.csv", "pacing.csv"):
        assert (tmp_path / "out" / name).exists()

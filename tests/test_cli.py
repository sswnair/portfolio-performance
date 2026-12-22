import json

from portfolio_performance import cli


def test_run_from_the_sample(tmp_path, capsys):
    assert cli.main(["run", "--sample", "--out", str(tmp_path)]) == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "Quarterly review to 2026-09-30" in out
    assert "an estimate" in out
    html = (tmp_path / "report.html").read_text()
    assert "Total Portfolio Performance and Attribution" in html and "\u2014" not in html and "\u2013" not in html
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["as_of"] == "2026-09-30" and summary["reports"]["quarterly"] == 11
    for name in ("ctf_quarters.csv", "attribution_quarters.csv", "managers_history.csv", "estimate_daily.csv", "private_equity_weight.csv"):
        assert (tmp_path / name).exists()


def test_a_missing_cache_is_an_error(tmp_path, capsys):
    # Without downloaded prices there is no estimate to make.
    assert cli.main(["run", "--cache", str(tmp_path / "nothing"), "--out", str(tmp_path / "out")]) == cli.EXIT_ERROR
    assert "portfolio-performance download" in capsys.readouterr().err

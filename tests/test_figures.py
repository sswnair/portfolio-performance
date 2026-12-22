"""The figures scripts/make_figures.py draws from a run of the sample."""

import importlib.util
import json
import pathlib
import xml.etree.ElementTree as ET

from portfolio_performance import cli

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"


def test_three_figures_from_a_run(tmp_path):
    run = tmp_path / "run"
    assert cli.main(["run", "--sample", "--out", str(run)]) == cli.EXIT_OK
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    assert figures.main(["--run", str(run), "--out", str(tmp_path / "figures")]) == 0
    summary = json.loads((run / "summary.json").read_text())
    for name in ("estimate", "attribution", "private-equity"):
        text = (tmp_path / "figures" / f"{name}.svg").read_text()
        ET.fromstring(text)
        assert "\u2014" not in text and "\u2013" not in text
    estimate = (tmp_path / "figures" / "estimate.svg").read_text()
    # The line ends at the latest estimate, $194.3bn on December 21, 2026.
    assert f"${summary['estimate']['value'] / 1e9:,.1f}bn" == "$194.3bn" and "$194.3bn" in estimate
    assert "Target 23%" in (tmp_path / "figures" / "private-equity.svg").read_text()
    attribution = (tmp_path / "figures" / "attribution.svg").read_text()
    assert "\u221212.4" in attribution and "Ten quarters from March 31, 2024" in attribution

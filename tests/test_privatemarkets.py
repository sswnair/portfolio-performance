import numpy as np
import pandas as pd
import pytest

from portfolio_performance import private as pe
from portfolio_performance import privatemarkets as pm

from conftest import synthetic_monthly, synthetic_panel


@pytest.fixture(scope="module")
def program():
    monthly = synthetic_monthly(start="2018-01-31", months=110)
    panel = synthetic_panel()
    latest = panel[panel["quarter"] == panel["quarter"].max()]
    # Six made-up peers around each fund, so every vintage has enough to rank.
    peers = pd.concat([pd.DataFrame({"vintage": latest["initial_date"].dt.year, "irr": latest["irr"] * k, "tvpi": latest["multiple"] * k,
                                     "sold": False}) for k in (0.7, 0.85, 0.95, 1.05, 1.15, 1.3)], ignore_index=True)
    return pm.analyze(panel, peers, monthly["ACWI"], monthly["^SP500TR"])


def test_index_levels_rebuild_the_index():
    monthly = pd.Series([0.10, -0.10, 0.05], index=pd.date_range("2024-01-31", periods=3, freq="ME"))
    levels = pm.index_levels(monthly)
    assert levels.loc["2024-03-31"] == pytest.approx(1.10 * 0.90 * 1.05)
    assert levels.loc["2023-12-31"] == 1.0


def test_horizons_cover_one_three_and_five_years_and_the_whole_period(program):
    assert list(program.horizons.index) == ["1 year", "3 years", "5 years", "Whole period"]
    assert (program.horizons["ks_pme"] > 0).all()


def test_point_to_point_window_starts_from_the_nav(program):
    start = program.as_of - pd.offsets.QuarterEnd(4)
    g = pe.window_grouped(program.flows, start, program.as_of)
    held = program.panel[program.panel["quarter"] == start]["nav"].sum()
    assert g["start_nav"].iloc[0] == pytest.approx(held)
    assert g.index[0] == start and g.index[-1] == program.as_of


def test_strategies_add_up_to_the_program(program):
    assert program.strategies["funds"].sum() == program.totals["funds"]
    assert program.strategies["nav"].sum() == pytest.approx(program.totals["nav"])


def test_vintages_are_ranked_only_when_old_enough(program):
    v = program.vintages
    young = np.array([isinstance(i, (int, np.integer)) and i >= program.as_of.year - 2 for i in v.index])
    assert not v.loc[young, "ranked"].any()
    ranked = v[v["ranked"]]
    assert (ranked[["q1", "q2", "q3", "q4"]].sum(axis=1) == ranked["funds"]).all()


def test_sold_peers_and_thin_vintages_are_left_out():
    peers = pd.DataFrame({"vintage": [2015] * 6 + [2016] * 4, "irr": [0.05, 0.08, 0.10, 0.12, 0.15, 0.90] + [0.1] * 4,
                          "tvpi": [1.2, 1.4, 1.5, 1.6, 1.8, 3.0] + [1.5] * 4, "sold": [False] * 5 + [True] + [False] * 4})
    breaks_irr, _ = pm.peer_breaks(peers)
    # 2015 keeps its five unsold funds; 2016 has only four and drops out.
    assert list(breaks_irr.index) == [2015]
    assert breaks_irr.loc[2015, "median"] == pytest.approx(0.10)
    assert breaks_irr.loc[2015, "funds"] == 5


def test_early_vintages_share_one_row():
    latest = pd.DataFrame({
        "quarter": pd.Timestamp("2026-03-31"), "vintage": [1995, 1998, 2001, 2001],
        "committed": [10.0, 20.0, 30.0, 40.0], "paid_in": [10.0, 20.0, 30.0, 40.0], "distributed": [15.0, 30.0, 10.0, 0.0],
        "nav": [0.0, 0.0, 30.0, 50.0], "irr": [0.08, 0.12, 0.10, 0.14],
    })
    v = pm.by_vintage(latest, None)
    assert list(v.index) == ["Before 2000", 2001]
    # Before 2000: (15 + 30) / (10 + 20) = 1.5 times paid in, all of it distributed.
    assert v.loc["Before 2000", "tvpi"] == pytest.approx(1.5)
    assert v.loc["Before 2000", "funds"] == 2
    assert v.loc[2001, "tvpi"] == pytest.approx(90 / 70)


def test_small_funds_stay_out_of_the_composites():
    fund_r = pd.DataFrame({"fund": ["A", "B", "C"], "strategy": "Buyout", "quarter": pd.Timestamp("2026-03-31"),
                           "return": [0.02, 0.04, -0.90], "weight": [100e6, 50e6, 2e6]})
    c = pm.composites(fund_r)
    # C has $2 million, below the $10 million minimum: (0.02 * 100 + 0.04 * 50) / 150.
    assert c.iloc[0]["funds"] == 2
    assert c.iloc[0]["return"] == pytest.approx(4.0 / 150)
    assert c.iloc[0]["low"] == pytest.approx(0.02)


def test_composites_report_dispersion_only_with_six_funds(program):
    c = program.composites
    assert c.loc[c["funds"] < 6, "dispersion"].isna().all()
    assert c.loc[c["funds"] >= 6, "dispersion"].notna().all()
    assert ((c["return"] >= c["low"] - 1e-12) & (c["return"] <= c["high"] + 1e-12)).all()


def test_renamed_funds_are_linked():
    # Trident VII became Stone Point Fund VII in the December 2025 report
    # (figures from the September and December 2025 reports), and the
    # December 2023 report drops a full stop from KKR Asian Fund III.
    def row(quarter, fund, date, committed, paid, nav, dist, strategy="Corporate Finance/Buyout - Large"):
        return {"quarter": pd.Timestamp(quarter), "fund": fund, "strategy": strategy, "initial_date": pd.Timestamp(date),
                "committed": committed, "paid_in": paid, "unfunded": committed - paid, "nav": nav, "distributed": dist,
                "multiple": np.nan, "irr": np.nan}
    panel = pd.DataFrame([
        row("2025-09-30", "Trident VII, L.P.", "2017-10-30", 250e6, 304_619_216, 407_031_278, 293_152_413),
        row("2025-12-31", "Stone Point Fund VII, L.P.", "2017-10-30", 250e6, 306_050_364, 351_313_640, 353_821_318),
        row("2025-09-30", "KKR Asian Fund III, L.P.", "2018-02-12", 500e6, 469e6, 608e6, 262e6, "Corporate Finance/Buyout - Mega"),
        row("2025-12-31", "KKR Asian Fund III, L.P", "2018-02-12", 500e6, 477e6, 607e6, 303e6, "Corporate Finance/Buyout - Mega"),
        # Same start date but a different commitment: a different fund.
        row("2025-12-31", "Another Fund, L.P.", "2017-10-30", 100e6, 90e6, 80e6, 10e6),
    ])
    linked, links = pm.link_funds(panel)
    assert list(links["old_name"]) == ["Trident VII, L.P."]
    assert set(linked["fund"]) == {"Stone Point Fund VII, L.P.", "KKR Asian Fund III, L.P", "Another Fund, L.P."}
    flows = pe.quarterly_flows(linked)
    stone = flows[flows["fund"] == "Stone Point Fund VII, L.P."].set_index("quarter")
    assert stone.loc["2025-12-31", "contribution"] == pytest.approx(306_050_364 - 304_619_216)
    assert not flows["wound_up"].any()


def test_dimson_beta_of_a_lagged_copy():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0.02, 0.08, 40), index=pd.date_range("2016-03-31", periods=40, freq="QE"))
    p = 0.3 * m + 0.4 * m.shift(1)
    out = pm.dimson_beta(p.dropna(), m)
    assert out["beta_now"] == pytest.approx(0.3, abs=1e-9)
    assert out["summed"] == pytest.approx(0.7, abs=1e-9)

import numpy as np
import pandas as pd
import pytest

from portfolio_performance import ctf as ctfm


def small_fund():
    """Two quarters of a fund in two asset classes, worked by hand.
    At the end of the first quarter: public equity 60, fixed income 40.
    In the second: public equity returns 5% against a benchmark of 4%,
    fixed income 1% against 2%; targets 50/50; the fund 3.4%, its
    passive benchmark 2.8% and its IVA benchmark 3.0%."""
    q1, q2 = pd.Timestamp("2025-09-30"), pd.Timestamp("2025-12-31")
    allocation = pd.DataFrame({"quarter": [q1, q1, q2, q2], "asset_class": ["Public Equity", "Fixed Income"] * 2,
                               "market_value": [60.0, 40.0, 63.0, 40.4], "weight": [0.6, 0.4, 0.609, 0.391],
                               "weight_with_overlay": [0.6, 0.4, 0.609, 0.391]})
    rows = []
    for q, total, fund, passive, iva, r, b in ((q1, 100.0, 0.01, 0.01, 0.01, (0.01, 0.01), (0.01, 0.01)),
                                              (q2, 103.4, 0.034, 0.028, 0.030, (0.05, 0.01), (0.04, 0.02))):
        rows += [{"quarter": q, "asset_class": "Total Fund", "role": "fund", "market_value": total, "qtr": fund},
                 {"quarter": q, "asset_class": "Total Fund", "role": "passive", "qtr": passive},
                 {"quarter": q, "asset_class": "Total Fund", "role": "iva", "qtr": iva},
                 {"quarter": q, "asset_class": "Public Equity", "role": "fund", "qtr": r[0]},
                 {"quarter": q, "asset_class": "Public Equity", "role": "benchmark", "qtr": b[0]},
                 {"quarter": q, "asset_class": "Fixed Income", "role": "fund", "qtr": r[1]},
                 {"quarter": q, "asset_class": "Fixed Income", "role": "benchmark", "qtr": b[1]}]
    unfunded = pd.DataFrame({"quarter": [q1], "asset_class": ["Private Equity"], "unfunded": [0.0]})
    schedule = pd.DataFrame({"effective": pd.Timestamp("2025-01-01"), "asset_class": ["Public Equity", "Fixed Income"], "target": [0.5, 0.5]})
    return ctfm.build(allocation, pd.DataFrame(rows), unfunded, schedule)


def test_effects_worked_by_hand():
    per_quarter, by_class = ctfm.effects(small_fund())
    q = per_quarter.loc[pd.Timestamp("2025-12-31")]
    # B = 0.5 * 4% + 0.5 * 2% = 3%. Allocation: 0.1 * (4% - 3%) + (-0.1) * (2% - 3%) = 0.2%.
    # Selection: 0.5 * 1% + 0.5 * (-1%) = 0; interaction 0.1 * 1% + (-0.1) * (-1%) = 0.2%.
    assert q["policy"] == pytest.approx(0.002)
    assert q["allocation"] == pytest.approx(0.002)
    assert q["selection"] == pytest.approx(0.002)
    assert q["other"] == pytest.approx(0.0, abs=1e-12)
    assert q[list(ctfm.EFFECTS)].sum() == pytest.approx(0.034 - 0.028)


def test_targets_in_force(sample):
    schedule = sample.targets
    before = ctfm.targets_at(schedule, "2025-12-17")
    after = ctfm.targets_at(schedule, "2025-12-18")
    assert before["Private Equity"] == pytest.approx(0.25) and before["Public Equity"] == pytest.approx(0.30)
    # The December 2025 policy: private equity 27% for 2026, and private
    # credit's 1.5% counted with fixed income's 18.5%.
    assert after["Private Equity"] == pytest.approx(0.27)
    assert after["Fixed Income"] == pytest.approx(0.20)
    assert ctfm.targets_at(schedule, "2027-01-01")["Private Equity"] == pytest.approx(0.26)
    assert after.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ctfm.targets_at(schedule, "2021-06-30")


def test_four_linked_quarters_match_each_reported_year(review):
    # The quarterly figures have two decimals, so rounding leaves at most a couple of hundredths of a point.
    assert review.one_year.abs().max().max() < 0.0002


def test_every_quarter_adds_up_and_the_rest_is_small(review):
    e = review.effects
    assert (e[list(ctfm.EFFECTS)].sum(axis=1) - (e["fund"] - e["passive"])).abs().max() < 1e-12
    assert e["other"].abs().max() < 0.001


def test_linked_effects_add_up_over_the_window(review):
    total = review.windows["all"]["total"]
    assert total[list(ctfm.EFFECTS)].sum() == pytest.approx(total["fund"] - total["passive"], abs=1e-12)
    classes = review.windows["all"]["classes"]
    assert classes.sum().sum() == pytest.approx(total["allocation"] + total["selection"], abs=1e-12)


def test_the_fund_is_the_sum_of_its_classes(review):
    ctf = review.ctf
    assert (ctf.market_values.sum(axis=1) - ctf.values).abs().max() < 10
    assert ctf.quarters[0] == pd.Timestamp("2024-03-31") and len(ctf.quarters) == 11

import pandas as pd
import pytest

from portfolio_performance import managers as mgr


def test_history_worked_by_hand():
    # Eight quarters with the benchmark at 2% each and the manager 1 point
    # ahead, behind, ahead and so on, then 3 points ahead in the last.
    # Excess: mean 0.5%; deviations from it 0.5, -1.5, ..., 2.5 points;
    # sum of squares 0.0014; sample variance 0.0014 / 7 = 0.0002.
    # Tracking error sqrt(0.0002) * 2 = 2.83%; information ratio 0.5% * 4 / 2.83% = 0.707.
    excess = [0.01, -0.01, 0.01, -0.01, 0.01, -0.01, 0.01, 0.03]
    quarters = pd.date_range("2024-03-31", periods=8, freq="QE")
    frame = pd.DataFrame({"quarter": quarters, "section": "Global", "group": "Total Global", "kind": "manager", "label": "A",
                          "benchmark": "MSCI ACWI IMI", "qtr": [0.02 + e for e in excess], "benchmark_qtr": 0.02, "excess": excess})
    h = mgr.history(frame).iloc[0]
    assert h["quarters"] == 8 and h["hit_rate"] == pytest.approx(5 / 8)
    assert h["tracking_error"] == pytest.approx(0.0002 ** 0.5 * 2)
    assert h["information_ratio"] == pytest.approx(0.005 * 4 / (0.0002 ** 0.5 * 2))


def test_too_few_quarters_for_tracking_error():
    frame = pd.DataFrame({"quarter": pd.date_range("2026-03-31", periods=3, freq="QE"), "section": "Global", "group": "Total Global",
                          "kind": "manager", "label": "B", "benchmark": "MSCI ACWI IMI", "qtr": [0.01, 0.02, 0.03],
                          "benchmark_qtr": [0.02, 0.02, 0.02], "excess": [-0.01, 0.0, 0.01]})
    h = mgr.history(frame).iloc[0]
    assert pd.isna(h["tracking_error"]) and pd.isna(h["information_ratio"])


def test_each_manager_is_measured_against_its_own_market(review):
    ex = review.managers.excess
    ss = ex[(ex["label"] == "State Street") & (ex["quarter"] == pd.Timestamp("2026-09-30"))].iloc[0]
    # The September 2026 report: State Street 1.21%, the developed benchmark 1.17%.
    assert ss["group"] == "Total Developed"
    assert ss["benchmark_qtr"] == pytest.approx(0.0117)


def test_the_us_index_mandate_tracks_its_index(review):
    h = review.managers.history.set_index(["section", "manager"])
    assert h.loc[("U.S.", "BlackRock Trust Company"), "tracking_error"] < 0.001


def test_latest_values_add_up_to_public_equity(review):
    lt = review.managers.latest
    assert lt["share"].sum() == pytest.approx(1.0, abs=0.01)
    assert (lt["market_value"] > 0).all()

"""data/sample holds real data. A full review of it is checked against the
numbers the README quotes, so a change that moves them shows up here."""

import pytest

from portfolio_performance import data, pipeline


@pytest.fixture(scope="module")
def review():
    return pipeline.run(data.load_sample())


def test_the_sample_covers_what_the_readme_says():
    sample = data.load_sample()
    assert sample.monthly.index[0].strftime("%Y-%m") == "2006-02"
    assert sample.monthly.index[-1].strftime("%Y-%m-%d") == "2026-09-30"
    assert sample.panel["quarter"].nunique() == 13
    assert len(sample.peers) == 453 and int(sample.peers["sold"].sum()) == 94


def test_total_fund_against_policy(review):
    perf = review.performance
    assert review.as_of.strftime("%Y-%m-%d") == "2026-09-30"
    assert perf.loc["Total fund", "1y"] == pytest.approx(0.1018, abs=5e-5)
    assert perf.loc["Policy benchmark", "1y"] == pytest.approx(0.1222, abs=5e-5)
    assert perf.loc["Total fund", "inception"] == pytest.approx(0.0760, abs=5e-5)
    assert perf.loc["Policy benchmark", "inception"] == pytest.approx(0.0666, abs=5e-5)
    att = review.attribution
    assert att.loc["selection", "1y"] + att.loc["interaction", "1y"] == pytest.approx(-0.0241, abs=5e-5)
    assert att.loc["selection", "inception"] + att.loc["interaction", "inception"] == pytest.approx(0.00925, abs=5e-5)


def test_currency(review):
    c = review.currency["inception"]
    assert c["total"] == pytest.approx(-0.0020, abs=5e-5)
    assert c["unhedged"] == pytest.approx(0.0018, abs=5e-5)
    assert c["hedged"] == pytest.approx(-0.0038, abs=5e-5)


def test_managers(review):
    by_fund = {m.fund: m for m in review.managers}
    assert by_fund["PTTRX"].alpha_t == pytest.approx(2.36, abs=0.01)
    assert by_fund["AEPGX"].stats["active"] == pytest.approx(0.0118, abs=5e-5)
    assert by_fund["AGTHX"].stats["active"] == pytest.approx(-0.0008, abs=5e-5)


def test_private_equity(review):
    pm = review.program
    three = pm.horizons.loc["3 years"]
    assert three["irr"] == pytest.approx(0.0859, abs=5e-5)
    assert three["long_nickels"] == pytest.approx(0.1706, abs=5e-5)
    assert three["ks_pme"] == pytest.approx(0.8454, abs=5e-5)
    assert pm.reported["irr"].iloc[0] == pytest.approx(0.1337)
    assert pm.reported["irr"].iloc[-1] == pytest.approx(0.1310)
    assert len(pm.renamed) == 6
    ranked = pm.vintages[pm.vintages["ranked"]]
    assert int(ranked[["q1", "q2", "q3", "q4"]].to_numpy().sum()) == 288
    assert int((ranked["q1"] + ranked["q2"]).sum()) == 143


def test_pacing(review):
    pc = review.pacing
    assert pc["share"] == pytest.approx(0.0285, abs=5e-5)
    assert pc["reached"] == 11
    assert pc["shocked"].loc[11, "pe_share"] == pytest.approx(0.1897, abs=5e-5)
    assert (pc["back_keep"], pc["back_pause"]) == (20, 14)

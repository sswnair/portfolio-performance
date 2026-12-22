"""Runs the review from a dataset: the CTF against its benchmarks and its
peers, the public equity managers, the private equity program, the private
equity weight, and the daily estimate."""

from __future__ import annotations

import dataclasses
from functools import partial

import pandas as pd

from . import ctf as ctfm
from . import managers as mgr
from . import nowcast
from . import pacing
from . import privatemarkets as pm
from .data import check_monthly


@dataclasses.dataclass
class Dataset:
    """Everything a review needs, already parsed.

    allocation      page 4 of each quarterly report
    performance     page 5: returns of the fund, each class and the benchmarks
    managers        page 6: public equity managers' returns
    manager_values  page 7: their market values
    unfunded        unfunded commitments by class, and each report's total
    monthly         market value of each defined benefit plan at each month end
    targets         policy target of each class and the date it took effect
    annual          figures from the annual reports, June 2021 to June 2023
    daily           daily total returns of the index funds in the estimate
    index_monthly   monthly total returns of ACWI and the S&P 500
    panel           every fund in every private equity report
    peers           Oregon's funds in its latest report: vintage, irr, tvpi
    reported        each private equity report's total line
    notes           problems found in the sources while reading them
    """

    allocation: pd.DataFrame
    performance: pd.DataFrame
    managers: pd.DataFrame
    manager_values: pd.DataFrame
    unfunded: pd.DataFrame
    monthly: pd.DataFrame
    targets: pd.DataFrame
    annual: pd.DataFrame
    daily: pd.DataFrame
    index_monthly: pd.DataFrame
    panel: pd.DataFrame
    peers: pd.DataFrame | None
    reported: pd.DataFrame | None
    notes: list


@dataclasses.dataclass
class Review:
    as_of: pd.Timestamp
    ctf: ctfm.CTF
    one_year: pd.DataFrame
    effects: pd.DataFrame
    by_class: pd.DataFrame
    windows: dict
    managers: mgr.Managers
    program: pm.Program
    weights: pd.DataFrame
    june: pd.DataFrame
    fiscal_years: pd.DataFrame
    pacing_params: pacing.Params
    pacing_fit: pd.DataFrame
    model_check: dict
    year_ahead: dict
    estimate: nowcast.Estimate
    backtest: pd.DataFrame
    proxies: pd.DataFrame
    monthly_check: pd.DataFrame
    flagged_months: pd.DataFrame
    latest_month: tuple | None
    notes: list
    sources: dict
    targets: pd.DataFrame


def source_dates(data: Dataset, quarters) -> dict:
    """How current each source is: the dates of the first and latest
    figures read from it."""
    months = pd.to_datetime(data.monthly["month"])
    adopted = data.targets["adopted"].dropna() if "adopted" in data.targets else pd.Series(dtype="datetime64[ns]")
    peers = data.peers["as_of"].dropna() if data.peers is not None and "as_of" in data.peers else pd.Series(dtype=object)
    return {
        "quarterly": (quarters[0], quarters[-1]),
        "monthly": (months.max() if len(months) else None, sorted(months.dt.year.unique().tolist())),
        "policy": pd.Timestamp(adopted.max()) if len(adopted) else None,
        "private_equity": (data.panel["quarter"].min(), data.panel["quarter"].max()),
        "oregon": pd.Timestamp(peers.iloc[0]) if len(peers) else None,
        "prices": data.daily.index.max(),
    }


def attribution_windows(effects: pd.DataFrame, by_class: pd.DataFrame) -> dict:
    """The latest quarter, the last four quarters and every quarter with an
    attribution, each linked, with the effects of each asset class."""
    quarters = effects.index
    out = {}
    for name, q in (("quarter", quarters[-1:]), ("year", quarters[-4:]), ("all", quarters)):
        if len(q):
            out[name] = {"quarters": q, "total": ctfm.linked(effects, q), "classes": ctfm.linked_by_class(by_class, effects, q)}
    return out


def run(data: Dataset) -> Review:
    fund = ctfm.build(data.allocation, data.performance, data.unfunded, data.targets)
    effects, by_class = ctfm.effects(fund)
    program = pm.analyze(data.panel, data.peers, data.index_monthly["ACWI"], data.index_monthly["^SP500TR"], data.reported)
    observed = pacing.profile(program.panel)
    params = pacing.fit(observed)
    targets = partial(ctfm.targets_at, data.targets)
    flagged, notes = check_monthly(data.monthly, fund.values)
    estimate = nowcast.estimate(fund, data.daily, data.allocation)
    totals = data.monthly[data.monthly["plan"] == "Total"].copy()
    totals["month"] = pd.to_datetime(totals["month"])
    after = totals[(totals["month"] > estimate.base) & ~totals["month"].isin(set(pd.to_datetime(flagged["month"])) if len(flagged) else set())]
    latest_month = None
    if len(after):
        row = after.sort_values("month").iloc[-1]
        check = nowcast.monthly_check(fund, data.daily, data.allocation, after.assign(plan="Total"))
        latest_month = (row["month"], float(row["market_value"]), float(check["estimate"].iloc[-1]) if len(check) else float("nan"))
    return Review(
        as_of=fund.quarters[-1], ctf=fund, one_year=ctfm.one_year_check(fund, data.performance), effects=effects, by_class=by_class,
        windows=attribution_windows(effects, by_class), managers=mgr.analyze(data.managers, data.manager_values), program=program,
        weights=pacing.pe_weights(fund.weights["Private Equity"], fund.values, data.annual, targets),
        june=pacing.june_values(data.annual), fiscal_years=pacing.fiscal_years(data.annual), pacing_params=params,
        pacing_fit=observed.join(pacing.model_profile(params, int(observed.index.max())).add_suffix("_model")),
        model_check=pacing.model_check(program.panel), year_ahead=pacing.year_ahead(program.panel, params),
        estimate=estimate, backtest=nowcast.quarter_backtest(fund, data.daily, data.allocation),
        proxies=nowcast.proxy_check(fund, data.daily),
        monthly_check=nowcast.monthly_check(fund, data.daily, data.allocation, data.monthly, flagged),
        flagged_months=flagged, latest_month=latest_month, notes=list(data.notes) + notes,
        sources=source_dates(data, fund.quarters), targets=data.targets,
    )

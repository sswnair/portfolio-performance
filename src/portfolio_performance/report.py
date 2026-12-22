"""The quarterly review: one self-contained HTML page and the CSV files
behind it. Charts are inline SVG, styles and the small hover script are
inline, and nothing loads from the network."""

from __future__ import annotations

import html
import math
import pathlib
import re

import numpy as np
import pandas as pd

from . import charts
from .ctf import ASSET_CLASSES
from .nowcast import summary as error_summary
from .pipeline import Review
from .privatemarkets import MIN_COMPOSITE_NAV

# ---------------------------------------------------------------------------
# Formats

def pct(x, digits: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x * 100, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}%"


def pts(x, digits: int = 1, sign: bool = True) -> str:
    """Percentage points, for differences between returns."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x * 100, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}"


def num(x, digits: int = 2, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    value = round(x, digits) + 0.0
    return f"{value:{'+' if sign else ''}.{digits}f}"


def usd_bn(x) -> str:
    return f"{'-' if x < 0 else ''}${abs(x) / 1e9:,.1f}bn"


def usd_m(x) -> str:
    return f"${x / 1e6:,.0f} million"


def times(x, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{digits}f}x"


def esc(text) -> str:
    return html.escape(str(text))


def day(date) -> str:
    date = pd.Timestamp(date)
    return f"{date:%B} {date.day}, {date.year}"


def quarter_label(date) -> str:
    date = pd.Timestamp(date)
    return f"Q{(date.month - 1) // 3 + 1} {date.year}"


SMALL = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def count(n: int, start: bool = False) -> str:
    word = SMALL[n] if 0 <= n < len(SMALL) else str(n)
    return word.capitalize() if start else word



def joined(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


# ---------------------------------------------------------------------------
# Tables

def _is_number(text) -> bool:
    return bool(re.match(r"^[-+$€(]?\d", str(text))) or text in ("n/a", "")


def table_html(frame: pd.DataFrame, formats: dict, index_label: str = "", note_rows: set | None = None) -> str:
    first = frame.iloc[0] if len(frame) else None
    numeric = {c: first is not None and _is_number(f(first[c])) for c, f in formats.items()}
    head = f"<th>{esc(index_label)}</th>" + "".join(f'<th{"" if numeric[c] else " class=t"}>{esc(c)}</th>' for c in formats)
    body = []
    for idx, row in frame.iterrows():
        cls = ' class="sub"' if note_rows and idx in note_rows else ""
        cells = [f'<th scope="row">{esc(idx)}</th>']
        for col, fmt in formats.items():
            cells.append(f'<td{"" if numeric[col] else " class=t"}>{esc(fmt(row[col]))}</td>')
        body.append(f"<tr{cls}>{''.join(cells)}</tr>")
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'



STRATEGY_NAMES = {
    "Corporate Finance/Buyout - Mega": "Mega buyout", "Corporate Finance/Buyout - Large": "Large buyout",
    "Corporate Finance/Buyout - Mid": "Mid-size buyout", "Corporate Finance/Buyout - Small": "Small buyout",
    "Growth Equity": "Growth equity", "Venture Capital": "Venture capital", "Co-Investment": "Co-investment",
    "Distressed Debt": "Distressed debt", "Special Situation": "Special situations", "Mezzanine": "Mezzanine",
    "Real Estate - Debt": "Real estate debt",
}


def strategy_name(name: str, start: bool = True) -> str:
    out = STRATEGY_NAMES.get(name, name)
    return out if start else out[0].lower() + out[1:]



CSS = """
:root {
  color-scheme: light;
  --bg: #fcfcfb; --panel: #ffffff; --ink: #0b0b0b; --ink-2: #52514e; --ink-3: #7a7974;
  --rule: #e4e3df; --grid: #ecebe7;
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #6250d6;
  --pos: #1baf7a; --neg: #e34948; --band: #86b6ef;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
    --rule: #3a3a37; --grid: #2e2e2b;
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #9085e9;
    --pos: #199e70; --neg: #e66767; --band: #256abf;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --bg: #1a1a19; --panel: #222220; --ink: #f0efec; --ink-2: #c3c2b7; --ink-3: #9a998f;
  --rule: #3a3a37; --grid: #2e2e2b;
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #9085e9;
  --pos: #199e70; --neg: #e66767; --band: #256abf;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 860px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 8px; padding-top: 16px; border-top: 1px solid var(--rule); }
h3 { font-size: 15px; margin: 20px 0 6px; }
.sub { color: var(--ink-2); margin: 0 0 16px; }
.note { color: var(--ink-2); font-size: 13px; }
.qa { margin: 14px 0; }
.qa .q { font-weight: 600; }
.qa .a { margin: 4px 0 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 20px 0; }
.tile { background: var(--panel); border: 1px solid var(--rule); border-radius: 8px; padding: 12px 14px; }
.tile .k { color: var(--ink-2); font-size: 13px; }
.tile .v { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }
.table-wrap { overflow-x: auto; margin: 8px 0 4px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--rule); text-align: right; white-space: nowrap; }
thead th { white-space: normal; vertical-align: bottom; color: var(--ink-2); font-weight: 600; }
@media (min-width: 1120px) { .table-wrap { margin-left: -100px; margin-right: -100px; } }
th:first-child, td:first-child { text-align: left; }
tbody th { font-weight: 500; }
tr.sub th, tr.sub td { color: var(--ink-2); }
td.t, th.t { text-align: left; }
.chart { width: 100%; height: auto; display: block; margin: 4px 0; overflow: visible; }
.chart text { font-size: 12px; }
.chart .axis { fill: var(--ink-2); }
.chart .value, .chart .direct { fill: var(--ink); }
.chart .grid { stroke: var(--grid); stroke-width: 1; }
.chart .baseline { stroke: var(--ink-3); stroke-width: 1; }
.chart .step { stroke: var(--ink-3); stroke-width: 1; stroke-dasharray: 2 2; }
.chart .band { opacity: 0.35; }
.chart .line { fill: none; stroke-width: 2; stroke-linejoin: round; }
.chart .dot { stroke: var(--bg); stroke-width: 2; }
.chart .leader { fill: none; stroke-width: 1; }
.chart .crosshair { stroke: var(--ink-3); stroke-width: 1; }
.chart .hit { fill: transparent; cursor: crosshair; }
.legend-row { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 8px 0 0; font-size: 13px; color: var(--ink-2); }
.key { display: inline-flex; align-items: center; gap: 6px; }
.key i { display: inline-block; width: 20px; height: 0; border-top: 2px solid var(--c); }
.key i.dashed { border-top-style: dashed; }
.key b.sq { display: inline-block; width: 12px; height: 12px; border-radius: 3px; }
#tip { position: fixed; pointer-events: none; background: var(--panel); color: var(--ink); border: 1px solid var(--rule);
  border-radius: 6px; padding: 6px 9px; font-size: 12.5px; box-shadow: 0 2px 8px rgba(0,0,0,.12); display: none; z-index: 10;
  font-variant-numeric: tabular-nums; max-width: 340px; }
#tip .sw { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; }
"""


SCRIPT = """
(function () {
  var tip = document.getElementById('tip');
  function show(html, e) { tip.innerHTML = html; tip.style.display = 'block'; move(e); }
  function move(e) {
    var x = e.clientX + 14, y = e.clientY + 14, r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = e.clientY - r.height - 14;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  function hide() { tip.style.display = 'none'; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]; }); }
  document.querySelectorAll('[data-tip]').forEach(function (el) {
    el.addEventListener('mouseenter', function (e) { show(esc(el.getAttribute('data-tip')), e); });
    el.addEventListener('mousemove', move);
    el.addEventListener('mouseleave', hide);
  });
  document.querySelectorAll('rect.hit').forEach(function (rect) {
    var d = JSON.parse(rect.getAttribute('data-line')), svg = rect.ownerSVGElement, cross = svg.querySelector('.crosshair');
    var n = d.dates.length;
    rect.addEventListener('mousemove', function (e) {
      var pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      var p = pt.matrixTransform(svg.getScreenCTM().inverse());
      var i = 0, best = Infinity;
      for (var k = 0; k < n; k++) { var gap = Math.abs(d.xs[k] - p.x); if (gap < best) { best = gap; i = k; } }
      var cx = d.xs[i];
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
      var rows = d.series.map(function (s) {
        return '<div><span class="sw" style="background:var(' + s.color + ')"></span>' + esc(s.name) + ': <b>' + esc(s.values[i]) + '</b></div>';
      });
      show('<div><b>' + esc(d.dates[i]) + '</b></div>' + rows.join(''), e);
    });
    rect.addEventListener('mouseleave', function () { cross.setAttribute('visibility', 'hidden'); hide(); });
  });
})();
"""



# ---------------------------------------------------------------------------
# Names

CLASS_BENCHMARKS = {
    "Fixed Income": "Bloomberg US Universal", "Tangible Assets": "US CPI a quarter earlier plus 4% a year",
    "Real Estate": "NCREIF property index a quarter earlier", "Public Equity": "MSCI ACWI IMI",
    "Private Equity": "MSCI ACWI IMI a quarter earlier plus 3% a year",
    "Innovation": "the benchmarks of its investments", "Cash": "90-day Treasury bills",
}
GROUP_BENCHMARKS = {
    "Total Global": "MSCI ACWI IMI", "Total Non-U.S. Equity": "MSCI ACWI ex US IMI", "Total Developed": "MSCI World ex US IMI",
    "Total Emerging": "MSCI Emerging Markets IMI", "Total U.S. Equity": "MSCI US IMI",
}
GROUP_NAMES = {"Total Global": "Global", "Total Non-U.S. Equity": "Non-US", "Total Developed": "Non-US developed",
               "Total Emerging": "Emerging markets", "Total U.S. Equity": "US"}
EFFECT_NAMES = {"policy": "Policy mix (IVA less passive)", "allocation": "Weights away from target",
                "selection": "Returns within each class", "overlay": "Cash overlay", "other": "Other"}
LINES = {"fund": "Total fund", "passive": "Passive benchmark", "iva": "IVA benchmark", "tucs_public": "TUCS median, public funds over $1bn",
         "tucs_all": "TUCS median, public and corporate funds over $1bn"}
INDEX_MANDATE_TE = 0.01


def short_quarter(date) -> str:
    date = pd.Timestamp(date)
    return f"Q{(date.month - 1) // 3 + 1} {date.year}"


def manager_name(row) -> str:
    """GQG and LSV run both a global and an emerging markets mandate."""
    name = row["manager"]
    if name in ("GQG Partners", "LSV Asset Management"):
        return f"{name}, {'global' if row['section'] == 'Global' else 'emerging markets'}"
    return name


def index_like(history: pd.DataFrame) -> pd.Series:
    """Mandates whose quarterly excess returns barely move: tracking error
    under 1% a year over at least eight quarters."""
    return history["tracking_error"] < INDEX_MANDATE_TE


# ---------------------------------------------------------------------------
# The five answers

def _trailing(rv: Review, cls: str, role: str, horizon: str) -> float:
    try:
        return float(rv.ctf.trailing.loc[(cls, role), horizon])
    except KeyError:
        return math.nan


def answers(rv: Review) -> list[tuple[str, str]]:
    out = []
    t = lambda role, h: _trailing(rv, "Total Fund", role, h)  # noqa: E731
    allw = rv.windows["all"]
    tot, cls = allw["total"], allw["classes"]
    q = allw["quarters"]
    start = q[0] - pd.offsets.QuarterEnd(1)
    year1, year10 = t("fund", "1y") - t("passive", "1y"), t("fund", "10y") - t("passive", "10y")
    lead = {(True, True): "Yes, over the last year and over ten years.", (False, True): "Not over the last year, but over ten years it has.",
            (True, False): "Over the last year, yes. Over ten years, no.", (False, False): "No, neither over the last year nor over ten years."
            }[(year1 > 0, year10 > 0)]
    q1 = (
        f"{lead} In the year to {day(rv.as_of)} the CTF returned {pct(t('fund', '1y'))} against {pct(t('passive', '1y'))} for its passive "
        f"benchmark and {pct(t('iva', '1y'))} for its implementation value added (IVA) benchmark. Over ten years it returned "
        f"{pct(t('fund', '10y'))} a year against {pct(t('passive', '10y'))} and {pct(t('iva', '10y'))}. In the {count(len(q))} quarters from "
        f"{day(start)} the fund gained {pct(tot['fund'])} and the passive benchmark {pct(tot['passive'])}. The policy mix gave "
        f"{pts(tot['policy'])} points, weights away from target {pts(tot['allocation'])}, the returns within each asset class against "
        f"its own benchmark {pts(tot['selection'])}, the cash overlay {pts(tot['overlay'])} and the rest {pts(tot['other'])}. Private equity "
        f"alone gave {pts(cls.loc['Private Equity', 'selection'])} points: its benchmark is the MSCI ACWI IMI a quarter earlier plus 3% a "
        f"year, and in two strong years for stocks its own marks rose far less."
    )
    out.append(("Did the CTF beat its benchmarks, and where did the difference come from?", q1))

    hist = rv.managers.history
    full = hist[hist["quarters"] == hist["quarters"].max()]
    active = full[~index_like(full)].sort_values("excess_a_year", ascending=False)
    index_mandates = full[index_like(full)]
    winners = active[active["excess_a_year"] > 0]
    losers = active[active["excess_a_year"] <= 0]
    word = lambda frame: joined([f"{manager_name(r)} ({pts(r['excess_a_year'])})" for _, r in frame.iterrows()])  # noqa: E731
    comp = rv.managers.composites.set_index("composite")
    us = rv.managers.latest[rv.managers.latest["section"] == "U.S."]
    q2 = (
        f"Some did. {count(len(active), start=True)} active managers ran money for WSIB through all {count(int(hist['quarters'].max()))} "
        f"quarterly reports. Against their benchmarks, in points a year after fees, {word(winners)} came out ahead, and {word(losers)} "
        f"fell behind. The global composite trailed the MSCI ACWI IMI by {pts(abs(comp.loc['Total Global', 'excess_a_year']), sign=False)} "
        f"points a year and the non-US composite {'beat' if comp.loc['Total Non-U.S. Equity', 'excess_a_year'] > 0 else 'trailed'} its "
        f"benchmark by {pts(abs(comp.loc['Total Non-U.S. Equity', 'excess_a_year']), sign=False)}. "
        f"{count(len(index_mandates), start=True)} mandates track their indices within {pct(index_mandates['tracking_error'].max(), 2)} a year, "
        f"among them the US mandate, which holds {pct(float(us['share'].sum()), 0)} of public equity."
    )
    out.append(("Did the public equity managers add value?", q2))

    peers = rv.ctf.total
    beat = int((peers["fund"] > peers["tucs_public"]).sum())
    horizons = [(h, w) for h, w in (("1y", "one year"), ("3y", "three years"), ("5y", "five years"), ("10y", "ten years"))
                if not math.isnan(t("tucs_public", h))]
    q3 = (
        "Against the median US public pension fund over $1 billion in the TUCS survey, which WSIB adjusts for its own fees: "
        + "; ".join(f"over {w}, {pct(t('fund', h))} against {pct(t('tucs_public', h))}" for h, w in horizons)
        + f". The CTF beat the median in {count(beat)} of the {count(len(peers))} quarters since {day(rv.ctf.quarters[0] - pd.offsets.QuarterEnd(1))}. "
        f"A fund with more private equity than its peers trails them when public markets run ahead, because its private marks follow "
        f"a quarter or more later."
    )
    out.append(("How did the CTF do against other large public funds?", q3))

    pmk = rv.program
    hz = pmk.horizons
    longest, span = hz.iloc[-1], hz.index[-1]
    sp = pmk.horizons_sp500.loc[span]
    n_years = (longest["end"] - longest["start"]).days / 365.25
    q4 = (
        f"{'Yes' if longest['ks_pme'] > 1 else 'No'}. From {day(longest['start'])} to {day(longest['end'])}, the "
        f"{num(n_years, 1).rstrip('0').rstrip('.')} years the private equity reports cover, the program earned an IRR of {pct(longest['irr'])}. "
        f"The same cash flows in the MSCI ACWI would have earned {pct(longest['long_nickels'])}. The Kaplan-Schoar PME is "
        f"{num(longest['ks_pme'])} and direct alpha {pct(longest['direct_alpha'], sign=True)} a year. Against the S&P 500 the PME is "
        f"{num(sp['ks_pme'])}."
    )
    if pmk.reported is not None and len(pmk.reported):
        rep = pmk.reported["irr"].dropna()
        q4 += f" WSIB's own since-inception IRR, which runs back to 1981, is {pct(rep.iloc[-1])}, against {pct(rep.iloc[0])} in {rep.index[0]:%B %Y}."
    ranked = pmk.vintages[pmk.vintages["ranked"]]
    if len(ranked):
        funds = int(ranked[["q1", "q2", "q3", "q4"]].to_numpy().sum())
        top_half = float((ranked["q1"] + ranked["q2"]).sum() / max(funds, 1))
        q4 += f" Against Oregon's funds of the same vintage, {pct(top_half, 0)} of WSIB's {funds} ranked funds sit in the top half by IRR."
    out.append(("Did private equity beat public markets once the timing of cash flows is taken into account?", q4))

    w = rv.weights
    now = w.iloc[-1]
    fy = rv.fiscal_years
    f22, f23 = fy.loc[2022], fy.loc[2023]
    mc, ya = rv.model_check, rv.year_ahead
    june22 = w.loc[pd.Timestamp("2022-06-30")] if pd.Timestamp("2022-06-30") in w.index else None
    if june22 is not None and pd.notna(june22["high"]):
        side = "above" if f22["drift_weight"] > june22["high"] else "within"
        drift_range = f", {side} the {target_pct(june22['high'])} top of its range"
    else:
        drift_range = ""
    q5 = (
        f"Private equity was {pct(now['weight'])} of the CTF on {day(w.index[-1])}, against a target of {pct(now['target'], 0)} for "
        f"{w.index[-1].year} and a range of {pct(now['low'], 0)} to {pct(now['high'], 0)}.{_policy_path(rv)} In the year to June 2022 "
        f"public equities lost {pct(abs(f22['public_equity_return']))} and bonds "
        f"{pct(abs(f22['fixed_income_return']))}, while private equity, reported a quarter late, gained {pct(f22['pe_return'])}. With no "
        f"money moving, that alone would have taken it from {pct(f22['start_weight'])} of the fund to {pct(f22['drift_weight'])}"
        f"{drift_range}. It ended the year at {pct(f22['end_weight'])}: its value rose only "
        f"{usd_bn(_pe_change(rv, 2022))} in a year it returned {pct(f22['pe_return'])}, so the funds paid out far more than they called, "
        f"and WSIB moved {usd_bn(f22['moved_out_of_public_equity'])} out of public equities. The next year ran the other way. Private "
        f"equity lost {pct(abs(f23['pe_return']))} while public equities gained {pct(f23['public_equity_return'])}, yet its share rose to "
        f"{pct(f23['end_weight'])}, as {usd_bn(f23['moved_into_alternatives'])} went into private markets. A cash flow model fitted to "
        f"WSIB's funds expects the funds in the {ya['as_of']:%B %Y} report to call {usd_bn(ya['calls'])} and pay out "
        f"{usd_bn(ya['distributions'])} in the year after"
        + (", an estimate that would shrink private equity's share" if ya["distributions"] > ya["calls"] else "")
        + f". Tested on the year to "
        f"{mc['end']:%B %Y}, it expected {usd_bn(mc['expected_calls'])} of calls against {usd_bn(mc['actual_calls'])} and "
        f"{usd_bn(mc['expected_distributions'])} of distributions against {usd_bn(mc['actual_distributions'])}."
    )
    out.append(("Is private equity on track for its target, and what did the 2022 fall do to it?", q5))
    return out


def target_pct(x) -> str:
    """Policy targets have up to one decimal: 0.27 is '27%', 0.245 is '24.5%'."""
    return f"{round(x * 100, 1):g}%"


def _policy_path(rv: Review) -> str:
    """The current policy's private equity targets, year by year, against
    where the policy before it was heading."""
    t = rv.targets[rv.targets["asset_class"] == "Private Equity"].sort_values("effective")
    if "adopted" not in t:
        return ""
    current, earlier = t[t["adopted"].notna()], t[t["adopted"].isna()]
    if len(current) < 2:
        return ""
    adopted = pd.Timestamp(current["adopted"].iloc[0])
    first, last = current["target"].iloc[0], current["target"].iloc[-1]
    first_year, last_year = current["effective"].iloc[1].year - 1, current["effective"].iloc[-1].year
    if last < first:
        move = f"steps it down to {target_pct(last)} by {last_year}"
    elif last > first:
        move = f"raises it to {target_pct(last)} by {last_year}"
    else:
        move = f"keeps it there through {last_year}"
    text = f" The board's {adopted:%B %Y} policy sets {target_pct(first)} for {first_year} and {move}"
    if len(earlier):
        text += f"; the policy before it was heading for {target_pct(earlier['target'].iloc[-1])} by {earlier['effective'].iloc[-1].year}"
    return text + "."


def _pe_change(rv: Review, year: int) -> float:
    """The change in private equity's value over a fiscal year, from the annual reports."""
    june = rv.june["private_equity"]
    return float(june.loc[pd.Timestamp(year=year, month=6, day=30)] - june.loc[pd.Timestamp(year=year - 1, month=6, day=30)])


# ---------------------------------------------------------------------------
# Tables

def _trailing_table(rv: Review) -> str:
    tr = rv.ctf.trailing
    rows, names, notes = [], [], set()
    for role in ("fund", "passive", "iva", "tucs_public", "tucs_all"):
        if ("Total Fund", role) in tr.index:
            rows.append(tr.loc[("Total Fund", role)])
            names.append(LINES[role])
            if role != "fund":
                notes.add(LINES[role])
    for cls in ASSET_CLASSES:
        if (cls, "fund") not in tr.index:
            continue
        rows.append(tr.loc[(cls, "fund")])
        names.append(cls)
        if (cls, "benchmark") in tr.index:
            rows.append(tr.loc[(cls, "benchmark")])
            names.append(f"Benchmark: {CLASS_BENCHMARKS[cls]}")
            notes.add(names[-1])
    frame = pd.DataFrame(rows, index=names)
    blank = lambda f: (lambda v: "" if pd.isna(v) else f(v))  # noqa: E731
    formats = {"Value": blank(usd_bn), "Weight": blank(lambda v: pct(v, 1)), quarter_label(rv.as_of): blank(lambda v: pct(v, 2)),
               "1 year": blank(lambda v: pct(v, 2)), "3 years a year": blank(lambda v: pct(v, 2)), "5 years a year": blank(lambda v: pct(v, 2)),
               "10 years a year": blank(lambda v: pct(v, 2)), "20 years a year": blank(lambda v: pct(v, 2))}
    frame = frame.rename(columns={"market_value": "Value", "weight": "Weight", "qtr": quarter_label(rv.as_of), "1y": "1 year",
                                  "3y": "3 years a year", "5y": "5 years a year", "10y": "10 years a year", "20y": "20 years a year"})
    return table_html(frame[list(formats)], formats, "WSIB's figures", note_rows=notes)


def _quarters_table(rv: Review) -> str:
    t = rv.ctf.total.copy()
    t.index = [short_quarter(q) for q in t.index]
    frame = pd.DataFrame({"Fund": t["fund"], "Passive": t["passive"], "IVA": t["iva"], "TUCS median": t["tucs_public"],
                          "Fund less passive": t["fund"] - t["passive"], "Fund less TUCS median": t["fund"] - t["tucs_public"]})
    formats = {c: (lambda v: pct(v, 2)) for c in ("Fund", "Passive", "IVA", "TUCS median")}
    formats.update({c: (lambda v: pts(v, 2)) for c in ("Fund less passive", "Fund less TUCS median")})
    return table_html(frame, formats, "Quarter")


def _effects_table(rv: Review) -> str:
    cols = {}
    names = {"quarter": quarter_label(rv.as_of), "year": "Last four quarters", "all": f"{count(len(rv.windows['all']['quarters']), start=True)} quarters"}
    for key, w in rv.windows.items():
        tot = w["total"]
        cols[names[key]] = {"Passive benchmark": tot["passive"], **{EFFECT_NAMES[k]: tot[k] for k in EFFECT_NAMES}, "Total fund": tot["fund"]}
    frame = pd.DataFrame(cols)
    formats = {c: (lambda v: pts(v, 2)) for c in frame.columns}
    html_table = table_html(frame, formats, "Points of return", note_rows={"Passive benchmark", "Total fund"})
    return html_table


def _class_effects_table(rv: Review) -> str:
    w = rv.windows["all"]["classes"].copy()
    w["Total"] = w.sum(axis=1)
    w.loc["All classes"] = w.sum()
    frame = w.rename(columns={"allocation": "Weight away from target", "selection": "Return against its benchmark"})
    return table_html(frame, {c: (lambda v: pts(v, 2)) for c in frame.columns}, "Asset class", note_rows={"All classes"})


def _effects_by_quarter(rv: Review) -> str:
    e = rv.effects.copy()
    e.index = [short_quarter(q) for q in e.index]
    frame = e[["fund", "passive", "policy", "allocation", "selection", "overlay", "other"]].rename(
        columns={"fund": "Fund", "passive": "Passive", **{k: EFFECT_NAMES[k].split(" (")[0] for k in EFFECT_NAMES}})
    formats = {"Fund": lambda v: pct(v, 2), "Passive": lambda v: pct(v, 2)}
    formats.update({c: (lambda v: pts(v, 2)) for c in frame.columns if c not in formats})
    return table_html(frame, formats, "Quarter")


def _manager_latest(rv: Review) -> str:
    lt = rv.managers.latest.copy()
    lt.index = [manager_name(r) for _, r in lt.iterrows()]
    blank = lambda f: (lambda v: "" if pd.isna(v) else f(v))  # noqa: E731
    frame = pd.DataFrame({
        "Benchmark": lt["group"].map(GROUP_BENCHMARKS), "Value": lt["market_value"], "Share": lt["share"],
        quarter_label(rv.as_of): lt["excess_qtr"], "1 year": lt["excess_1y"], "3 years a year": lt["excess_3y"],
        "5 years a year": lt["excess_5y"], "10 years a year": lt["excess_10y"]})
    formats = {"Benchmark": str, "Value": blank(usd_bn), "Share": blank(lambda v: pct(v, 1)),
               **{c: blank(lambda v: pts(v, 2)) for c in (quarter_label(rv.as_of), "1 year", "3 years a year", "5 years a year", "10 years a year")}}
    return table_html(frame, formats, "Manager")


def _manager_history(rv: Review) -> str:
    h = rv.managers.history.copy()
    h.index = [manager_name(r) for _, r in h.iterrows()]
    blank = lambda f: (lambda v: "" if pd.isna(v) else f(v))  # noqa: E731
    frame = pd.DataFrame({
        "Quarters": h["quarters"], "Return a year": h["return_a_year"], "Benchmark a year": h["benchmark_a_year"],
        "Excess a year": h["excess_a_year"], "Quarters ahead": h["hit_rate"], "Tracking error": h["tracking_error"],
        "Information ratio": h["information_ratio"]})
    formats = {"Quarters": lambda v: f"{int(v)}", "Return a year": lambda v: pct(v, 1), "Benchmark a year": lambda v: pct(v, 1),
               "Excess a year": lambda v: pts(v, 1), "Quarters ahead": lambda v: pct(v, 0),
               "Tracking error": blank(lambda v: pct(v, 1)), "Information ratio": blank(lambda v: num(v, 2))}
    return table_html(frame.sort_values("Excess a year", ascending=False), formats, "Manager")


def _composites(rv: Review) -> str:
    c = rv.managers.composites.set_index("composite")
    c.index = [GROUP_NAMES.get(i, i) for i in c.index]
    frame = pd.DataFrame({"Benchmark": [GROUP_BENCHMARKS.get(g, "") for g in rv.managers.composites["composite"]],
                          "Return a year": c["return_a_year"].to_numpy(), "Benchmark a year": c["benchmark_a_year"].to_numpy(),
                          "Excess a year": c["excess_a_year"].to_numpy(), "Quarters ahead": c["hit_rate"].to_numpy()}, index=c.index)
    return table_html(frame, {"Benchmark": str, "Return a year": lambda v: pct(v, 1), "Benchmark a year": lambda v: pct(v, 1),
                              "Excess a year": lambda v: pts(v, 2), "Quarters ahead": lambda v: pct(v, 0)}, "Market")


def _estimate_table(rv: Review) -> str:
    e = rv.estimate
    bc = e.by_class.copy()
    bc.loc["Total fund"] = [bc["exposure"].sum(), "", e.change, bc["value"].sum()]
    proxy_names = {"ACWI": "iShares MSCI ACWI ETF", "IUSB": "iShares Core Total USD Bond Market ETF", "BIL": "SPDR Bloomberg 1-3 Month T-Bill ETF"}
    frame = pd.DataFrame({f"{day(e.base)}": bc["exposure"], "Moves with": [proxy_names.get(p, p) for p in bc["proxy"]],
                          "Change": bc["change"], f"Estimate, {day(e.as_of)}": bc["value"]})
    return table_html(frame, {f"{day(e.base)}": usd_bn, "Moves with": str, "Change": lambda v: pct(v, 2, sign=True),
                              f"Estimate, {day(e.as_of)}": usd_bn}, "Asset class", note_rows={"Total fund"})


def _backtest_table(rv: Review) -> str:
    b = rv.backtest.copy()
    b.index = [short_quarter(q) for q in b.index]
    frame = pd.DataFrame({"Reported": b["reported"], "Estimate": b["estimate"], "Estimate less reported": b["error"],
                          "Public part, reported": b["public_reported"], "Public part, index funds": b["public_estimate"],
                          "Private markets' part": b["private_left_out"]})
    formats = {c: (lambda v: pct(v, 2)) for c in frame.columns}
    formats["Estimate less reported"] = lambda v: pts(v, 2)
    return table_html(frame, formats, "Quarter")


def _proxy_table(rv: Review) -> str:
    p = rv.proxies
    names = {"Public Equity": "MSCI ACWI IMI", "Fixed Income": "Bloomberg US Universal", "Cash": "90-day Treasury bills"}
    rows = {}
    for cls, part in p.groupby("asset_class", sort=False):
        rows[cls] = {"Index fund": part["proxy"].iloc[0], "WSIB's benchmark": names[cls], "Quarters": len(part),
                     "Average difference": part["difference"].mean(), "Standard deviation": part["difference"].std(ddof=1),
                     "Largest": part["difference"].loc[part["difference"].abs().idxmax()]}
    frame = pd.DataFrame(rows).T
    return table_html(frame, {"Index fund": str, "WSIB's benchmark": str, "Quarters": lambda v: f"{int(v)}",
                              "Average difference": lambda v: pts(v, 2), "Standard deviation": lambda v: pts(v, 2, sign=False),
                              "Largest": lambda v: pts(v, 2)}, "Quarterly return, points")


def _monthly_table(rv: Review) -> str:
    m = rv.monthly_check.copy()
    m.index = [f"{d:%b %Y}" for d in m.index]
    frame = pd.DataFrame({"From the report of": [short_quarter(q) for q in m["base"]], "WSIB's total": m["reported"],
                          "Estimate": m["estimate"], "Estimate less WSIB": m["difference"]}, index=m.index)
    return table_html(frame, {"From the report of": str, "WSIB's total": usd_bn, "Estimate": usd_bn,
                              "Estimate less WSIB": lambda v: pct(v, 2, sign=True)}, "Month end")


def _weights_table(rv: Review) -> str:
    fy = rv.fiscal_years
    rows = {}
    for year, r in fy.iterrows():
        rows[f"Year to June {year}"] = {
            "Private equity at the start": pct(r["start_weight"]), "Private equity return": pct(r["pe_return"]),
            "Public equity return": pct(r["public_equity_return"]), "Fixed income return": pct(r["fixed_income_return"]),
            "Whole fund return": pct(r["fund_return"]), "Private equity with no money moving": pct(r["drift_weight"]),
            "Private equity at the end": pct(r["end_weight"]),
            "Moved out of public equity": usd_bn(r["moved_out_of_public_equity"]),
            "Moved into fixed income": usd_bn(r["moved_into_fixed_income"]),
            "Moved into private markets": usd_bn(r["moved_into_alternatives"]),
        }
    frame = pd.DataFrame(rows)
    return table_html(frame, {c: str for c in frame.columns}, "WSIB annual reports")


def _unfunded_table(rv: Review) -> str:
    u = rv.ctf.unfunded.copy()
    u = u[[c for c in ("Private Equity", "Real Estate", "Tangible Assets", "Innovation") if c in u]]
    u.index = [short_quarter(q) for q in u.index]
    u["Total"] = u.sum(axis=1)
    values = rv.ctf.values.copy()
    values.index = u.index
    u["Share of the fund"] = u["Total"] / values
    formats = {c: usd_bn for c in u.columns if c != "Share of the fund"}
    formats["Share of the fund"] = lambda v: pct(v, 1)
    return table_html(u, formats, "Quarter")


def _model_table(rv: Review) -> str:
    mc, ya = rv.model_check, rv.year_ahead
    frame = pd.DataFrame({
        f"Year to {mc['end']:%B %Y}, expected": [mc["expected_calls"], mc["expected_distributions"]],
        f"Year to {mc['end']:%B %Y}, reported": [mc["actual_calls"], mc["actual_distributions"]],
        f"Year after {ya['as_of']:%B %Y}, expected": [ya["calls"], ya["distributions"]],
    }, index=["Capital calls", "Distributions"])
    return table_html(frame, {c: usd_bn for c in frame.columns}, "Funds in the report")


# ---------------------------------------------------------------------------
# The page

def _miss_words(errors: pd.Series) -> str:
    """How the estimate compared with the reported returns, in words."""
    if (errors < 0).all():
        return (f"came in below the return WSIB reported in every quarter, by {pts(abs(errors.mean()), 2, sign=False)} points on average "
                f"and by {pts(abs(errors.max()), 2, sign=False)} to {pts(abs(errors.min()), 2, sign=False)} points")
    return (f"missed the return WSIB reported by {pts(errors.mean(), 2)} points a quarter on average, from {pts(errors.min(), 2)} to "
            f"{pts(errors.max(), 2)}")


def _private_equity_section(rv: Review) -> str:
    pmk = rv.program
    t = pmk.totals
    pm_tiles = [("Funds", f"{t['funds']}"), ("Committed", usd_bn(t["committed"])), ("NAV", usd_bn(t["nav"])),
                ("Unfunded", usd_bn(t["unfunded"])), ("TVPI", times(t["tvpi"])), ("DPI", times(t["dpi"]))]
    reported_note = ""
    if pmk.reported is not None and pmk.reported["irr"].notna().any():
        irr_now = pmk.reported["irr"].dropna().iloc[-1]
        pm_tiles.append(("Since-inception IRR", pct(irr_now)))
        reported_note = (f" The since-inception IRR of {pct(irr_now)} is WSIB's own, worked out by Hamilton Lane from every cash flow "
                         f"since 1981; the multiples are the sums of the funds' figures.")
    if pmk.vintages["ranked"].any():
        as_of_peers = pmk.peers_as_of
        report_date = f" for {day(as_of_peers)}" if as_of_peers is not None else ""
        vintage_note = (f"Peer quartiles come from Oregon's private equity report{report_date}, by vintage year, leaving out the "
                        f"funds Oregon sold in the secondary market, whose figures stop at the sale. Vintages younger than three years "
                        f"are not ranked, because their IRRs still sit in the dip of the J-curve, and neither are vintages with fewer "
                        f"than five peers.")
    else:
        vintage_note = "No peer report was in the data, so the vintages are not ranked."
    realized = [strategy_name(n, start=False) for n in pmk.strategies.index[pmk.strategies["irr"].isna()]]
    strategy_note = f" The {joined(realized)} funds were paid out before the window, so they have no IRR over it." if realized else ""
    pm_tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in pm_tiles)
    hz = pmk.horizons.copy()
    hz["sp500_pme"] = pmk.horizons_sp500["ks_pme"].reindex(hz.index)
    hz.index = [f"{day(r['start'])} to {day(r['end'])}" for _, r in hz.iterrows()]
    hz = hz.rename(columns={"irr": "IRR", "long_nickels": "Same flows in the ACWI", "ks_pme": "Kaplan-Schoar PME",
                            "direct_alpha": "Direct alpha a year", "pme_plus": "PME+ IRR", "sp500_pme": "PME against the S&P 500"})
    horizon_table = table_html(hz, {"IRR": lambda v: pct(v), "Same flows in the ACWI": lambda v: pct(v), "PME+ IRR": lambda v: pct(v),
                                    "Kaplan-Schoar PME": lambda v: num(v), "Direct alpha a year": lambda v: pct(v, sign=True),
                                    "PME against the S&P 500": lambda v: num(v)}, "Window")
    st = pmk.strategies.rename(index=STRATEGY_NAMES, columns={"funds": "Funds", "nav": "NAV", "irr": "IRR", "ks_pme": "PME",
                                                               "direct_alpha": "Direct alpha", "tvpi": "TVPI", "dpi": "DPI"})
    strategy_table = table_html(st, {"Funds": lambda v: f"{int(v)}", "NAV": lambda v: usd_bn(v), "IRR": lambda v: pct(v),
                                     "PME": lambda v: num(v), "Direct alpha": lambda v: pct(v, sign=True), "TVPI": lambda v: times(v),
                                     "DPI": lambda v: times(v)}, "Strategy")
    vt = pmk.vintages.copy()
    blank = lambda f: (lambda v: "" if pd.isna(v) else f(v))  # noqa: E731
    vt = pd.DataFrame({
        "Funds": vt["funds"], "Paid in": vt["paid_in"], "NAV": vt["nav"], "TVPI": vt["tvpi"], "DPI": vt["dpi"],
        "Median IRR": vt["median_irr"], "Peer median IRR": vt.get("peer_median_irr", np.nan),
        "Top quartile": vt.get("q1", np.nan), "Second": vt.get("q2", np.nan), "Third": vt.get("q3", np.nan), "Bottom quartile": vt.get("q4", np.nan),
    })
    vintage_table = table_html(vt, {
        "Funds": lambda v: f"{int(v)}", "Paid in": lambda v: usd_bn(v), "NAV": lambda v: usd_bn(v), "TVPI": lambda v: times(v),
        "DPI": lambda v: times(v), "Median IRR": lambda v: pct(v), "Peer median IRR": blank(pct),
        "Top quartile": blank(lambda v: f"{int(v)}"), "Second": blank(lambda v: f"{int(v)}"), "Third": blank(lambda v: f"{int(v)}"),
        "Bottom quartile": blank(lambda v: f"{int(v)}"),
    }, "Vintage")
    jc = pmk.j_curve[pmk.j_curve["observations"] >= 20]
    j_chart = charts.line_chart({"Median": (jc["irr_median"], "--s1")}, "jcurve", lambda v: pct(v, 0),
                                x_label=lambda a: f"{a:g}" if float(a) == 1 or (float(a).is_integer() and a % 5 == 0) else None, baseline=0.0,
                                band=(jc["irr_q1"], jc["irr_q3"], "--band"), hover_label=lambda a: f"{a:g} years")
    latest_comp = pmk.composites[pmk.composites["quarter"] == pmk.as_of].set_index("strategy").rename(index=STRATEGY_NAMES)
    latest_comp = latest_comp.rename(columns={"funds": "Funds", "return": "Composite return", "dispersion": "Dispersion", "low": "Lowest", "high": "Highest"})
    comp_table = table_html(latest_comp, {"Funds": lambda v: f"{int(v)}", "Composite return": lambda v: pct(v, 2), "Dispersion": lambda v: pct(v, 2),
                                          "Lowest": lambda v: pct(v, 1), "Highest": lambda v: pct(v, 1)}, "Strategy")
    renamed = pmk.renamed
    renamed_note = ""
    if len(renamed):
        example = renamed.iloc[-1]
        renamed_note = (f" {count(len(renamed), start=True)} funds changed their names between reports, such as {example['old_name']} "
                        f"(now {example['new_name']}), and are matched on start date, strategy and commitment.")
    return f"""
<h2>Private equity against public markets</h2>
<p>WSIB's quarterly fund-by-fund private equity reports: {t['reports']} reports from {day(t['first'])} to {day(pmk.as_of)}. Cash flows
are the changes in paid-in capital and distributions between reports, in US dollars.{reported_note}{renamed_note}</p>
<div class="tiles">{pm_tile_html}</div>
<h3>Against public markets</h3>
<p>Each window starts from the program's NAV, counted as money paid in. The public index is the MSCI ACWI, through the iShares MSCI
ACWI ETF. A PME above 1 means private equity beat the index once the timing of every cash flow is taken into account.</p>
{horizon_table}
<h3>By strategy, from {day(t['first'])}</h3>
<p>IRR, PME and direct alpha over the window above; TVPI and DPI since each fund started.{strategy_note}</p>
{strategy_table}
<h3>By vintage, since inception</h3>
<p>{vintage_note}</p>
{vintage_table}
<h3>The J-curve</h3>
<p>Reported since-inception IRR by fund age, across every fund in every report. The line is the median, the band runs from the lower to
the upper quartile.</p>
{j_chart}
<h3>Strategy composites in {quarter_label(pmk.as_of)}</h3>
<p>Each strategy as a composite of its funds: the asset-weighted quarterly return and the asset-weighted dispersion of the funds around
it. A fund counts in a quarter when it has at least {usd_m(MIN_COMPOSITE_NAV)} invested. GIPS does not require dispersion for fewer
than six funds.</p>
{comp_table}
"""


def render(rv: Review) -> str:
    est, ctf = rv.estimate, rv.ctf
    t = lambda role, h: _trailing(rv, "Total Fund", role, h)  # noqa: E731
    tiles = [
        (f"Estimate, {day(est.as_of)}", f"{usd_bn(est.value)} ({pct(est.change, 1, sign=True)})"),
        (f"Reported, {day(rv.as_of)}", usd_bn(ctf.values.iloc[-1])),
        ("Last year: fund, passive, IVA", f"{pct(t('fund', '1y'))}, {pct(t('passive', '1y'))}, {pct(t('iva', '1y'))}"),
        ("Ten years a year: fund, passive", f"{pct(t('fund', '10y'))}, {pct(t('passive', '10y'))}"),
        ("Private equity share", f"{pct(rv.weights['weight'].iloc[-1])} (target {pct(rv.weights['target'].iloc[-1], 0)})"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in tiles)
    qa_html = "".join(f'<div class="qa"><div class="q">{i}. {esc(q)}</div><p class="a">{esc(a)}</p></div>' for i, (q, a) in enumerate(answers(rv), start=1))

    # The daily estimate
    path = pd.concat([pd.Series([est.base_value], index=[est.base]), est.path])
    totals = rv.monthly_check["reported"] if len(rv.monthly_check) else pd.Series(dtype=float)
    month_ends = pd.Series(np.nan, index=path.index)
    for m, v in totals.items():
        on_or_before = path.index[path.index <= m]
        if m > est.base and len(on_or_before) and (m - on_or_before[-1]).days < 5:
            month_ends[on_or_before[-1]] = v
    if est.base in ctf.values.index:
        month_ends[est.base] = ctf.values.loc[est.base]
    series = {"Estimate": (path, "--s1")}
    if month_ends.notna().sum() > 1:
        series["WSIB's month-end total"] = (month_ends, "--s2")
    path_chart = charts.line_chart(series, "estimate", usd_bn, x_label=lambda d: f"{d:%b %-d}" if d.day <= 7 and d.weekday() < 5 and
                                   (d - pd.offsets.BDay(1)).month != d.month else None, hover_label=lambda d: day(d),
                                   markers=("WSIB's month-end total",), end_labels=True)
    bt = rv.backtest
    s_pub, s_priv = error_summary(bt["public_error"]), error_summary(bt["private_left_out"])
    mc = rv.monthly_check
    s_month = error_summary(mc["difference"]) if len(mc) else None
    miss_chart = charts.column_chart(pd.DataFrame({"Estimate less reported": bt["error"].to_numpy(),
                                                   "Private markets' part": bt["private_left_out"].to_numpy()},
                                                  index=[short_quarter(q) for q in bt.index]),
                                     {"Estimate less reported": "--s2", "Private markets' part": "--s3"}, "misses", lambda v: pts(v, 1))
    miss_legend = ('<div class="legend-row"><span class="key"><b class="sq" style="background:var(--s2)"></b>Estimate less reported return</span>'
                   '<span class="key"><b class="sq" style="background:var(--s3)"></b>Private markets\' part of the reported return</span></div>')
    latest_note = ""
    if rv.latest_month is not None:
        month, reported, estimated = rv.latest_month
        gap = estimated / reported - 1
        latest_note = (f" WSIB's own latest figure is {usd_bn(reported)} for {day(month)}; the estimate for that day was "
                       f"{usd_bn(estimated)}, {pct(abs(gap), 2)} {'below' if gap < 0 else 'above'} it.")
    flagged = ""
    if len(rv.flagged_months):
        flagged = (f" {count(len(rv.flagged_months), start=True)} months are left out, because WSIB's own figures for them do not hold "
                   "together: " + "; ".join(r.reason for r in rv.flagged_months.itertuples()) + ".")

    # Where the excess return came from
    year = rv.windows["year"]["total"]
    steps = [("Passive benchmark", float(year["passive"]))] + [(EFFECT_NAMES[k].split(" (")[0], float(year[k])) for k in EFFECT_NAMES]
    waterfall = charts.waterfall(steps, "Total fund", "attribution", lambda v: pts(v, 2), neutral_first=True)

    # Private equity weight
    w = rv.weights
    weight_chart = charts.line_chart({"Private equity": (w["weight"], "--s1"), "Target": (w["target"], "--ink-3")}, "weights",
                                     lambda v: pct(v, 1), x_label=lambda d: f"{d:%Y}" if d.month == 6 else None,
                                     band=(w["low"], w["high"], "--band"), dashed=("Target",), by_date=True, markers=("Private equity",),
                                     hover_label=lambda d: f"{day(d)} ({w.loc[d, 'basis']})")
    p = rv.pacing_params
    fit = rv.pacing_fit.rename(columns={"observations": "Fund reports", "called": "Called, WSIB", "called_model": "Called, model", "dpi": "DPI, WSIB",
                                        "dpi_model": "DPI, model", "rvpi": "RVPI, WSIB", "rvpi_model": "RVPI, model"})
    fit_table = table_html(fit, {"Fund reports": lambda v: f"{int(v)}", "Called, WSIB": lambda v: pct(v, 0), "Called, model": lambda v: pct(v, 0),
                                 "DPI, WSIB": lambda v: times(v), "DPI, model": lambda v: times(v), "RVPI, WSIB": lambda v: times(v),
                                 "RVPI, model": lambda v: times(v)}, "Year of fund life")
    check = rv.one_year.abs().max().max()
    flagged_reasons = set(rv.flagged_months["reason"]) if len(rv.flagged_months) else set()
    notes = "".join(f"<li>{esc(n)}</li>" for n in rv.notes if n not in flagged_reasons)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Total portfolio performance and attribution</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>Total Portfolio Performance and Attribution</h1>
<p class="sub">The Washington State Investment Board's Commingled Trust Fund: how it performed across public and private markets,
what drove it, and where it stands today. Quarterly review to {day(rv.as_of)}, with a daily estimate to {day(est.as_of)}.</p>

<div class="tiles">{tile_html}</div>

<h2>Five questions</h2>
{qa_html}

<h2>Today: an estimate between reports</h2>
<p>WSIB reports the CTF once a quarter, about seven weeks after the quarter ends. Between reports this page estimates the fund's value
every weekday. It starts from the market value of each asset class on {day(est.base)}, moves public equity, fixed income and cash with
index funds, and holds private equity, real estate, tangible assets and innovation at their last reported values. That makes it an
estimate, not WSIB's figure.{latest_note}</p>
{_estimate_table(rv)}
{charts.legend([(k, c) for k, (_, c) in series.items()])}
{path_chart}
<h3>How good is the estimate?</h3>
<p>Made the same way from the report before each quarter, the estimate {_miss_words(bt['error'])}. Almost all of the gap is the
private markets, which the estimate leaves flat: their part of the reported return averaged {pct(s_priv['mean'], 2)} a quarter. The
index funds stood in for the public part to within {pts(s_pub['mean_abs'], 2, sign=False)} points a quarter on average.</p>
{miss_legend}
{miss_chart}
{_backtest_table(rv)}
<p>How closely each index fund followed the benchmark WSIB reports for the class it stands in for, quarter by quarter. The funds
close in New York, after most non-US markets, so a market move late in the day lands in different quarters for the two.</p>
{_proxy_table(rv)}
<p>Against WSIB's own month-end totals, which hold private markets at their latest valuation in the same way, the estimate was
{pct(abs(s_month['mean']), 2) if s_month else 'n/a'} {'below' if s_month and s_month['mean'] < 0 else 'above'} on average and never more
than {pct(abs(s_month['worst']), 2) if s_month else 'n/a'} away. The month-end totals also count the plans' benefit payments less
contributions, which the estimate leaves out.{flagged}</p>
{_monthly_table(rv)}

<h2>Performance</h2>
<p>WSIB's own figures from its report for {day(rv.as_of)}: time-weighted returns after fees. The passive benchmark is 69% MSCI ACWI IMI
and 31% Bloomberg US Universal, a portfolio the fund could hold at almost no cost. The implementation value added (IVA) benchmark weights
each asset class's own benchmark by its policy target. Private markets are valued at the latest valuation known plus cash flows, so their
returns run about a quarter behind public markets.</p>
{_trailing_table(rv)}
<h3>Quarter by quarter</h3>
<p>Linking the four quarterly returns before each report reproduces its one-year return to within {pts(check, 2, sign=False)} points,
which is the rounding of figures given to two decimals.</p>
{_quarters_table(rv)}

<h2>Where the excess return came from</h2>
<p>The fund's return against the passive benchmark, split each quarter into the policy mix (the IVA benchmark less the passive one),
weights away from the policy targets, returns within each asset class against its own benchmark, the cash overlay's gain or loss, and
what quarterly figures cannot explain. Weights come from the report at the start of each quarter and targets from the policy in force
then. Quarters are linked with Carino's method, so the effects add up over each window.</p>
<h3>The last four quarters</h3>
{waterfall}
{_effects_table(rv)}
<h3>By asset class, {count(len(rv.windows['all']['quarters']))} quarters</h3>
{_class_effects_table(rv)}
<h3>Each quarter</h3>
{_effects_by_quarter(rv)}

<h2>The public equity managers</h2>
<p>Every manager in WSIB's report for {day(rv.as_of)}: its return less the benchmark of its market, in points, after fees. A blank
means the manager has not run the money that long.</p>
{_manager_latest(rv)}
<h3>Each manager across the reports</h3>
<p>The quarterly returns of every report, linked, from {short_quarter(rv.ctf.quarters[0])} or the manager's first report to
{short_quarter(rv.as_of)} or its last. Managers that joined or left in between have fewer quarters. Tracking error and information ratio
need eight quarters or more.</p>
{_manager_history(rv)}
<h3>Each market</h3>
{_composites(rv)}

{_private_equity_section(rv)}

<h2>Private equity's share of the fund</h2>
<p>Private equity's weight in the CTF, with the policy target and the range of five points either side. The June figures for 2021 to
2023 come from the annual reports' audited statements, which value private markets at June 30; the quarterly figures come from the
quarterly reports. The policy in force before April 2022 is not in the reports, so June 2021 has no target.</p>
{charts.legend([("Private equity", "--s1"), ("Target", "--ink-3")], dashed=("Target",))}
{weight_chart}
<h3>The 2022 fall</h3>
<p>WSIB reports private markets for the year to March and public markets for the year to June. "With no money moving" is the weight's
arithmetic, w (1 + r<sub>PE</sub>) / (1 + r<sub>fund</sub>).</p>
{_weights_table(rv)}
<h3>Unfunded commitments</h3>
<p>Money WSIB has promised to private funds that they have not yet called, as the quarterly reports give it, a quarter behind.</p>
{_unfunded_table(rv)}
<h3>The year ahead</h3>
<p>A Takahashi-Alexander model of capital calls, distributions and NAV, fitted to WSIB's funds: {pct(p.contribution_rates[0], 0)} of the
commitment called in the first year and {pct(p.contribution_rates[1], 0)} of what is left in each year after, NAV growth of
{pct(p.growth)} a year, and distributions that build up with a bow of {num(p.bow, 1)} until the fund is wound up after {p.life:.0f} years.
Fitted only on the reports to {day(rv.model_check['cutoff'])}, it is tested on the year after. The last column is the model's estimate for
the funds in the latest report.</p>
{_model_table(rv)}
{fit_table}

<h2>Method and limits</h2>
<ul>
<li>Every return is WSIB's own, read from its quarterly reports. The parser checks each report as it reads it: the asset classes add up
to the total fund, the weights to 100%, and the managers to their markets.</li>
<li>Three of WSIB's 2025 reports carry fonts with an empty Unicode map, so their text comes out of the PDF as glyph numbers. The parser
turns the glyphs back into text with each font's own character map.</li>
<li>The attribution uses quarterly figures: weights from the report at the start of each quarter and returns over the quarter. Money
moving during the quarter, compounding, and WSIB's monthly calculation of the IVA benchmark leave a small remainder, shown as "Other".</li>
<li>Private credit has a target from 2026 but no money and no benchmark in the reports yet. The policy has fixed income make up the
difference, so its target is counted with fixed income's.</li>
<li>The estimate holds private markets flat until the next report, as the reports do between valuations. It leaves out benefit payments
and contributions. The index funds carry small fees and trade at the New York close, after most non-US markets close.</li>
<li>WSIB keeps about three years of reports online. Reports that drop off the website stay in data/sample, so the history does not
shrink.</li>
<li>The June 2021 private equity value is June 2022's less the change the FY2022 annual report states, which it rounds.</li>
<li>The cash flow model is deterministic, with one growth rate. Its year ahead is an estimate from WSIB's own funds, not a forecast of
markets.</li>
{_missing_months(rv)}{notes}
</ul>

<h2>Sources</h2>
<p>Each run downloads the latest of every source. The dates say how current each one was for this review.</p>
<ul>
{_sources(rv)}
</ul>
<p class="note">Generated by portfolio-performance. CSV files of every table sit next to this report.</p>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def and_list(items: list[str]) -> str:
    """['A', 'B', 'C'] is 'A, B and C'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _missing_months(rv: Review) -> str:
    """A line for the years whose monthly values could not be read, unless
    a note from the run already says so."""
    years = rv.sources["monthly"][1]
    missing = [y for y in range(years[0], years[-1]) if y not in years] if years else []
    missing = [y for y in missing if not any(str(y) in n for n in rv.notes)]
    if not missing:
        return ""
    which = and_list([str(y) for y in missing])
    files = "that year's file" if len(missing) == 1 else "those years' files"
    return (f"<li>The check against month-end totals has no months from {which}: WSIB posted {files} as a scanned image, "
            "which the parser does not read.</li>\n")


def _sources(rv: Review) -> str:
    src = rv.sources
    (q0, q1), (m1, years), (p0, p1) = src["quarterly"], src["monthly"], src["private_equity"]
    monthly = "Monthly Defined Benefit Plan Market Values"
    if m1 is not None:
        monthly += f" for {and_list([str(y) for y in years])}, the latest for {day(m1)}"
    policy = "Policy 2.10.050, Retirement CTF Asset Allocation"
    if src["policy"] is not None:
        policy += f", adopted {day(src['policy'])}"
    oregon = "Oregon State Treasury, OPERF Private Equity Portfolio"
    if src["oregon"] is not None:
        oregon += f", the report for {day(src['oregon'])}"
    items = [
        f"Washington State Investment Board, Quarterly Report, {day(q0)} to {day(q1)}: sib.wa.gov/reports.html.",
        f"Washington State Investment Board, {monthly}.",
        f"Washington State Investment Board, {policy}.",
        "Washington State Investment Board, Annual Reports for the fiscal years to June 30, 2022 and 2023.",
        f"Washington State Investment Board, Private Equity Portfolio Overview by Strategy, {day(p0)} to {day(p1)}.",
        f"{oregon}.",
        f"Yahoo Finance daily prices through yfinance, to {day(src['prices'])}: ACWI, IUSB, BIL and the S&P 500 total return index.",
        "CFA Institute, Global Investment Performance Standards (GIPS) for Firms, 2020.",
    ]
    return "\n".join(f"<li>{esc(item)}</li>" for item in items)


def summary(rv: Review) -> dict:
    """The headline numbers, for the command line and the website."""
    est, ctf = rv.estimate, rv.ctf
    t = lambda role, h: _trailing(rv, "Total Fund", role, h)  # noqa: E731
    bt = rv.backtest
    hz = rv.program.horizons.iloc[-1]
    month = None
    if rv.latest_month is not None:
        month = {"date": f"{rv.latest_month[0]:%Y-%m-%d}", "reported": rv.latest_month[1], "estimate": rv.latest_month[2]}
    hist = rv.managers.history
    active = hist[(hist["quarters"] == hist["quarters"].max()) & ~index_like(hist)]
    rnd = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 6)  # noqa: E731
    managers = {"active": int(len(active)), "ahead": int((active["excess_a_year"] > 0).sum())}
    if len(active):
        ranked = active.sort_values("excess_a_year")
        managers["best"] = [manager_name(ranked.iloc[-1]), rnd(ranked["excess_a_year"].iloc[-1])]
        managers["worst"] = [manager_name(ranked.iloc[0]), rnd(ranked["excess_a_year"].iloc[0])]
    return {
        "as_of": f"{rv.as_of:%Y-%m-%d}",
        "estimate": {"date": f"{est.as_of:%Y-%m-%d}", "base": f"{est.base:%Y-%m-%d}", "value": rnd(est.value),
                     "base_value": rnd(est.base_value), "change": rnd(est.change),
                     "by_class": {c: rnd(v) for c, v in est.by_class["change"].items()}},
        "latest_month": month,
        "returns": {role: {h: rnd(t(role, h)) for h in ("qtr", "1y", "3y", "5y", "10y", "20y")}
                    for role in ("fund", "passive", "iva", "tucs_public")},
        "attribution": {k: {e: rnd(v) for e, v in w["total"].items()} | {"quarters": len(w["quarters"]),
                        "start": f"{w['quarters'][0] - pd.offsets.QuarterEnd(1):%Y-%m-%d}"} for k, w in rv.windows.items()},
        "private_equity_selection": rnd(rv.windows["all"]["classes"].loc["Private Equity", "selection"]),
        "backtest": {"quarters": int(len(bt)), "mean_error": rnd(bt["error"].mean()), "min_error": rnd(bt["error"].min()),
                     "max_error": rnd(bt["error"].max()), "mean_private": rnd(bt["private_left_out"].mean()),
                     "mean_abs_public_error": rnd(bt["public_error"].abs().mean())},
        "proxies": {cls: {"mean": rnd(part["difference"].mean()), "std": rnd(part["difference"].std(ddof=1))}
                    for cls, part in rv.proxies.groupby("asset_class")},
        "monthly_check": {"months": int(len(rv.monthly_check)), "mean": rnd(rv.monthly_check["difference"].mean()),
                          "worst": rnd(rv.monthly_check["difference"].abs().max())} if len(rv.monthly_check) else None,
        "flagged_months": [{"month": f"{pd.Timestamp(r.month):%Y-%m-%d}", "reason": r.reason} for r in rv.flagged_months.itertuples()],
        "private_equity": {"weight": rnd(rv.weights["weight"].iloc[-1]), "target": rnd(rv.weights["target"].iloc[-1]),
                           "low": rnd(rv.weights["low"].iloc[-1]), "high": rnd(rv.weights["high"].iloc[-1]),
                           "pme": rnd(hz["ks_pme"]), "irr": rnd(hz["irr"]), "acwi_irr": rnd(hz["long_nickels"]),
                           "pme_start": f"{hz['start']:%Y-%m-%d}", "pme_end": f"{hz['end']:%Y-%m-%d}",
                           "year_ahead_calls": rnd(rv.year_ahead["calls"]), "year_ahead_distributions": rnd(rv.year_ahead["distributions"])},
        "fiscal_2022": {k: rnd(v) for k, v in rv.fiscal_years.loc[2022].items()},
        "managers": managers,
        "reports": {"quarterly": int(len(ctf.quarters)), "first": f"{ctf.quarters[0]:%Y-%m-%d}",
                    "private_equity": int(rv.program.totals["reports"])},
        "sources": _source_summary(rv.sources),
    }


def _source_summary(src: dict) -> dict:
    """How current each source is, as ISO dates."""
    iso = lambda d: None if d is None or pd.isna(d) else f"{pd.Timestamp(d):%Y-%m-%d}"  # noqa: E731
    return {
        "quarterly": {"first": iso(src["quarterly"][0]), "latest": iso(src["quarterly"][1])},
        "monthly": {"latest": iso(src["monthly"][0]), "years": [int(y) for y in src["monthly"][1]]},
        "policy_adopted": iso(src["policy"]),
        "private_equity": {"first": iso(src["private_equity"][0]), "latest": iso(src["private_equity"][1])},
        "oregon": iso(src["oregon"]),
        "prices": iso(src["prices"]),
    }


def write_outputs(rv: Review, out: pathlib.Path) -> pathlib.Path:
    """Writes report.html and the CSV files to out, and returns the report's path."""
    out.mkdir(parents=True, exist_ok=True)
    ctf, pmk = rv.ctf, rv.program
    kw = {"date_format": "%Y-%m-%d"}
    ctf.total.to_csv(out / "ctf_quarters.csv", float_format="%.6f", **kw)
    ctf.trailing.to_csv(out / "ctf_trailing.csv", float_format="%.6f", **kw)
    ctf.weights.to_csv(out / "ctf_weights.csv", float_format="%.6f", **kw)
    rv.effects.to_csv(out / "attribution_quarters.csv", float_format="%.8f", **kw)
    rv.by_class.to_csv(out / "attribution_classes.csv", index=False, float_format="%.8f", **kw)
    pd.DataFrame({k: w["total"] for k, w in rv.windows.items()}).to_csv(out / "attribution_windows.csv", float_format="%.8f")
    rv.one_year.to_csv(out / "one_year_check.csv", float_format="%.8f", **kw)
    rv.managers.latest.to_csv(out / "managers_latest.csv", index=False, float_format="%.6f")
    rv.managers.history.to_csv(out / "managers_history.csv", index=False, float_format="%.6f", **kw)
    rv.managers.composites.to_csv(out / "managers_markets.csv", index=False, float_format="%.6f")
    rv.estimate.by_class.round({"exposure": 2, "change": 8, "value": 2}).to_csv(out / "estimate.csv")
    rv.estimate.path.rename("estimate").to_csv(out / "estimate_daily.csv", float_format="%.0f", index_label="date", **kw)
    rv.backtest.to_csv(out / "estimate_quarters.csv", float_format="%.6f", **kw)
    rv.proxies.to_csv(out / "index_funds_against_benchmarks.csv", index=False, float_format="%.6f", **kw)
    rv.monthly_check.to_csv(out / "estimate_months.csv", float_format="%.6f", **kw)
    rv.weights.to_csv(out / "private_equity_weight.csv", float_format="%.6f", **kw)
    rv.targets.to_csv(out / "policy_targets.csv", index=False, float_format="%.6f", **kw)
    rv.fiscal_years.to_csv(out / "fiscal_years_2022_2023.csv", float_format="%.6f")
    ctf.unfunded.to_csv(out / "unfunded_commitments.csv", float_format="%.0f", **kw)
    pmk.horizons.to_csv(out / "private_equity_horizons.csv", float_format="%.6f", **kw)
    pmk.strategies.to_csv(out / "private_equity_strategies.csv", float_format="%.6f")
    pmk.vintages.to_csv(out / "private_equity_vintages.csv", float_format="%.6f")
    pmk.j_curve.to_csv(out / "j_curve.csv", float_format="%.6f")
    pmk.composites.to_csv(out / "strategy_composites.csv", index=False, float_format="%.6f", **kw)
    pmk.flows.to_csv(out / "private_equity_cash_flows.csv", index=False, float_format="%.2f", **kw)
    pmk.renamed.to_csv(out / "renamed_funds.csv", index=False, **kw)
    if pmk.reported is not None:
        pmk.reported.to_csv(out / "wsib_report_totals.csv", float_format="%.4f", **kw)
    import json

    (out / "summary.json").write_text(json.dumps(summary(rv), indent=1), encoding="utf-8")
    path = out / "report.html"
    path.write_text(render(rv), encoding="utf-8")
    return path

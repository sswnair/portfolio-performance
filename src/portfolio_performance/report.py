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
from .managers import STYLES
from .pipeline import PE_TARGET, SHOCK, Review
from .privatemarkets import MIN_COMPOSITE_NAV
from .totalfund import SLEEVES

INDEX_NAMES = {"US equity": "S&P 500", "International equity": "MSCI ACWI ex USA (ACWX)", "US bonds": "US aggregate bonds (AGG)"}
FUND_NAMES = {"AGTHX": "Growth Fund of America", "AEPGX": "EUPAC Fund", "PTTRX": "PIMCO Total Return"}
EFFECT_NAMES = {"allocation": "Asset allocation", "selection": "Manager selection", "interaction": "Interaction",
                "currency": "Currency", "cross": "Cross terms"}
SLEEVE_COLORS = {"US equity": "--s1", "International equity": "--s2", "US bonds": "--s3"}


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


def eur(x, digits: int = 0) -> str:
    """Millions of euros."""
    return f"€{x:,.{digits}f}m"


def usd_bn(x) -> str:
    return f"${x / 1e9:,.1f}bn"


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


def style_name(ticker: str) -> str:
    """A style index's name for the middle of a sentence."""
    name = STYLES[ticker]
    return name if name.split()[0].isupper() else name[0].lower() + name[1:]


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


# ---------------------------------------------------------------------------
# The five answers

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


def ahead(x: float) -> str:
    return "ahead" if x > 0 else "behind"


def _effects_text(col: pd.Series, per_year: bool = False) -> str:
    unit, digits = (" a year", 2) if per_year else ("", 1)
    selection = col["selection"] + col["interaction"]
    return (f"manager selection gave {pts(selection, digits)} points{unit} (interaction included), asset allocation "
            f"{pts(col['allocation'], digits)}, currency {pts(col['currency'], digits)} and cross terms {pts(col['cross'], digits)}")


def answers(rv: Review) -> list[tuple[str, str]]:
    tf, perf, att = rv.fund, rv.performance, rv.attribution
    first = tf.quarters[0] - pd.offsets.QuarterEnd(1)
    out = []

    ex_year, ex_all = perf.loc["Excess", "1y"], perf.loc["Excess", "inception"]
    lead = {
        (True, True): "Yes, over the last year and since inception.",
        (False, True): "Not over the last year, but since inception it has.",
        (True, False): "Over the last year, yes. Since inception, no.",
        (False, False): "No, neither over the last year nor since inception.",
    }[(ex_year > 0, ex_all > 0)]
    q1 = (
        f"{lead} In the four quarters to {day(rv.as_of)}, the fund returned {pct(perf.loc['Total fund', '1y'])} in euros against "
        f"{pct(perf.loc['Policy benchmark', '1y'])} for its policy benchmark, {pts(abs(ex_year), sign=False)} points {ahead(ex_year)}: "
        f"{_effects_text(att['1y'])}. Since {day(first)}, it returned {pct(perf.loc['Total fund', 'inception'])} a year against "
        f"{pct(perf.loc['Policy benchmark', 'inception'])}, {pts(abs(ex_all), sign=False)} points a year {ahead(ex_all)}: "
        f"{_effects_text(att['inception'], per_year=True)}. Over three years the gap is {pts(perf.loc['Excess', '3y'])} points a year "
        f"and over five years {pts(perf.loc['Excess', '5y'])}. Allocation stays small because the fund goes back to policy "
        f"whenever a sleeve drifts five points away, which it did {count(len(tf.rebalanced))} times."
    )
    out.append(("Did the total fund beat its policy benchmark, and how much came from asset allocation versus manager selection?", q1))

    winners, parts = [], []
    for m in rv.managers:
        st = m.stats
        parts.append(f"{FUND_NAMES.get(m.fund, m.fund)} {pts(st['active'])} points a year against its index since "
                     f"{m.first_month:%B %Y} (information ratio {num(st['information_ratio'])}, alpha t-statistic {num(m.alpha_t)})")
        if st["active"] > 0:
            winners.append(m)
    significant = [m for m in rv.managers if m.alpha_t >= 2]
    lead = {0: "No.", len(rv.managers): "Yes, all of them."}.get(len(winners), f"{count(len(winners), start=True)} of {count(len(rv.managers))} did.")
    q2 = (
        f"{lead} In dollars and after their fees: {'; '.join(parts)}. "
        + ("None of the alphas is large enough to rule out luck at the usual 5% level. " if not significant else
           f"Only {joined([FUND_NAMES.get(m.fund, m.fund) for m in significant])} has an alpha that luck would rarely produce. ")
        + "The style analysis shows what each fund behaved like: "
        + "; ".join(f"{FUND_NAMES.get(m.fund, m.fund)} mostly {style_name(m.style.idxmax())} ({pct(m.style.max(), 0)}, R squared {num(m.style_r2)})" for m in rv.managers)
        + "."
    )
    out.append(("Did the active managers add value after fees?", q2))

    c, c_year = rv.currency["inception"], rv.currency["1y"]
    usd_ann = float(np.prod(1 + tf.fund_local)) ** (4 / len(tf.fund_local)) - 1
    dollar_total = float(np.prod(1 + tf.dollar) - 1)
    worst = tf.local["^SP500TR"].nsmallest(6).index
    rose = int((tf.dollar.loc[worst] > 0).sum())
    rose_text = "in each of the six worst quarters for US stocks" if rose == 6 else f"in {count(rose)} of the six worst quarters for US stocks"
    q3 = (
        f"{'It added' if c['total'] > 0 else 'It cost'} {pts(abs(c['total']), 2, sign=False)} points a year since {day(first)}: the fund "
        f"earned {pct(perf.loc['Total fund', 'inception'], 2)} a year in euros against {pct(usd_ann, 2)} for the same holdings in dollars. "
        f"The dollar ended the period {pct(abs(dollar_total))} {'stronger' if dollar_total > 0 else 'weaker'} against the euro and rose "
        f"{rose_text}; on the unhedged equity sleeves its moves gave {pts(c['unhedged'], 2)} points a year. Hedging the bond sleeve gave "
        f"{pts(c['hedged'], 2)} a year, which is mostly the gap between dollar and euro interest rates. Over the last year currency gave "
        f"{pts(c_year['total'])} points. Against the benchmark, which hedges the same way, currency made "
        f"{pts(att.loc['currency', 'inception'], 2)} points a year of difference."
    )
    out.append(("How much did currency add or cost a euro investor?", q3))

    pmk = rv.program
    hz = pmk.horizons
    longest, span = hz.iloc[-1], hz.index[-1]
    sp = pmk.horizons_sp500.loc[span]
    beat_pe = longest["ks_pme"] > 1
    strategies = pmk.strategies.dropna(subset=["ks_pme"]).sort_values("ks_pme", ascending=False)
    best, worst_s = strategies.index[0], strategies.index[-1]
    one_year = hz.loc["1 year"] if "1 year" in hz.index and span != "1 year" else None
    n_years = int(round((longest["end"] - longest["start"]).days / 365.25))
    q4 = (
        f"{'Yes' if beat_pe else 'No'}. From {day(longest['start'])} to {day(longest['end'])}, the {count(n_years)} years the reports "
        f"cover, the program earned an IRR of {pct(longest['irr'])}. The same cash flows in the MSCI ACWI would have earned "
        f"{pct(longest['long_nickels'])}. The Kaplan-Schoar PME is {num(longest['ks_pme'])}, so each dollar in private equity ended "
        f"worth {num(longest['ks_pme'])} of what it would have been worth in the index, and direct alpha is "
        f"{pct(longest['direct_alpha'], sign=True)} a year. Against the S&P 500 the PME is {num(sp['ks_pme'])}."
        + (f" Over the last year it was {num(one_year['ks_pme'])}." if one_year is not None else "")
        + f" By strategy, {strategy_name(best, start=False)} came closest (PME {num(strategies.loc[best, 'ks_pme'])}) and "
        f"{strategy_name(worst_s, start=False)} did worst ({num(strategies.loc[worst_s, 'ks_pme'])})."
    )
    if pmk.reported is not None and len(pmk.reported):
        rep = pmk.reported["irr"].dropna()
        q4 += (f" WSIB's own since-inception IRR, which runs back to 1981, is {pct(rep.iloc[-1])}, down from {pct(rep.iloc[0])} in "
               f"{rep.index[0]:%B %Y} as the recent years earned less than the long-run average.")
    ranked = pmk.vintages[pmk.vintages["ranked"]]
    if len(ranked):
        quartiles = ranked[["q1", "q2", "q3", "q4"]]
        funds = int(quartiles.to_numpy().sum())
        top_half = float((ranked["q1"] + ranked["q2"]).sum() / max(funds, 1))
        decades = []
        for decade, part in ranked.groupby([int(v) // 10 * 10 for v in ranked.index]):
            n = int(part[["q1", "q2", "q3", "q4"]].to_numpy().sum())
            decades.append(f"{pct(float((part['q1'] + part['q2']).sum()) / n, 0)} of its {n} funds from the {decade}s")
        best_v = ranked["median_irr"].idxmax()
        worst_v = ranked["median_irr"].idxmin()
        q4 += (f" Against Oregon's funds of the same vintage, {pct(top_half, 0)} of WSIB's {funds} ranked funds sit in the top half by "
               f"IRR: {joined(decades)}. The {best_v} vintage has the best median IRR, {pct(ranked.loc[best_v, 'median_irr'])}, and "
               f"{worst_v} the worst, {pct(ranked.loc[worst_v, 'median_irr'])}.")
    out.append(("Did the private equity program beat public markets once the timing of cash flows is taken into account, and which strategies and vintages drove it?", q4))

    pc = rv.pacing
    reached, shocked = pc["reached"], pc["shocked"]
    jump = shocked.loc[reached, "pe_share"]
    back, back_pause = pc["back_keep"], pc["back_pause"]
    q5 = (
        f"For a program starting from nothing, committing {pct(pc['share'])} of the fund each year takes private equity to its "
        f"{pct(PE_TARGET, 0)} target in about {count(reached)} years, using a cash flow model fitted to WSIB's funds. A {pct(SHOCK, 0)} fall "
        f"in public markets that year would push private equity to {pct(jump)} of the fund at once. WSIB's private equity marks moved "
        f"{num(pmk.beta['summed'])} times as much as public equities over the {count(pmk.beta['quarters'])} quarters the reports cover, so it "
        f"is marked down only {pct(pc['pe_fall'], 0)}. {count(pmk.beta['quarters'], start=True)} quarters in which the ACWI never fell more "
        f"than {pct(abs(min(pmk.index_returns.min(), 0.0)))} are a thin base for that number: if private equity were marked down half as "
        f"far as public markets fell, its share would still jump to {pct(pc['half'].loc[reached, 'pe_share'])}. "
        + (f"Keeping the same pace of commitments, it comes back to target in year {back}" if back else
           f"Keeping the same pace of commitments, it is still above target in year {len(shocked)}")
        + (f"; pausing new commitments for two years brings it back by year {back_pause}, but it then keeps falling, to "
           f"{pct(pc['paused']['pe_share'].loc[back_pause:].min())} in year {int(pc['paused']['pe_share'].loc[back_pause:].idxmin())}, "
           f"because the two missing vintages leave a gap."
           if back_pause else ".")
    )
    out.append(("Is the private markets allocation on track for its target, and what would a 30% fall in public markets do to it?", q5))
    return out


# ---------------------------------------------------------------------------
# The page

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
      var i = Math.max(0, Math.min(n - 1, Math.round((p.x - d.x0) / d.w * (n - 1))));
      var cx = d.x0 + d.w * i / Math.max(n - 1, 1);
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


def _performance_table(rv: Review) -> str:
    perf = rv.performance.copy()
    names = {"Total fund": "Total fund", "Total fund before fees": "Total fund before the funds' fees", "Policy benchmark": "Policy benchmark",
             "Excess": "Excess return"}
    for sleeve in SLEEVES.index:
        hedged = " (hedged)" if SLEEVES.loc[sleeve, "hedge"] > 0 else ""
        names[sleeve] = f"{sleeve}{hedged}: {FUND_NAMES[SLEEVES.loc[sleeve, 'manager']]}"
        names[f"{sleeve} index"] = f"{INDEX_NAMES[sleeve]}{hedged}"
    perf.index = [names[i] for i in perf.index]
    cols = {"quarter": f"{quarter_label(rv.as_of)}", "ytd": "Year to date", "1y": "1 year", "3y": "3 years a year",
            "5y": "5 years a year", "inception": "Since inception a year"}
    perf = perf.rename(columns=cols)
    formats = {c: (lambda v: pct(v, 2)) for c in cols.values()}
    return table_html(perf, formats, "Euro returns", note_rows={names[f"{s} index"] for s in SLEEVES.index} | {names["Total fund before fees"]})


def _risk_table(rv: Review) -> str:
    r = rv.fund_risk
    rows = pd.DataFrame({
        "Total fund": [pct(r["return"]), pct(r["volatility"]), num(r["sharpe"]), num(r["sortino"]), pct(r["max_drawdown"]),
                       pct(r["tracking_error"]), num(r["information_ratio"]), num(r["beta"]), pct(r["up_capture"], 0), pct(r["down_capture"], 0)],
        "Policy benchmark": [pct(r["benchmark"]), "", num(r["benchmark_sharpe"]), "", pct(r["benchmark_max_drawdown"]), "", "", "", "", ""],
    }, index=["Return a year", "Volatility a year", "Sharpe ratio", "Sortino ratio", "Maximum drawdown", "Tracking error",
              "Information ratio", "Beta to policy", "Up capture", "Down capture"])
    return table_html(rows, {"Total fund": str, "Policy benchmark": str}, "Quarterly euro returns")


def _manager_table(rv: Review) -> str:
    cols = {}
    for m in rv.managers:
        s = m.stats
        cols[FUND_NAMES[m.fund]] = {
            "Index": INDEX_NAMES[m.sleeve].split(" (")[0], "Return a year": pct(s["return"]), "Index return a year": pct(s["benchmark"]),
            "Active return a year (points)": pts(s["active"]), "Tracking error": pct(s["tracking_error"]),
            "Information ratio": num(s["information_ratio"]), "Alpha a year": pct(m.alpha, sign=True), "Alpha t-statistic": num(m.alpha_t),
            "Sharpe ratio": num(s["sharpe"]), "Index Sharpe ratio": num(s["benchmark_sharpe"]), "Sortino ratio": num(s["sortino"]),
            "Maximum drawdown": pct(s["max_drawdown"]), "Index maximum drawdown": pct(s["benchmark_max_drawdown"]), "Beta": num(s["beta"]),
            "Up capture": pct(s["up_capture"], 0), "Down capture": pct(s["down_capture"], 0), "Months beating the index": pct(s["hit_rate"], 0),
        }
    frame = pd.DataFrame(cols)
    return table_html(frame, {c: str for c in frame.columns}, "Monthly dollar returns")


def _style_table(rv: Review) -> str:
    frame = pd.DataFrame({FUND_NAMES[m.fund]: m.style for m in rv.managers})
    frame = frame[(frame >= 0.005).any(axis=1)]
    frame.index = [STYLES[k] for k in frame.index]
    frame.loc["R squared"] = [m.style_r2 for m in rv.managers]
    formats = {c: (lambda v: "" if v < 0.005 else pct(v, 0)) for c in frame.columns}
    html_table = table_html(frame.iloc[:-1], formats, "Style index")
    r2 = "".join(f"<td>{num(m.style_r2)}</td>" for m in rv.managers)
    return html_table.replace("</tbody>", f'<tr class="sub"><th scope="row">R squared</th>{r2}</tr></tbody>')


def render(rv: Review) -> str:
    tf, perf, pmk, pc = rv.fund, rv.performance, rv.program, rv.pacing
    first = tf.quarters[0] - pd.offsets.QuarterEnd(1)
    longest = pmk.horizons.iloc[-1]
    tiles = [
        (f"Fund value, {rv.as_of:%b %Y}", eur(tf.values.iloc[-1])),
        ("Last year against policy", f"{pct(perf.loc['Total fund', '1y'])} / {pct(perf.loc['Policy benchmark', '1y'])}"),
        ("Since inception a year", f"{pct(perf.loc['Total fund', 'inception'])} / {pct(perf.loc['Policy benchmark', 'inception'])}"),
        (f"Private equity PME, {pmk.horizons.index[-1]}", num(longest["ks_pme"])),
    ]
    tile_html = "".join(f'<div class="tile"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in tiles)
    qa_html = "".join(f'<div class="qa"><div class="q">{i}. {esc(q)}</div><p class="a">{esc(a)}</p></div>' for i, (q, a) in enumerate(answers(rv), start=1))

    # Attribution
    window_names = {"quarter": quarter_label(rv.as_of), "ytd": "Year to date", "1y": "1 year", "3y": "3 years a year",
                    "5y": "5 years a year", "inception": "Since inception a year"}
    att = rv.attribution.rename(index={**EFFECT_NAMES, "total": "Excess return"}, columns=window_names)
    att_table = table_html(att, {c: (lambda v: pts(v, 2)) for c in att.columns}, "Points", note_rows={"Excess return"})
    effects = [(EFFECT_NAMES[k], float(rv.effects_year[k])) for k in EFFECT_NAMES]
    waterfall = charts.waterfall(effects, "Excess return", "attribution", lambda v: pts(v, 2))
    by_sleeve = rv.effects_by_sleeve.loc[list(SLEEVES.index)].rename(columns=EFFECT_NAMES)
    sleeve_table = table_html(by_sleeve, {c: (lambda v: pts(v, 2)) for c in by_sleeve.columns}, "Sleeve")
    years = rv.years.copy()
    years.index = [str(y) if q == 4 else f"{y} ({q} quarters)" for y, q in zip(years.index, years["quarters"])]
    year_view = years[["fund", "benchmark", "excess", *EFFECT_NAMES]].rename(columns={"fund": "Fund", "benchmark": "Policy", "excess": "Excess", **EFFECT_NAMES})
    year_table = table_html(year_view, {"Fund": lambda v: pct(v), "Policy": lambda v: pct(v), "Excess": lambda v: pts(v, 2),
                                        **{n: (lambda v: pts(v, 2)) for n in EFFECT_NAMES.values()}}, "Year")

    # Currency
    cur = rv.currency.rename(index={"unhedged": "Dollar moves on unhedged sleeves", "hedged": "Hedge on the bond sleeve",
                                    "total": "Euro return less dollar return"}, columns=window_names)
    cur_table = table_html(cur, {c: (lambda v: pts(v, 2)) for c in cur.columns}, "Points", note_rows={"Euro return less dollar return"})
    cur_years = rv.currency_by_year.rename(columns={"unhedged": "Dollar moves on unhedged sleeves", "hedged": "Hedge on the bond sleeve"})
    cur_years.index = cur_years.index.astype(str)
    cur_chart = charts.column_chart(cur_years, {"Dollar moves on unhedged sleeves": "--s1", "Hedge on the bond sleeve": "--s2"}, "currency", lambda v: pts(v, 1))
    cur_legend = ('<div class="legend-row"><span class="key"><b class="sq" style="background:var(--s1)"></b>Dollar moves on unhedged sleeves</span>'
                  '<span class="key"><b class="sq" style="background:var(--s2)"></b>Hedge on the bond sleeve</span></div>')

    # Managers
    rolling = {FUND_NAMES[m.fund]: (m.rolling, SLEEVE_COLORS[m.sleeve]) for m in rv.managers}
    common = None
    for s, _ in rolling.values():
        common = s.index if common is None else common.intersection(s.index)
    rolling = {k: (v.loc[common], c) for k, (v, c) in rolling.items()}
    rolling_chart = charts.line_chart(rolling, "rolling", lambda v: pts(v, 1), x_label=lambda d: str(d.year) if d.month == 12 and d.year % 2 == 0 else None,
                                      baseline=0.0, hover_label=lambda d: f"{d:%b %Y}")

    # Private markets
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
        as_of_peers = rv.program.peers_as_of
        report_date = f" for {day(as_of_peers)}" if as_of_peers is not None else ""
        vintage_note = (f"Peer quartiles come from Oregon's private equity report{report_date}, by vintage year, leaving out the "
                        f"funds Oregon sold in the secondary market, whose figures stop at the sale. Vintages younger than three years "
                        f"are not ranked, because their IRRs still sit in the dip of the J-curve, and neither are vintages with fewer "
                        f"than five peers.")
    else:
        vintage_note = "No peer report was in the data, so the vintages are not ranked."
    renamed = pmk.renamed
    renamed_note = ""
    if len(renamed):
        example = renamed.iloc[-1]
        renamed_note = (f"{count(len(renamed), start=True)} funds changed their names between reports, such as {example['old_name']} "
                        f"(now {example['new_name']}), and are matched on start date, strategy and commitment.")
    realized = [strategy_name(n, start=False) for n in pmk.strategies.index[pmk.strategies["irr"].isna()]]
    strategy_note = (f" The {joined(realized)} funds were paid out before the window, so they have no IRR over it."
                     if realized else "")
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
    j_chart = charts.line_chart({"Median": (jc["irr_median"], "--s1")}, "jcurve", lambda v: pct(v, 0), x_label=lambda a: f"{a:g}" if float(a).is_integer() else None,
                                baseline=0.0, band=(jc["irr_q1"], jc["irr_q3"], "--band"), hover_label=lambda a: f"{a:g} years")
    latest_comp = pmk.composites[pmk.composites["quarter"] == pmk.as_of].set_index("strategy").rename(index=STRATEGY_NAMES)
    latest_comp = latest_comp.rename(columns={"funds": "Funds", "return": "Composite return", "dispersion": "Dispersion", "low": "Lowest", "high": "Highest"})
    comp_table = table_html(latest_comp, {"Funds": lambda v: f"{int(v)}", "Composite return": lambda v: pct(v, 2), "Dispersion": lambda v: pct(v, 2),
                                          "Lowest": lambda v: pct(v, 1), "Highest": lambda v: pct(v, 1)}, "Strategy")

    # Pacing
    yrs = pc["base"].index
    pace_chart = charts.line_chart({
        "Plan": (pc["base"]["pe_share"], "--s1"),
        f"{pct(SHOCK, 0)} fall, same pace": (pc["shocked"]["pe_share"], "--s2"),
        f"{pct(SHOCK, 0)} fall, two-year pause": (pc["paused"]["pe_share"], "--s3"),
        "Target": (pd.Series(PE_TARGET, index=yrs), "--ink-3"),
    }, "pacing", lambda v: pct(v, 0), x_label=lambda y: f"{y}" if y % 5 == 0 or y == 1 else None, dashed=("Target",),
        hover_label=lambda y: f"Year {y}", end_labels=False)
    fit = pc["observed"].join(pc["model"].add_suffix("_model"))
    fit = fit.rename(columns={"observations": "Fund reports", "called": "Called, WSIB", "called_model": "Called, model", "dpi": "DPI, WSIB",
                              "dpi_model": "DPI, model", "rvpi": "RVPI, WSIB", "rvpi_model": "RVPI, model"})
    fit_table = table_html(fit, {"Fund reports": lambda v: f"{int(v)}", "Called, WSIB": lambda v: pct(v, 0), "Called, model": lambda v: pct(v, 0),
                                 "DPI, WSIB": lambda v: times(v), "DPI, model": lambda v: times(v), "RVPI, WSIB": lambda v: times(v),
                                 "RVPI, model": lambda v: times(v)}, "Year of fund life")
    p = pc["params"]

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
<p class="sub">How a pension portfolio performed across public and private markets, what drove it, and what to do next.
Quarterly review to {day(rv.as_of)}.</p>

<div class="tiles">{tile_html}</div>

<h2>Five questions</h2>
{qa_html}

<h2>Performance</h2>
<p>A euro pension fund with {pct(SLEEVES.loc['US equity', 'policy'], 0)} in US equities, {pct(SLEEVES.loc['International equity', 'policy'], 0)} in
international equities and {pct(SLEEVES.loc['US bonds', 'policy'], 0)} in US bonds hedged to euros, each run by a real mutual fund, since {day(first)}:
The Growth Fund of America, EUPAC Fund (called EuroPacific Growth Fund until June 2025) and PIMCO Total Return.
Returns are time-weighted and in euros, after the funds' own fees. Periods of a year or more are annualized; shorter ones are not,
as GIPS requires.</p>
{_performance_table(rv)}
<p class="note">The plan's money-weighted return over the same period, counting when contributions came in and benefits went out, is
{pct(rv.money_weighted)} a year, against a time-weighted {pct(rv.time_weighted)}. The time-weighted return measures the investments; the
money-weighted return is what the plan itself earned.</p>
{_risk_table(rv)}

<h2>What drove the excess return</h2>
<p>Brinson-Fachler attribution each quarter, with currency split out the Karnosky-Singer way. Within a year the quarterly effects are
linked with Carino's method, so they add up to the window's excess return. Over longer windows they are linked the same way and then
scaled in proportion, so they add up to the excess return a year in the table above.</p>
{att_table}
<h3>The last four quarters</h3>
{waterfall}
{sleeve_table}
<h3>Year by year</h3>
{year_table}

<h2>Currency</h2>
<p>For a euro investor, the dollar's moves come straight through on the unhedged equity sleeves. The bond sleeve is hedged with
three-month forwards, which swap the dollar's moves for the gap between euro and dollar interest rates. How much the fund's euro return
differed from the same holdings measured in dollars:</p>
{cur_table}
<p>Each calendar year, in points of the fund's return:</p>
{cur_legend}
{cur_chart}

<h2>The managers</h2>
<p>Monthly dollar returns, which are already net of each fund's expenses, against its index. Currency is left out because the managers
do not choose it. Alpha comes from regressing excess returns on the index's excess returns; a t-statistic below 2 cannot be told
apart from luck.</p>
{_manager_table(rv)}
<h3>Active return over rolling three-year windows, a year</h3>
{charts.legend([(FUND_NAMES[m.fund], SLEEVE_COLORS[m.sleeve]) for m in rv.managers])}
{rolling_chart}
<h3>What the funds behaved like</h3>
<p>Returns-based style analysis: the mix of {len(STYLES)} index funds, long only and adding up to 100%, that tracks each fund most closely.</p>
{_style_table(rv)}

<h2>Private equity</h2>
<p>The Washington State Investment Board's private equity program, from its quarterly fund-by-fund reports: {t['reports']} reports from
{day(t['first'])} to {day(pmk.as_of)}, the ones the WSIB still has online. Cash flows are the changes in paid-in capital and
distributions between reports, in US dollars.{reported_note}</p>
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

<h2>Pacing</h2>
<p>A Takahashi-Alexander model of capital calls, distributions and NAV, fitted to WSIB's funds: {pct(p.contribution_rates[0], 0)} of the
commitment called in the first year and {pct(p.contribution_rates[1], 0)} of what is left in each year after, NAV growth of
{pct(p.growth)} a year, and distributions that build up with a bow of {num(p.bow, 1)} until the fund is wound up after
{p.life:.0f} years.</p>
{fit_table}
<p>The pension builds a private equity program to {pct(PE_TARGET, 0)} of its assets, starting from {eur(pc['fund'].assets)}, with public assets
earning {pct(pc['fund'].public_return, 0)} a year. It commits {pct(pc['share'])} of its assets every year. In year {pc['reached']}, public markets fall
{pct(SHOCK, 0)} and private equity is marked down {pct(pc['pe_fall'], 0)}, its summed beta to public equities times the fall.</p>
{charts.legend([("Plan", "--s1"), (f"{pct(SHOCK, 0)} fall, same pace", "--s2"), (f"{pct(SHOCK, 0)} fall, two-year pause", "--s3"), ("Target", "--ink-3")], dashed=("Target",))}
{pace_chart}

<h2>Method and limits</h2>
<ul>
<li>Returns follow GIPS 2020: time-weighted, with every flow at a valuation date, linked geometrically and annualized only for periods
of a year or more. The engine's daily time-weighted return, Modified Dietz, IRR, fee and composite calculations are tested against
examples worked by hand.</li>
<li>The pension's size, flows, policy weights and rebalancing rule are made up. The returns, exchange rates and interest rates are real.</li>
<li>The three mutual funds were picked today, so they are survivors. A fund that closed in the period would never have been chosen.</li>
<li>Indices come from ETFs where no free index series exists (ACWX, AGG, ACWI), so they carry the ETF's small fee.</li>
<li>Hedges are three-month forwards at covered interest parity, with no cross-currency basis and no trading costs. The dollar rate is the
3-month Treasury bill rate and the euro rate the ECB deposit facility rate.</li>
<li>The WSIB keeps about three years of quarterly reports online, so the private equity windows stop at three years and the betas rest
on {count(pmk.beta['quarters'])} quarters. Since-inception figures come from the reports themselves.</li>
<li>Private equity cash flows come from changes between quarterly reports, so each is dated at a quarter end. A fund already in the
first report starts from its NAV that quarter, and a fund's vintage is the year of its first investment. {renamed_note}</li>
<li>WSIB says its reports run a quarter behind. The program's returns still moved with the same quarter's public markets (beta
{num(pmk.beta['beta_now'])} on the same quarter, {num(pmk.beta['beta_lagged'])} on the quarter before), so flows and NAVs are dated at
the report date.</li>
<li>CalPERS has taken its private equity fund list offline, so the peer quartiles come from Oregon's quarterly report instead.
Oregon and WSIB invest in many of the same funds, which pulls the comparison toward the middle, and a few peers a vintage make for
rough quartiles.</li>
<li>The pacing model is deterministic: one growth rate, one public return and one shock.</li>
</ul>

<h2>Sources</h2>
<ul>
<li>Washington State Investment Board, Private Equity Portfolio Overview by Strategy, quarterly.</li>
<li>Oregon State Treasury, OPERF Private Equity Portfolio, quarterly.</li>
<li>Yahoo Finance daily prices through yfinance: AGTHX, AEPGX, PTTRX, ^SP500TR, ACWX, AGG, ACWI and the style index funds.</li>
<li>European Central Bank: euro reference rate for the US dollar, and the deposit facility rate.</li>
<li>Board of Governors of the Federal Reserve System, 3-month Treasury bill secondary market rate (TB3MS), retrieved from FRED.</li>
<li>CFA Institute, Global Investment Performance Standards (GIPS) for Firms, 2020.</li>
</ul>
<p class="note">Generated by portfolio-performance. CSV files of every table sit next to this report.</p>
</main>
<div id="tip"></div>
<script>{SCRIPT}</script>
</body>
</html>
"""


def write_outputs(rv: Review, out: pathlib.Path) -> pathlib.Path:
    """Writes report.html and the CSV files to out, and returns the report's path."""
    out.mkdir(parents=True, exist_ok=True)
    tf, pmk = rv.fund, rv.program
    rv.performance.to_csv(out / "performance.csv", float_format="%.6f")
    pd.DataFrame({"fund": tf.fund, "benchmark": tf.benchmark, "fund_in_dollars": tf.fund_local, "value": tf.values, "flow": tf.flows}).to_csv(
        out / "total_fund_quarters.csv", float_format="%.6f", date_format="%Y-%m-%d")
    tf.weights.to_csv(out / "weights.csv", float_format="%.6f", date_format="%Y-%m-%d")
    tf.effects.to_csv(out / "attribution_quarters.csv", float_format="%.8f", date_format="%Y-%m-%d")
    rv.attribution.to_csv(out / "attribution_windows.csv", float_format="%.8f")
    rv.years.to_csv(out / "attribution_years.csv", float_format="%.8f")
    rv.effects_by_sleeve.to_csv(out / "attribution_sleeves_last_year.csv", float_format="%.8f")
    rv.currency.to_csv(out / "currency_windows.csv", float_format="%.8f")
    rv.currency_by_year.to_csv(out / "currency_years.csv", float_format="%.8f")
    pd.DataFrame({f"{m.sleeve}": {**m.stats, "alpha": m.alpha, "alpha_t": m.alpha_t, "style_r2": m.style_r2} for m in rv.managers}).to_csv(
        out / "managers.csv", float_format="%.6f")
    pd.DataFrame({m.fund: m.style for m in rv.managers}).to_csv(out / "style_weights.csv", float_format="%.6f")
    pmk.horizons.to_csv(out / "private_equity_horizons.csv", float_format="%.6f", date_format="%Y-%m-%d")
    pmk.strategies.to_csv(out / "private_equity_strategies.csv", float_format="%.6f")
    pmk.vintages.to_csv(out / "private_equity_vintages.csv", float_format="%.6f")
    pmk.j_curve.to_csv(out / "j_curve.csv", float_format="%.6f")
    pmk.composites.to_csv(out / "strategy_composites.csv", index=False, float_format="%.6f", date_format="%Y-%m-%d")
    pmk.flows.to_csv(out / "private_equity_cash_flows.csv", index=False, float_format="%.2f", date_format="%Y-%m-%d")
    pmk.renamed.to_csv(out / "renamed_funds.csv", index=False, date_format="%Y-%m-%d")
    if pmk.reported is not None:
        pmk.reported.to_csv(out / "wsib_report_totals.csv", float_format="%.4f", date_format="%Y-%m-%d")
    pd.concat({"plan": rv.pacing["base"], "fall": rv.pacing["shocked"], "fall_and_pause": rv.pacing["paused"]}).to_csv(
        out / "pacing.csv", float_format="%.6f")
    path = out / "report.html"
    path.write_text(render(rv), encoding="utf-8")
    return path

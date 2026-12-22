"""Parsers for each source, the sample folder, and the dataset a run uses.

The parsers are pure: they take text or a file and return tables. data/sample
holds everything a run needs, already parsed, so `--sample` works offline:

    ctf_allocation.csv      market value and weight of each asset class, each quarter
    ctf_returns.csv         page 5 of each quarterly report: returns of the fund,
                            each asset class and their benchmarks
    ctf_managers.csv        page 6: returns of each public equity manager
    ctf_manager_values.csv  page 7: market value of each public equity manager
    ctf_unfunded.csv        unfunded commitments of each private market class
    ctf_monthly.csv         market value of each defined benefit plan at each month end
    policy_targets.csv      the CTF's target for each asset class and when it took effect
    daily_returns.csv       daily total returns of the index funds in the daily estimate
    monthly_returns.csv     monthly total returns of the MSCI ACWI ETF and the S&P 500
    wsib_panel.csv          every fund in every WSIB private equity report
    wsib_totals.csv         each private equity report's total line
    peers.csv               Oregon's private equity funds, for quartiles by vintage

Prices are kept only as returns. data/reference/wsib_annual_reports.csv
holds the figures from the annual reports for June 2021 to June 2023.
"""

from __future__ import annotations

import pathlib
import re
import warnings

import numpy as np
import pandas as pd

SAMPLE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sample"
REFERENCE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "reference"
ANNUAL_FILE = REFERENCE_DIR / "wsib_annual_reports.csv"

# ---------------------------------------------------------------------------
# Market data


def parse_price_csv(text_or_path) -> pd.Series:
    """Adjusted closes from a cached Yahoo Finance file (Date, Close, Adj Close)."""
    frame = pd.read_csv(text_or_path)
    frame.columns = [str(c).strip() for c in frame.columns]
    if "Date" not in frame.columns or "Adj Close" not in frame.columns:
        raise ValueError(f"not a price file: columns are {list(frame.columns)}")
    frame = frame[pd.to_numeric(frame["Adj Close"], errors="coerce").notna()]
    out = pd.Series(pd.to_numeric(frame["Adj Close"]).to_numpy(dtype=float), index=pd.to_datetime(frame["Date"].astype(str).str[:10]))
    return out[~out.index.duplicated(keep="last")].sort_index()


def last_complete_month(last_day) -> pd.Timestamp:
    """The end of the last calendar month that daily data reaching
    `last_day` covers in full: a month counts once the data reaches its
    last weekday."""
    last_day = pd.Timestamp(last_day).normalize()
    if last_day >= pd.offsets.BMonthEnd().rollforward(last_day):
        return last_day + pd.offsets.MonthEnd(0)
    return last_day - pd.offsets.MonthEnd(1)


def monthly_total_returns(adjusted: dict[str, pd.Series]) -> pd.DataFrame:
    """Month-end to month-end returns of each adjusted close. A month counts
    only once a ticker has a price at both ends of it, so the month under
    way when the prices were downloaded is left out."""
    columns = {}
    for ticker, series in adjusted.items():
        series = series.dropna()
        last = series.resample("ME").last().loc[:last_complete_month(series.index.max())]
        columns[ticker] = last.pct_change()
    frame = pd.DataFrame(columns)
    frame.index.name = "month"
    return frame.iloc[1:]


def daily_total_returns(adjusted: dict[str, pd.Series], start="2023-12-01") -> pd.DataFrame:
    """Day-to-day returns of each adjusted close from `start`, on the days
    all of them traded."""
    frame = pd.DataFrame(adjusted).dropna()
    out = frame.pct_change().loc[pd.Timestamp(start):].dropna()
    out.index.name = "date"
    return out


# ---------------------------------------------------------------------------
# WSIB private equity reports

_NUM = r"\(?-?[\d,]+(?:\.\d+)?\)?|-"
_ROW = re.compile(
    r"^(?P<name>.+?)\s+(?P<date>\d{1,2}/\d{1,2}/\d{4}|N/A)\s+"
    rf"(?P<committed>{_NUM})\s+(?P<paid_in>{_NUM})\s+(?P<unfunded>{_NUM})\s+(?P<nav>{_NUM})\s+"
    rf"(?P<distributed>{_NUM})\s+(?P<total>{_NUM})\s+(?P<multiple>-?\(?[\d.]+\)?x|N/A)\s+(?P<gain>{_NUM})\s+"
    r"(?P<irr>\(?-?[\d.]+%\)?|N/A|N/M|>\s?100%)$"
)
_AS_OF = re.compile(r"As of (\w+ \d{1,2}, \d{4})")


def wsib_number(token: str) -> float:
    """'1,234' -> 1234.0, '(1,234)' -> -1234.0, '-' -> 0.0.

    An opening parenthesis is enough to mark a negative: in the December 2023
    report the closing one is lost from a couple of rows when the text is read."""
    token = token.strip()
    if token in ("-", ""):
        return 0.0
    negative = token.startswith("(")
    value = float(token.strip("()").replace(",", "").rstrip("x%"))
    return -value if negative else value


STRATEGIES = (
    "Corporate Finance/Buyout - Large", "Corporate Finance/Buyout - Mega", "Corporate Finance/Buyout - Mid",
    "Corporate Finance/Buyout - Small", "Distressed Debt", "Growth Equity", "Mezzanine", "Real Estate - Debt",
    "Co-Investment", "Special Situation", "Venture Capital",
)
_SKIP = ("subtotal", "total", "investment name", "washington state", "performance summary", "private equity portfolio",
         "hamilton lane", "page ", "as of ", "(a)", "(b)", "(c)", "local adjusted")
_NUMBERS = re.compile(r"\(?-?[\d,]{4,}(?:\.\d+)?\)?")


def parse_wsib_lines(lines: list[str]) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    """Fund rows from the text lines of one WSIB report, with the strategy
    heading each falls under. Subtotal, header and footer lines are skipped.
    A line that carries amounts but does not read as a fund row raises an
    error rather than being dropped."""
    as_of, strategy, rows = None, None, []
    for raw in lines:
        line = " ".join(raw.split())
        if not line:
            continue
        found = _AS_OF.search(line)
        if found and as_of is None:
            as_of = pd.Timestamp(found.group(1))
            continue
        lowered = line.lower()
        match = _ROW.match(line)
        if match and not lowered.startswith(("subtotal", "total")):
            irr = match.group("irr")
            if irr.startswith(">"):
                irr = "N/M"
            rows.append({
                "fund": match.group("name").strip(),
                "strategy": strategy,
                "initial_date": pd.NaT if match.group("date") == "N/A" else pd.Timestamp(match.group("date")),
                "committed": wsib_number(match.group("committed")),
                "paid_in": wsib_number(match.group("paid_in")),
                "unfunded": wsib_number(match.group("unfunded")),
                "nav": wsib_number(match.group("nav")),
                "distributed": wsib_number(match.group("distributed")),
                "total_value": wsib_number(match.group("total")),
                "gain": wsib_number(match.group("gain")),
                "multiple": np.nan if match.group("multiple") == "N/A" else wsib_number(match.group("multiple")),
                # Rounded so a figure read back from data/sample is the same number.
                "irr": np.nan if irr in ("N/A", "N/M") else round(wsib_number(irr) / 100, 6),
            })
            continue
        # On the first table page the heading shares its line with the tail of
        # the column titles, so a heading is a line that starts with a strategy
        # name and carries no amounts.
        heading = next((s for s in STRATEGIES if lowered.startswith(s.lower()) and not _NUMBERS.search(line)), None)
        if heading:
            strategy = heading
            continue
        if lowered.startswith(_SKIP) or "capital committed" in lowered or "subtotal" in lowered:
            continue
        if len(_NUMBERS.findall(line)) >= 5:
            raise ValueError(f"a line with amounts could not be read as a fund: {line!r}")
    return as_of, pd.DataFrame(rows)


def check_wsib_rows(rows: pd.DataFrame, tolerance: float = 2.0) -> pd.DataFrame:
    """Rows whose own columns disagree, which would mean a misread line:
    total value must equal NAV plus distributions, and the gain must equal
    total value less paid-in capital (to a couple of dollars of rounding)."""
    bad_total = (rows["total_value"] - rows["nav"] - rows["distributed"]).abs() > tolerance
    bad_gain = (rows["gain"] - (rows["total_value"] - rows["paid_in"])).abs() > tolerance
    return rows[bad_total | bad_gain]


_TOTAL_COLUMNS = ("committed", "paid_in", "unfunded", "nav", "distributed", "total_value")


def wsib_total(lines: list[str]) -> pd.Series | None:
    """The report's own 'Total Portfolio' line: the amounts in the order of
    the fund columns (commitment, paid-in, unfunded, NAV, distributions,
    total value) and the program's since-inception IRR, which only the
    report can give (it comes from every cash flow since 1981)."""
    for raw in lines:
        line = " ".join(raw.split()).replace("$", "")
        if line.lower().startswith("total portfolio"):
            amounts = re.findall(rf"(?<![\w.])(?:{_NUM})(?=\s|$)", line[len("total portfolio"):])
            amounts = [a for a in amounts if not a.endswith("%")][:len(_TOTAL_COLUMNS)]
            irr = re.search(r"(\(?-?[\d.]+%\)?)$", line)
            if len(amounts) == len(_TOTAL_COLUMNS):
                values = [wsib_number(a) for a in amounts] + [round(wsib_number(irr.group(1)) / 100, 6) if irr else np.nan]
                return pd.Series(values, index=list(_TOTAL_COLUMNS) + ["irr"])
    return None


def check_wsib_total(rows: pd.DataFrame, total: pd.Series) -> list[str]:
    """Columns where the fund rows do not add up to the report's total line.
    Each row is rounded to the dollar, so the sums may differ by up to a
    dollar per row; a dropped or misread fund would be far more."""
    sums = rows[list(_TOTAL_COLUMNS)].sum()
    return [c for c in _TOTAL_COLUMNS if abs(sums[c] - total[c]) > len(rows)]


def read_pdf_lines(path: pathlib.Path) -> list[str]:
    import pdfplumber

    lines = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            lines.extend((page.extract_text() or "").splitlines())
    return lines


def parse_wsib_report(path: pathlib.Path, quarter) -> tuple[pd.DataFrame, pd.Series]:
    """The fund rows and the total line of one WSIB report, after three
    checks: the report's as-of date matches the quarter in its file name,
    every row adds up on its own, and the rows add up to the total line."""
    lines = read_pdf_lines(path)
    as_of, rows = parse_wsib_lines(lines)
    if as_of is None:
        raise ValueError(f"{path.name}: no 'As of' date found")
    if as_of != pd.Timestamp(quarter):
        raise ValueError(f"{path.name}: the report says {as_of:%Y-%m-%d}, the file name says {pd.Timestamp(quarter):%Y-%m-%d}")
    if rows.empty:
        raise ValueError(f"{path.name}: no fund rows found")
    bad = check_wsib_rows(rows)
    if len(bad):
        raise ValueError(f"{path.name}: {len(bad)} rows do not add up, for example {bad.iloc[0]['fund']}")
    total = wsib_total(lines)
    if total is None:
        raise ValueError(f"{path.name}: no 'Total Portfolio' line found")
    off = check_wsib_total(rows, total)
    if off:
        raise ValueError(f"{path.name}: the fund rows do not add up to the report's total for {', '.join(off)}")
    return rows.assign(quarter=as_of), total.rename(as_of)


def parse_wsib_reports(paths: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every fund row from every WSIB report, stacked into one panel, and
    each report's total line, one row per quarter."""
    parsed = [parse_wsib_report(path, quarter) for quarter, path in sorted(paths.items())]
    panel = pd.concat([rows for rows, _ in parsed], ignore_index=True)
    totals = pd.DataFrame([total for _, total in parsed])
    totals.index.name = "quarter"
    columns = ["quarter", "fund", "strategy", "initial_date", "committed", "paid_in", "unfunded", "nav", "distributed", "multiple", "irr"]
    return panel[columns], totals


# ---------------------------------------------------------------------------
# Oregon's private equity portfolio report (the peer group)

_MONEY = r"\(?\$?\s?-?[\d,]+\.\d+\)?"
_OREGON_ROW = re.compile(
    r"^(?P<sold>\*\s*)?(?P<vintage>(?:19|20)\d{2})\s+(?P<name>.+?)\s+"
    rf"(?P<commitment>{_MONEY})\s+(?P<contributed>{_MONEY})\s+(?P<distributed>{_MONEY})\s+(?P<value>{_MONEY})\s+"
    r"(?P<multiple>-?[\d.]+x|n\.?m\.?|NM)(?:\s+(?P<irr>-?[\d.]+%|n\.?m\.?|NM))?$",
    re.IGNORECASE,
)
_OREGON_TOTAL = re.compile(rf"^Total\s+(?P<commitment>{_MONEY})\s+(?P<contributed>{_MONEY})\s+(?P<distributed>{_MONEY})\s+(?P<value>{_MONEY})\b")
OREGON_AMOUNTS = ("commitment", "contributed", "distributed", "value")


def oregon_money(token: str) -> float:
    """'$1,579.1' -> 1579.1 and '($3.5)' -> -3.5, in millions of dollars."""
    token = token.replace("$", "").replace(" ", "")
    negative = token.startswith("(") and token.endswith(")")
    value = float(token.strip("()").replace(",", ""))
    return -value if negative else value


def parse_oregon_lines(lines: list[str]) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    """Fund rows from the text lines of one Oregon report: vintage, name,
    amounts in millions of dollars, TVPI and IRR, and whether the fund was
    sold in the secondary market (marked with an asterisk; the report warns
    that its figures then stop at the sale). Multiples and IRRs marked not
    meaningful come back as NaN."""
    as_of, rows = None, []
    for raw in lines:
        line = " ".join(raw.split())
        found = _AS_OF.search(line)
        if found and as_of is None:
            as_of = pd.Timestamp(found.group(1))
            continue
        match = _OREGON_ROW.match(line)
        if not match:
            continue
        multiple, irr = match.group("multiple"), match.group("irr")
        rows.append({
            "vintage": int(match.group("vintage")),
            "fund": match.group("name").lstrip("* ").strip(),
            "commitment": oregon_money(match.group("commitment")),
            "contributed": oregon_money(match.group("contributed")),
            "distributed": oregon_money(match.group("distributed")),
            "value": oregon_money(match.group("value")),
            "tvpi": float(multiple[:-1]) if multiple.lower().endswith("x") else np.nan,
            "irr": round(float(irr[:-1]) / 100, 6) if irr and irr.endswith("%") else np.nan,
            "sold": match.group("sold") is not None,
        })
    return as_of, pd.DataFrame(rows)


def oregon_total(lines: list[str]) -> pd.Series | None:
    """The amounts on the report's Total line, in millions of dollars."""
    for raw in lines:
        found = _OREGON_TOTAL.match(" ".join(raw.split()))
        if found:
            return pd.Series({k: oregon_money(found.group(k)) for k in OREGON_AMOUNTS})
    return None


def check_oregon_total(rows: pd.DataFrame, total: pd.Series) -> list[str]:
    """Columns where the fund rows do not add up to the Total line. Each
    figure is rounded to $0.1 million, so the sums may differ by up to
    $0.05 million a row."""
    sums = rows[list(OREGON_AMOUNTS)].sum()
    return [c for c in OREGON_AMOUNTS if abs(sums[c] - total[c]) > 0.05 * len(rows)]


def parse_oregon_pdf(path: pathlib.Path) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    """The fund rows of one Oregon report, checked against its Total line."""
    lines = read_pdf_lines(path)
    as_of, rows = parse_oregon_lines(lines)
    if rows.empty:
        raise ValueError(f"{path.name}: no fund rows found")
    total = oregon_total(lines)
    if total is None:
        raise ValueError(f"{path.name}: no Total line found")
    off = check_oregon_total(rows, total)
    if off:
        raise ValueError(f"{path.name}: the fund rows do not add up to the report's total for {', '.join(off)}")
    return as_of, rows


# ---------------------------------------------------------------------------
# The CTF from the quarterly reports

def ctf_tables(reports: dict) -> dict[str, pd.DataFrame]:
    """The parsed quarterly reports (wsib.QuarterlyReport by quarter) as
    five long tables, one row per quarter and item."""
    alloc, perf, mgr, vals, unf = [], [], [], [], []
    for quarter, rep in sorted(reports.items()):
        alloc.append(rep.allocation.reset_index().assign(quarter=quarter))
        perf.append(rep.performance.assign(quarter=quarter))
        mgr.append(rep.managers.assign(quarter=quarter))
        vals.append(rep.manager_values.assign(quarter=quarter))
        unf.append(pd.DataFrame({"asset_class": list(rep.unfunded), "unfunded": list(rep.unfunded.values())}).assign(quarter=quarter))
        unf.append(pd.DataFrame({"asset_class": ["Total Fund"], "unfunded": [np.nan], "total": [rep.total]}).assign(quarter=quarter))

    def first(frames, cols):
        frame = pd.concat(frames, ignore_index=True)
        return frame[["quarter"] + [c for c in cols if c in frame]]

    return {
        "allocation": first(alloc, ["asset_class", "market_value", "weight", "weight_with_overlay"]),
        "performance": first(perf, ["asset_class", "role", "label", "market_value", "weight", "qtr", "1y", "3y", "5y", "10y", "20y"]),
        "managers": first(mgr, ["section", "group", "kind", "label", "benchmark", "qtr", "1y", "3y", "5y", "10y"]),
        "manager_values": first(vals, ["section", "part", "label", "market_value", "share"]),
        "unfunded": first(unf, ["asset_class", "unfunded", "total"]),
    }


def check_monthly(monthly: pd.DataFrame, quarter_totals: pd.Series, tolerance: float = 10.0) -> tuple[pd.DataFrame, list[str]]:
    """Month-end values that cannot be used, with the reason: a month whose
    every plan repeats the month before to the dollar, and a quarter end
    whose total differs from the quarterly report's. The monthly totals
    otherwise match the quarterly reports to within a few dollars."""
    pivot = monthly.pivot_table(index="month", columns="plan", values="market_value").sort_index()
    flags = []
    months = list(pivot.index)
    for before, month in zip(months, months[1:]):
        if (month - before).days < 40 and pivot.loc[month].equals(pivot.loc[before]):
            flags.append({"month": month, "reason": f"{month:%B %Y} repeats {before:%B %Y} plan by plan, to the dollar"})
    for quarter, total in quarter_totals.items():
        if quarter in pivot.index and abs(pivot.loc[quarter, "Total"] - total) > tolerance:
            flags.append({"month": quarter, "reason": f"{quarter:%B %Y} shows ${pivot.loc[quarter, 'Total'] / 1e9:,.2f}bn where the "
                                                      f"quarterly report shows ${total / 1e9:,.2f}bn for the same day"})
    out = pd.DataFrame(flags, columns=["month", "reason"])
    if len(out):
        out = out.groupby("month", as_index=False)["reason"].agg("; ".join)
    return out, [r.reason for r in out.itertuples()]


def policy_schedule(annual: pd.DataFrame, effective: pd.Timestamp, schedule: pd.DataFrame) -> pd.DataFrame:
    """Targets for each asset class and the date each took effect: the
    calendar-year schedule of the April 2022 policy from the annual report,
    then the schedule of the current policy. A policy's first year takes
    effect when the board adopts it and each later year on January 1.
    Classes without a line in a schedule (innovation and cash) have a
    target of zero. `adopted` is the date the board adopted the current
    policy; the annual report does not give the day for the older one."""
    old = annual[annual["item"].str.startswith("target_")].copy()
    old["asset_class"] = old["item"].str.removeprefix("target_").str.replace("_", " ").str.title()
    old["effective"] = pd.to_datetime(old["date"])
    rows = old[old["effective"] < effective][["effective", "asset_class", "value"]].rename(columns={"value": "target"})
    rows["adopted"] = pd.NaT
    new = []
    for i, (year, targets) in enumerate(schedule.iterrows()):
        when = effective if i == 0 else pd.Timestamp(year=int(year), month=1, day=1)
        new += [{"effective": when, "asset_class": cls, "target": float(t), "adopted": effective} for cls, t in targets.items()]
    out = pd.concat([rows, pd.DataFrame(new)], ignore_index=True)
    for when, part in out.groupby("effective"):
        if abs(part["target"].sum() - 1) > 1e-9:
            raise ValueError(f"the targets in effect from {when:%Y-%m-%d} add up to {part['target'].sum():.4f}")
    return out.sort_values(["effective", "asset_class"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# The dataset

def _cached(cache: pathlib.Path, relative: pathlib.Path) -> pathlib.Path:
    path = cache / relative
    if not path.exists():
        raise RuntimeError(f"{path} is missing; run `portfolio-performance download` first")
    return path


def _keep_older(new: pd.DataFrame, old: pd.DataFrame | None, key: str = "quarter") -> pd.DataFrame:
    """The new rows, plus rows of the sample for periods the new data lacks.
    The WSIB keeps about three years of reports online, so a report that
    has dropped off the website lives on in data/sample."""
    if old is None or old.empty:
        return new
    if new.empty:
        return old.reset_index(drop=True)
    old = old[~old[key].isin(set(new[key]))]
    if old.empty:
        return new.reset_index(drop=True)
    return pd.concat([old, new], ignore_index=True).sort_values(key, kind="mergesort").reset_index(drop=True)


def build_dataset(cache: pathlib.Path, sample: pathlib.Path | None = SAMPLE_DIR):
    """Everything a review needs, parsed from the downloads in the cache,
    with older periods from data/sample where the cache no longer has them.
    Nothing is fetched here; `portfolio-performance download` does that."""
    from . import sources, wsib
    from .pipeline import Dataset

    saved = load_sample(sample) if sample is not None and (sample / "ctf_returns.csv").exists() else None
    notes = []

    paths = sources.cached_quarterly_reports(cache)
    if not paths and saved is None:
        raise RuntimeError(f"no WSIB quarterly reports in {cache / 'wsib'}; run `portfolio-performance download` first")
    tables = ctf_tables({q: wsib.parse_quarterly(p, q) for q, p in paths.items()}) if paths else {}
    for name in ("allocation", "performance", "managers", "manager_values", "unfunded"):
        older = getattr(saved, name) if saved is not None else None
        tables[name] = _keep_older(tables[name], older) if name in tables else older

    frames = []
    for year, path in sources.cached_monthly_reports(cache).items():
        try:
            frames.append(wsib.parse_monthly(path))
        except ValueError as err:
            notes.append(f"Monthly values for {year} not read: {err}")
    monthly = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["month", "plan", "market_value"])
    monthly = _keep_older(monthly, saved.monthly if saved is not None else None, key="month")
    # Each file lists its months newest first; keep the plans' order within a month.
    monthly = monthly.sort_values("month", kind="mergesort").reset_index(drop=True)

    annual = pd.read_csv(ANNUAL_FILE, parse_dates=["date"])
    policy_path = cache / sources.POLICY_FILE
    if policy_path.exists():
        targets = policy_schedule(annual, *wsib.parse_policy(policy_path)[::2])
    elif saved is not None:
        targets = saved.targets
    else:
        raise RuntimeError(f"{policy_path} is missing; run `portfolio-performance download` first")

    prices = {t: parse_price_csv(_cached(cache, sources.price_file(t))) for t in sources.TICKERS}
    daily = daily_total_returns({t: prices[t] for t in sources.PROXIES})
    index_monthly = monthly_total_returns({t: prices[t] for t in sources.PUBLIC_INDICES})

    reports = sources.cached_wsib_reports(cache)
    if reports:
        panel, totals = parse_wsib_reports(reports)
        panel = _keep_older(panel, saved.panel if saved is not None else None)
        if saved is not None and saved.reported is not None:
            totals = pd.concat([saved.reported[~saved.reported.index.isin(totals.index)], totals]).sort_index()
    elif saved is not None:
        panel, totals = saved.panel, saved.reported
    else:
        raise RuntimeError(f"no WSIB private equity reports in {cache / 'wsib'}; run `portfolio-performance download` first")
    oregon = sources.cached_oregon_reports(cache)
    latest = panel["quarter"].max()
    if oregon:
        # The peer group comes from the Oregon report for the same quarter as
        # the latest WSIB report, or the nearest one before it.
        earlier = [q for q in oregon if q <= latest]
        chosen = max(earlier) if earlier else min(oregon)
        as_of, peers = parse_oregon_pdf(oregon[chosen])
        if as_of is not None and as_of != chosen:
            raise ValueError(f"{oregon[chosen].name}: the report says {as_of:%Y-%m-%d}, the file name says {chosen:%Y-%m-%d}")
        peers = peers.assign(as_of=chosen)
    elif saved is not None and saved.peers is not None:
        peers = saved.peers
    else:
        raise RuntimeError(f"no Oregon reports in {cache / 'oregon'}; run `portfolio-performance download` first")
    return Dataset(tables["allocation"], tables["performance"], tables["managers"], tables["manager_values"], tables["unfunded"],
                   monthly, targets, annual, daily, index_monthly, panel, peers, totals, notes)


_DATES = {"ctf_allocation.csv": ["quarter"], "ctf_returns.csv": ["quarter"], "ctf_managers.csv": ["quarter"],
          "ctf_manager_values.csv": ["quarter"], "ctf_unfunded.csv": ["quarter"], "ctf_monthly.csv": ["month"],
          "policy_targets.csv": ["effective", "adopted"]}


def save_sample(dataset, folder: pathlib.Path = SAMPLE_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    kw = {"index": False, "date_format": "%Y-%m-%d"}
    # Amounts are whole dollars and returns have four decimals in the
    # reports; fifteen significant digits keep both exact.
    dataset.allocation.to_csv(folder / "ctf_allocation.csv", float_format="%.15g", **kw)
    dataset.performance.to_csv(folder / "ctf_returns.csv", float_format="%.15g", **kw)
    dataset.managers.to_csv(folder / "ctf_managers.csv", float_format="%.15g", **kw)
    dataset.manager_values.to_csv(folder / "ctf_manager_values.csv", float_format="%.15g", **kw)
    dataset.unfunded.to_csv(folder / "ctf_unfunded.csv", float_format="%.15g", **kw)
    dataset.monthly.to_csv(folder / "ctf_monthly.csv", float_format="%.15g", **kw)
    dataset.targets.to_csv(folder / "policy_targets.csv", float_format="%.15g", **kw)
    dataset.daily.to_csv(folder / "daily_returns.csv", float_format="%.10f", date_format="%Y-%m-%d")
    dataset.index_monthly.to_csv(folder / "monthly_returns.csv", float_format="%.8f", date_format="%Y-%m-%d")
    # The private equity amounts are whole dollars: ten significant digits keep them exact.
    dataset.panel.to_csv(folder / "wsib_panel.csv", index=False, float_format="%.10g", date_format="%Y-%m-%d")
    if dataset.reported is not None:
        dataset.reported.to_csv(folder / "wsib_totals.csv", float_format="%.15g", date_format="%Y-%m-%d")
    if dataset.peers is not None:
        dataset.peers.to_csv(folder / "peers.csv", index=False, float_format="%.6f")


def load_sample(folder: pathlib.Path = SAMPLE_DIR):
    from .pipeline import Dataset

    def read(name):
        frame = pd.read_csv(folder / name)
        for column in _DATES.get(name, []):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        return frame

    daily = pd.read_csv(folder / "daily_returns.csv", index_col="date", parse_dates=True)
    index_monthly = pd.read_csv(folder / "monthly_returns.csv", index_col="month", parse_dates=True)
    panel = pd.read_csv(folder / "wsib_panel.csv", parse_dates=["quarter", "initial_date"])
    peers_path, totals_path = folder / "peers.csv", folder / "wsib_totals.csv"
    peers = pd.read_csv(peers_path) if peers_path.exists() else None
    totals = pd.read_csv(totals_path, index_col="quarter", parse_dates=True) if totals_path.exists() else None
    annual = pd.read_csv(ANNUAL_FILE, parse_dates=["date"])
    return Dataset(read("ctf_allocation.csv"), read("ctf_returns.csv"), read("ctf_managers.csv"), read("ctf_manager_values.csv"),
                   read("ctf_unfunded.csv"), read("ctf_monthly.csv"), read("policy_targets.csv"), annual, daily, index_monthly,
                   panel, peers, totals, [])

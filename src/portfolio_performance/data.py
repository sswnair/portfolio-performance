"""Parsers for each source, the sample folder, and the dataset a run uses.

The parsers are pure: they take text or a file and return tables. data/sample
holds everything a run needs, already parsed, so `--sample` works offline:

    monthly_returns.csv   total returns by month from Yahoo Finance adjusted closes
    fx_monthly.csv        ECB reference rate, US dollars per euro, at each month end
    rates_monthly.csv     ECB deposit facility rate and US 3-month T-bill rate, percent
    wsib_panel.csv        every fund in every WSIB quarterly private equity report
    wsib_totals.csv       each WSIB report's total line, with the program's since-inception IRR
    peers.csv             Oregon's private equity funds, for quartiles by vintage
"""

from __future__ import annotations

import io
import pathlib
import re

import numpy as np
import pandas as pd

SAMPLE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "sample"
REFERENCE_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "reference"


def expense_ratios(path: pathlib.Path = REFERENCE_DIR / "expense_ratios.csv") -> dict[str, float]:
    """Each mutual fund's annual expense ratio, from its latest prospectus or
    shareholder report (see the source column)."""
    frame = pd.read_csv(path)
    return dict(zip(frame["ticker"], frame["expense_ratio"].astype(float)))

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
    return out.sort_index()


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


def parse_ecb_csv(text: str) -> pd.Series:
    """One series from the ECB Data Portal's csvdata output (TIME_PERIOD, OBS_VALUE)."""
    frame = pd.read_csv(io.StringIO(text.lstrip("﻿")))
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(frame.columns):
        raise ValueError("not an ECB data file: no TIME_PERIOD and OBS_VALUE columns")
    out = pd.Series(pd.to_numeric(frame["OBS_VALUE"], errors="coerce").to_numpy(), index=pd.to_datetime(frame["TIME_PERIOD"]))
    return out.dropna().sort_index()


def parse_fred_csv(text: str) -> pd.Series:
    frame = pd.read_csv(io.StringIO(text.lstrip("﻿")), dtype=str)
    if frame.shape[1] != 2 or frame.columns[0].strip().lower() not in ("observation_date", "date"):
        raise ValueError("not a FRED file")
    values = pd.to_numeric(frame.iloc[:, 1].str.strip().replace(".", None), errors="coerce")
    return pd.Series(values.to_numpy(dtype=float), index=pd.to_datetime(frame.iloc[:, 0])).dropna().sort_index()


def month_end_fx(daily: pd.Series) -> pd.Series:
    """US dollars per euro on the last fixing of each complete month."""
    return daily.resample("ME").last().dropna().loc[:last_complete_month(daily.index.max())]


def monthly_average(daily: pd.Series) -> pd.Series:
    """The average level over each calendar month, filling days without a
    fixing (weekends and holidays) from the day before."""
    days = pd.date_range(daily.index.min(), daily.index.max() + pd.offsets.MonthEnd(0), freq="D")
    calendar = daily.resample("D").last().reindex(days).ffill()
    return calendar.resample("ME").mean()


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
# The dataset

def _cached(cache: pathlib.Path, relative: pathlib.Path) -> pathlib.Path:
    path = cache / relative
    if not path.exists():
        raise RuntimeError(f"{path} is missing; run `portfolio-performance download` first")
    return path


def build_dataset(cache: pathlib.Path):
    """Everything a review needs, parsed from the downloads in the cache.
    Nothing is fetched here; `portfolio-performance download` does that."""
    from . import sources
    from .pipeline import Dataset

    prices = {t: parse_price_csv(_cached(cache, sources.price_file(t))) for t in sources.TICKERS}
    monthly = monthly_total_returns(prices)
    fx = month_end_fx(parse_ecb_csv(_cached(cache, sources.FX_FILE).read_text(encoding="utf-8")))
    deposit = monthly_average(parse_ecb_csv(_cached(cache, sources.DFR_FILE).read_text(encoding="utf-8")))
    tbill = parse_fred_csv(_cached(cache, sources.TBILL_FILE).read_text(encoding="utf-8"))
    tbill.index = tbill.index + pd.offsets.MonthEnd(0)
    reports = sources.cached_wsib_reports(cache)
    if not reports:
        raise RuntimeError(f"no WSIB reports in {cache / 'wsib'}; run `portfolio-performance download` first")
    panel, totals = parse_wsib_reports(reports)
    oregon = sources.cached_oregon_reports(cache)
    if not oregon:
        raise RuntimeError(f"no Oregon reports in {cache / 'oregon'}; run `portfolio-performance download` first")
    # The peer group comes from the Oregon report for the same quarter as the
    # latest WSIB report, or the nearest one before it.
    latest = panel["quarter"].max()
    earlier = [q for q in oregon if q <= latest]
    chosen = max(earlier) if earlier else min(oregon)
    as_of, peers = parse_oregon_pdf(oregon[chosen])
    if as_of is not None and as_of != chosen:
        raise ValueError(f"{oregon[chosen].name}: the report says {as_of:%Y-%m-%d}, the file name says {chosen:%Y-%m-%d}")
    return Dataset(monthly, fx, tbill, deposit, panel, peers.assign(as_of=chosen), expense_ratios(), totals)


def save_sample(dataset, folder: pathlib.Path = SAMPLE_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    dataset.monthly.to_csv(folder / "monthly_returns.csv", float_format="%.8f", date_format="%Y-%m-%d")
    dataset.fx.rename("usd_per_eur").to_csv(folder / "fx_monthly.csv", float_format="%.4f", date_format="%Y-%m-%d", index_label="month")
    pd.DataFrame({"deposit_rate": dataset.deposit, "tbill_rate": dataset.tbill}).to_csv(
        folder / "rates_monthly.csv", float_format="%.4f", date_format="%Y-%m-%d", index_label="month")
    # The WSIB amounts are whole dollars: ten significant digits keep them exact.
    dataset.panel.to_csv(folder / "wsib_panel.csv", index=False, float_format="%.10g", date_format="%Y-%m-%d")
    if dataset.reported is not None:
        dataset.reported.to_csv(folder / "wsib_totals.csv", float_format="%.15g", date_format="%Y-%m-%d")
    if dataset.peers is not None:
        dataset.peers.to_csv(folder / "peers.csv", index=False, float_format="%.6f")


def load_sample(folder: pathlib.Path = SAMPLE_DIR):
    from .pipeline import Dataset

    monthly = pd.read_csv(folder / "monthly_returns.csv", index_col="month", parse_dates=True)
    fx = pd.read_csv(folder / "fx_monthly.csv", index_col="month", parse_dates=True)["usd_per_eur"]
    rates = pd.read_csv(folder / "rates_monthly.csv", index_col="month", parse_dates=True)
    panel = pd.read_csv(folder / "wsib_panel.csv", parse_dates=["quarter", "initial_date"])
    peers_path, totals_path = folder / "peers.csv", folder / "wsib_totals.csv"
    peers = pd.read_csv(peers_path) if peers_path.exists() else None
    totals = pd.read_csv(totals_path, index_col="quarter", parse_dates=True) if totals_path.exists() else None
    return Dataset(monthly, fx, rates["tbill_rate"].dropna(), rates["deposit_rate"].dropna(), panel, peers, expense_ratios(), totals)

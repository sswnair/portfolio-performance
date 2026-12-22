"""Writes data/reference/wsib_annual_reports.csv from WSIB's annual reports
for the fiscal years to June 30, 2022 and 2023.

The quarterly reports online start in March 2024, so the years around the
2022 market fall come from these two reports: the CTF's value and its
private equity at each June 30, the returns of each asset class over each
fiscal year, and the money moved between asset classes. Every row keeps the
line of the report it comes from and its page, and the script stops if a
line it expects is missing. The policy targets of the April 2022 policy,
which ran until December 2025, come from the same report.

    python scripts/make_annual_reference.py [--cache data/cache]
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from portfolio_performance import sources  # noqa: E402

OUT = ROOT / "data" / "reference" / "wsib_annual_reports.csv"


def pages(path: pathlib.Path) -> list[str]:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return [p.extract_text() or "" for p in pdf.pages[:60]]


def numbers(line: str) -> list[float]:
    """Amounts on a line of the annual report. The text of the 2023 report
    splits some numbers after their first digit ('1 49,742.4'), and the
    reports print minus signs as hyphens of two kinds and negatives in
    parentheses."""
    line = line.replace("\u2010", "-")
    line = re.sub(r"(?<![\d,.])(\d) (\d{1,2},\d{3})", r"\1\2", line)
    line = re.sub(r"(?<![\d,.])(\d) (,\d{3})", r"\1\2", line)
    line = re.sub(r"\( (\d)", r"(\1", line)
    out = []
    for token in re.findall(r"\(?-?[\d,]+\.?\d*\)?%?", line):
        if not re.search(r"\d", token):
            continue
        negative = token.startswith("(") or token.startswith("-")
        value = float(token.strip("()%").lstrip("-").replace(",", ""))
        out.append(-value if negative else value)
    return out


def find(text_pages: list[str], start: str, report: str) -> tuple[int, str]:
    for i, text in enumerate(text_pages, start=1):
        for line in text.splitlines():
            if line.startswith(start):
                return i, line
    raise SystemExit(f"{report}: no line starting {start!r}")


def rows_for(report: str, text_pages: list[str], fy: int) -> list[dict]:
    rows = []
    june = pd.Timestamp(year=fy, month=6, day=30)
    before = pd.Timestamp(year=fy - 1, month=6, day=30)

    def add(date, item, value, unit, page, line):
        rows.append({"report": report, "page": page, "date": date.date(), "item": item, "value": value, "unit": unit, "line": line})

    categories = ("cash", "fixed_income", "public_equity", "alternatives", "total")
    page, line = find(text_pages, "Beginning Fiduciary Net Investment Position", report)
    for k, v in zip(categories, numbers(line)[:5]):
        add(before, f"position_{k}", v, "usd_m", page, line)
    page, line = find(text_pages, "Ending Fiduciary Net Investment Position", report)
    for k, v in zip(categories, numbers(line)[:5]):
        add(june, f"position_{k}", v, "usd_m", page, line)
    page, line = find(text_pages, "Transfers Between Asset Classes", report)
    for k, v in zip(categories[:4], numbers(line)[:4]):
        add(june, f"transfers_{k}", v, "usd_m", page, line)
    page, line = find(text_pages, "Net Amount Withdrawn", report)
    add(june, "net_withdrawn", numbers(line)[0], "usd_m", page, line)
    page, line = find(text_pages, f"CTF One Year Time Weighted Return", report)
    rets = numbers(line.split(str(fy), 1)[1])
    for k, v in zip(categories, rets):
        add(june, f"return_{k}", v / 100, "fraction", page, line)
    for name, key in (("Private Equity", "private_equity"), ("Real Estate", "real_estate"), ("Tangible Assets", "tangible_assets"),
                      ("Innovation", "innovation")):
        page, line = None, None
        for i, text in enumerate(text_pages, start=1):
            for candidate in text.splitlines():
                if re.fullmatch(rf"{name} [-\u2010]?[\d.]+% [-\u2010]?[\d.]+%", candidate):
                    page, line = i, candidate
        if line is None:
            raise SystemExit(f"{report}: no return line for {name}")
        add(june, f"return_{key}", numbers(line)[0] / 100, "fraction", page, line)
        for i, text in enumerate(text_pages, start=1):
            if "STATEMENT OF FIDUCIARY NET INVESTMENT POSITION" not in text:
                continue
            for candidate in text.splitlines():
                if re.match(rf"^{name} [\d ,]+ [-\u2010] [\d ,]+$", candidate):
                    add(june, f"ctf_{key}", numbers(candidate)[0], "usd", i, candidate)
    for i, text in enumerate(text_pages, start=1):
        for candidate in text.splitlines():
            if candidate.startswith("FIDUCIARY NET INVESTMENT POSITION, JUNE 30,"):
                year = int(re.search(r"JUNE 30, (\d{4})", candidate).group(1))
                add(pd.Timestamp(year=year, month=6, day=30), "ctf_position", numbers(candidate.split(str(year), 1)[1])[0], "usd", i, candidate)
    found = None
    for i, text in enumerate(text_pages, start=1):
        joined = " ".join(text.split())
        m = re.search(r"The net asset value of the private equity portfolio at the end of Fiscal Year (\d{4}) was \$([\d.]+) billion, "
                      r"approximately \$([\d.]+) (million|billion) (higher|lower) than the previous fiscal year", joined)
        if m:
            found = (i, m)
    if found is None:
        raise SystemExit(f"{report}: no sentence on the private equity NAV")
    i, m = found
    change = float(m.group(3)) * (1 if m.group(4) == "million" else 1000) * (1 if m.group(5) == "higher" else -1)
    add(june, "private_equity_change_from_year_before", change, "usd_m", i, m.group(0))
    return rows


def policy_rows(report: str, text_pages: list[str]) -> list[dict]:
    """The April 2022 policy's targets and the calendar-year-end targets it
    set for 2022 to 2025, from the FY2022 report."""
    rows = []
    for i, text in enumerate(text_pages, start=1):
        lines = text.splitlines()
        for j, line in enumerate(lines):
            if line.startswith("Asset Class 2022 2023 2024 2025"):
                for row in lines[j + 1:j + 6]:
                    m = re.match(r"^(Fixed Income|Tangible Assets|Real Estate|Public Equity|Private Equity) ([\d.]+)% ([\d.]+)% ([\d.]+)% ([\d.]+)%", row)
                    if not m:
                        raise SystemExit(f"{report}: unexpected line in the target schedule: {row!r}")
                    for year, value in zip((2022, 2023, 2024, 2025), m.groups()[1:]):
                        rows.append({"report": report, "page": i, "date": f"{year}-01-01", "item": f"target_{m.group(1).lower().replace(' ', '_')}",
                                     "value": float(value) / 100, "unit": "fraction", "line": row})
    if len(rows) != 20:
        raise SystemExit(f"{report}: found {len(rows)} target rows, expected 20")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=pathlib.Path, default=ROOT / "data" / "cache")
    args = parser.parse_args(argv)
    rows = []
    for fy in (2022, 2023):
        path = args.cache / "wsib" / f"ar{fy % 100:02d}.pdf"
        sources.fetch(sources.ANNUAL_URL.format(yy=fy % 100), path)
        text_pages = pages(path)
        rows += rows_for(path.name, text_pages, fy)
        if fy == 2022:
            rows += policy_rows(path.name, text_pages)
    frame = pd.DataFrame(rows)
    # June 30, 2022 is the end of one report's year and the start of the
    # other's, so it is in both. The two must agree.
    for (date, item), part in frame.groupby(["date", "item"]):
        if part["value"].nunique() > 1:
            raise SystemExit(f"the two reports disagree on {item} at {date}: {list(part['value'])}")
    frame = frame.drop_duplicates(["date", "item"], keep="first").sort_values(["date", "item"])
    frame.to_csv(OUT, index=False)
    print(f"{len(frame)} rows written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

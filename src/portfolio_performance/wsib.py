"""Parsers for the WSIB reports on the Commingled Trust Fund (CTF).

The quarterly report (qr<mmddyy>.pdf) covers every fund the WSIB runs. Pages
4 to 9 are the CTF:

    page 4   market value and weight of each asset class, with and without
             the cash overlay
    page 5   returns of each asset class and its benchmark over the quarter,
             1, 3, 5, 10 and 20 years, and of the total fund against the
             passive and implementation value added (IVA) benchmarks and the
             TUCS medians
    page 6   returns of each public equity manager and its benchmark
    page 7   market value of each public equity manager
    page 8   innovation portfolio, with its unfunded commitments
    page 9   private equity, real estate and tangible assets, with theirs

The monthly report (dbp<yy>.pdf) gives the market value of each defined
benefit plan at each month end. The allocation policy (2_10_050.pdf) gives
the targets.

Three of the 2025 reports have fonts whose ToUnicode maps are empty, so
pdfminer writes each glyph as "(cid:N)". The fonts are embedded TrueType
fonts with Identity encoding: N is the glyph id, and the font's own Unicode
cmap turns it back into a character. glyph_to_char reads that table.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import struct

import numpy as np
import pandas as pd

CLASSES = ("Fixed Income", "Private Credit", "Tangible Assets", "Real Estate", "Public Equity", "Private Equity",
           "Innovation", "Cash")
PRIVATE = ("Private Credit", "Tangible Assets", "Real Estate", "Private Equity", "Innovation")
HORIZONS = ("qtr", "1y", "3y", "5y", "10y", "20y")
MANAGER_HORIZONS = ("qtr", "1y", "3y", "5y", "10y")

# ---------------------------------------------------------------------------
# Text from the PDF, with the font fix

_CID = re.compile(r"^\(cid:(\d+)\)$")


def glyph_to_char(font: bytes) -> dict[int, str]:
    """Glyph id to character, from a TrueType font's Unicode cmap (platform 3,
    encoding 1, format 4).

    pdfminer has a reader for this table, but in segments that use
    idRangeOffset it reads glyph ids from the wrong place: the offset counts
    from the segment's own entry in the idRangeOffset array, not from the
    start of the array."""
    tables = struct.unpack(">H", font[4:6])[0]
    cmap = None
    for i in range(tables):
        tag, _, offset, _ = struct.unpack(">4sLLL", font[12 + 16 * i:28 + 16 * i])
        if tag == b"cmap":
            cmap = offset
    if cmap is None:
        return {}
    count = struct.unpack(">H", font[cmap + 2:cmap + 4])[0]
    table = None
    for i in range(count):
        platform, encoding, offset = struct.unpack(">HHL", font[cmap + 4 + 8 * i:cmap + 12 + 8 * i])
        if (platform, encoding) == (3, 1) and struct.unpack(">H", font[cmap + offset:cmap + offset + 2])[0] == 4:
            table = cmap + offset
    if table is None:
        return {}
    segments = struct.unpack(">H", font[table + 6:table + 8])[0] // 2
    ends = struct.unpack(f">{segments}H", font[table + 14:table + 14 + 2 * segments])
    at = table + 16 + 2 * segments
    starts = struct.unpack(f">{segments}H", font[at:at + 2 * segments])
    deltas = struct.unpack(f">{segments}h", font[at + 2 * segments:at + 4 * segments])
    range_at = at + 4 * segments
    offsets = struct.unpack(f">{segments}H", font[range_at:range_at + 2 * segments])
    out: dict[int, str] = {}
    for i, (start, end, delta, offset) in enumerate(zip(starts, ends, deltas, offsets)):
        if start == 0xFFFF:
            continue
        for code in range(start, end + 1):
            if offset:
                where = range_at + 2 * i + offset + 2 * (code - start)
                glyph = struct.unpack(">H", font[where:where + 2])[0]
                glyph = (glyph + delta) & 0xFFFF if glyph else 0
            else:
                glyph = (code + delta) & 0xFFFF
            if glyph and glyph not in out:
                out[glyph] = chr(code)
    return out


def _font_maps(pdf) -> dict[str, dict[int, str]]:
    """glyph_to_char for every embedded TrueType CID font pdfminer has loaded."""
    from pdfminer.pdffont import PDFCIDFont

    out = {}
    for font in pdf.rsrcmgr._cached_fonts.values():
        if not isinstance(font, PDFCIDFont) or getattr(font, "fontfile", None) is None or font.fontname in out:
            continue
        try:
            out[font.fontname] = glyph_to_char(font.fontfile.get_data())
        except (struct.error, IndexError):
            out[font.fontname] = {}
    return out


def page_chars(page) -> list[dict]:
    """The page's characters, with "(cid:N)" glyphs turned back into text."""
    chars = page.chars
    if not any(c["text"].startswith("(cid:") for c in chars):
        return chars
    maps = _font_maps(page.pdf)
    fixed = []
    for c in chars:
        found = _CID.match(c["text"])
        if found:
            c = dict(c, text=maps.get(c["fontname"], {}).get(int(found.group(1)), "?"))
        fixed.append(c)
    return fixed


def clean(text: str) -> str:
    """Hyphens and minus signs of every kind become '-', and runs of spaces one space."""
    text = re.sub("[\u2010\u2011\u2012\u2013\u2212]", "-", text)
    return re.sub(r"[ \t]+", " ", text)


def read_pages(path: pathlib.Path, pages: range | None = None) -> list[tuple[str, list[dict]]]:
    """Text and words of each page (the first ten by default)."""
    import pdfplumber
    from pdfplumber.utils import extract_text, extract_words

    out = []
    with pdfplumber.open(path) as pdf:
        wanted = pages if pages is not None else range(min(10, len(pdf.pages)))
        for i in wanted:
            chars = page_chars(pdf.pages[i])
            text = clean(extract_text(chars) or "")
            words = [dict(w, text=clean(w["text"])) for w in extract_words(chars)]
            out.append((text, words))
    return out


# ---------------------------------------------------------------------------
# Numbers

def money(token: str) -> float:
    """'$1,234' -> 1234.0"""
    return float(token.replace("$", "").replace(",", ""))


def percent(token: str) -> float:
    """'-1.25%' -> -0.0125, 'N/A' -> NaN"""
    token = token.strip()
    if token.upper() in ("N/A", "NA", "N/M"):
        return np.nan
    return float(token.rstrip("%").replace(",", "")) / 100


_PCT = re.compile(r"^-?\d[\d,]*\.\d+%$|^-?\d+%$|^N/A$")
_MONEY = re.compile(r"^\$[\d,]+$")


# ---------------------------------------------------------------------------
# Rows laid out in columns (pages 5 and 6)

def rows_of(words: list[dict], tolerance: float = 5.0) -> list[list[dict]]:
    """Words grouped into lines: a word joins the line above when its top is
    within `tolerance` points of the line's first word. Superscript footnote
    numbers sit two or three points above their line, so they join it."""
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if rows and w["top"] - rows[-1][0]["top"] <= tolerance:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]


def header_columns(row: list[dict]) -> dict[str, float] | None:
    """The right edge of each return column in a header line such as
    'Qtr. 1 Year 3 Year 5 Year 10 Year 20 Year', or None if the line is not one."""
    texts = [w["text"] for w in row]
    if "Qtr." not in texts or "Year" not in texts:
        return None
    columns = {"qtr": row[texts.index("Qtr.")]["x1"]}
    for i, w in enumerate(row):
        if w["text"] == "Year" and i > 0 and row[i - 1]["text"].isdigit():
            columns[f"{row[i - 1]['text']}y"] = w["x1"]
    return columns


def _label(words: list[dict]) -> str:
    parts = []
    for w in words:
        t = w["text"]
        if re.fullmatch(r"\d", t):  # a footnote number on its own
            continue
        t = re.sub(r"(?<=[A-Za-z)])\d$", "", t)  # a footnote number stuck to the word
        parts.append(t)
    return " ".join(parts).strip()


def read_row(row: list[dict], columns: dict[str, float], slack: float = 12.0) -> dict:
    """One line of a returns table: its label, market value, weight and a
    return under each column. A value belongs to the column whose right
    edge is nearest its own, within `slack` points; columns left empty
    (a manager too young for a five-year return) stay NaN."""
    first = min(columns.values()) - slack
    out = {"label": "", "market_value": np.nan, "weight": np.nan, **{c: np.nan for c in columns}}
    label = []
    for w in row:
        t = w["text"]
        if _MONEY.match(t):
            out["market_value"] = money(t)
        elif _PCT.match(t) and w["x1"] >= first:
            column = min(columns, key=lambda c: abs(columns[c] - w["x1"]))
            if abs(columns[column] - w["x1"]) <= slack:
                out[column] = percent(t)
            else:
                raise ValueError(f"a value that sits under no column: {t!r} in {' '.join(x['text'] for x in row)!r}")
        elif _PCT.match(t) and not np.isnan(out["market_value"]):
            out["weight"] = percent(t)
        else:
            label.append(w)
    out["label"] = _label(label)
    return out


# ---------------------------------------------------------------------------
# The quarterly report

_ENDED = re.compile(r"Quarter Ended (\w+) (\d{1,2}), (\d{4})")


def quarter_of(text: str) -> pd.Timestamp | None:
    found = _ENDED.search(text)
    return pd.Timestamp(f"{found.group(1)} {found.group(2)} {found.group(3)}") if found else None


_ALLOCATION = re.compile(r"^(?P<cls>" + "|".join(CLASSES) + r")\s+\$(?P<mv>[\d,]+)\s+(?P<w>[\d.]+)%\s+(?P<wo>[\d.]+)%")
_TOTAL = re.compile(r"^Total Fund\s+\$(?P<mv>[\d,]+)")


def parse_allocation(text: str) -> tuple[pd.DataFrame, float]:
    """Page 4: each asset class's market value, its weight and its weight
    once the cash overlay is counted where it is invested, and the total."""
    rows, total = [], None
    for line in text.splitlines():
        line = line.strip()
        found = _ALLOCATION.match(line)
        if found:
            rows.append({"asset_class": found["cls"], "market_value": money(found["mv"]),
                         "weight": float(found["w"]) / 100, "weight_with_overlay": float(found["wo"]) / 100})
            continue
        found = _TOTAL.match(line)
        if found and total is None:
            total = money(found["mv"])
    if not rows or total is None:
        raise ValueError("no asset allocation table found")
    return pd.DataFrame(rows).set_index("asset_class"), total


# Which benchmark line on page 5 stands for each asset class. Real estate has
# two: its long-term objective of 8% a year over rolling ten years, which has
# no quarterly figure, and the NCREIF index lagged a quarter, which does.
TOTAL_LINES = {"Passive Benchmark": "passive", "Implementation Value Added Benchmark": "iva",
               "TUCS Public Fund >$1B Median": "tucs_public", "TUCS Public/Corporate Fund >$1B Median": "tucs_all"}


def parse_performance(words: list[dict]) -> pd.DataFrame:
    """Page 5: one row per asset class and per benchmark line, keyed by the
    asset class it belongs to ('Total Fund' for the fund and its benchmarks)
    and its role: 'fund' for the class itself, 'benchmark' for the line the
    class is measured against, and for the total fund 'passive', 'iva',
    'tucs_public' and 'tucs_all'."""
    columns, rows, owner = None, [], None
    for row in rows_of(words):
        found = header_columns(row)
        if found:
            columns = found
            continue
        if columns is None:
            continue
        values = read_row(row, columns)
        label = values.pop("label")
        if not any(not np.isnan(values[c]) for c in columns):
            continue  # a footnote or a heading
        if label == "Total Fund" or label in CLASSES or label == "Overlay":
            owner = label
            rows.append({"asset_class": label, "role": "fund", "label": label, **values})
        elif owner == "Total Fund" and label in TOTAL_LINES:
            rows.append({"asset_class": owner, "role": TOTAL_LINES[label], "label": label, **values})
        elif owner is not None:
            role = "objective" if label.startswith("8% Return") else "benchmark"
            rows.append({"asset_class": owner, "role": role, "label": label, **values})
    if columns is None or not rows:
        raise ValueError("no performance table found")
    out = pd.DataFrame(rows)
    for c in HORIZONS:
        if c not in out:
            out[c] = np.nan
    return out


_SECTIONS = {"Global Market": "Global", "Global Markets": "Global", "Non-U.S. Markets": "Non-U.S.", "U.S. Markets": "U.S."}
# State Street Global Advisors renamed itself State Street Investment Management in 2025.
MANAGER_NAMES = {"SSgA": "State Street", "SSIM": "State Street"}


def parse_managers(words: list[dict]) -> pd.DataFrame:
    """Page 6: each public equity manager's returns. Lines starting 'Total'
    are composites; the line right below a composite is its benchmark. A
    manager belongs to the composite above it (its group) and is measured
    against that composite's benchmark. Several benchmarks share the label
    'Custom Benchmark', so the group tells them apart."""
    columns, rows, section, group = None, [], None, None
    for row in rows_of(words):
        found = header_columns(row)
        if found:
            columns = found
            continue
        text = " ".join(w["text"] for w in row)
        name = next((s for s in _SECTIONS if re.match(re.escape(s) + r" \$", text)), None)
        if name:
            section, group = _SECTIONS[name], None
            continue
        if columns is None or section is None:
            continue
        values = read_row(row, columns)
        label = values.pop("label")
        values.pop("market_value"), values.pop("weight")
        if not any(not np.isnan(values[c]) for c in columns):
            continue
        if label.startswith("Total"):
            kind, group = "composite", label
        elif rows and rows[-1]["kind"] == "composite" and rows[-1]["label"] == group:
            kind = "benchmark"
        else:
            kind = "manager"
        rows.append({"section": section, "group": group, "kind": kind, "label": MANAGER_NAMES.get(label, label), **values})
    if not rows:
        raise ValueError("no manager returns found")
    out = pd.DataFrame(rows)
    names = out[out["kind"] == "benchmark"].set_index(["section", "group"])["label"]
    out["benchmark"] = [names.get((s, g)) for s, g in zip(out["section"], out["group"])]
    for c in MANAGER_HORIZONS:
        if c not in out:
            out[c] = np.nan
    return out


_MANAGER_VALUE = re.compile(r"^(?P<name>.+?)\s+\$(?P<mv>[\d,]+)\s+(?P<w>[\d.]+)%$")


def parse_manager_values(text: str) -> pd.DataFrame:
    """Page 7: each manager's market value and its share of its market."""
    rows, section, part = [], None, None
    for line in text.splitlines():
        line = line.strip()
        name = next((s for s in _SECTIONS if re.match(re.escape(s) + r" \$", line)), None)
        if name:
            section, part = _SECTIONS[name], None
            continue
        if line in ("Developed", "Emerging"):
            part = line
            continue
        found = _MANAGER_VALUE.match(line)
        if found and section:
            rows.append({"section": section, "part": part, "label": MANAGER_NAMES.get(found["name"], found["name"]),
                         "market_value": money(found["mv"]), "share": float(found["w"]) / 100})
    if not rows:
        raise ValueError("no manager market values found")
    return pd.DataFrame(rows)


def section_values(text: str) -> dict[str, float]:
    """The market value of each public equity market on page 7."""
    out = {}
    for line in text.splitlines():
        for s, key in _SECTIONS.items():
            found = re.match(re.escape(s) + r" \$([\d,]+)", line.strip())
            if found and key not in out:
                out[key] = money(found.group(1))
    return out


_UNFUNDED = re.compile(r"\$([\d.,]+)\s*(billion|million)", re.IGNORECASE)
_HEADINGS = {"Private Equity": "Private Equity", "Real Estate": "Real Estate", "Tangible Assets": "Tangible Assets",
             "Innovation": "Innovation", "Private Credit": "Private Credit"}


def parse_unfunded(text: str) -> dict[str, float]:
    """Unfunded commitments under each private market heading on pages 8 and
    9, in dollars. The line repeats some letters when it is set in bold
    ('UUnnffuunnddeedd'), so only the amount at its end is read."""
    out, heading = {}, None
    for line in text.splitlines():
        line = line.strip()
        found = re.match(r"^(" + "|".join(_HEADINGS) + r") \$[\d,]+$", line)
        if found:
            heading = _HEADINGS[found.group(1)]
            continue
        lowered = line.lower().replace("uunnffuunnddeedd", "unfunded")
        if "unfunded" in lowered and heading:
            amount = _UNFUNDED.search(line)
            if amount:
                scale = 1e9 if amount.group(2).lower() == "billion" else 1e6
                out[heading] = float(amount.group(1).replace(",", "")) * scale
                heading = None
    return out


@dataclasses.dataclass
class QuarterlyReport:
    quarter: pd.Timestamp
    total: float
    allocation: pd.DataFrame
    performance: pd.DataFrame
    managers: pd.DataFrame
    manager_values: pd.DataFrame
    sections: dict
    unfunded: dict


def _find(pages: list[tuple[str, list[dict]]], title: str) -> int:
    for i, (text, _) in enumerate(pages):
        if title in text:
            return i
    raise ValueError(f"no page titled {title!r}")


def check_report(rep: QuarterlyReport, tolerance: float = 10.0) -> list[str]:
    """What does not add up in one report: the asset classes against the
    total fund, the weights against 100%, the market values on page 5
    against page 4 (where cash is split into cash and the overlay), and the
    managers against the market they belong to."""
    problems = []
    alloc = rep.allocation
    if abs(alloc["market_value"].sum() - rep.total) > tolerance:
        problems.append(f"asset classes add up to {alloc['market_value'].sum():,.0f}, the total is {rep.total:,.0f}")
    for col in ("weight", "weight_with_overlay"):
        if abs(alloc[col].sum() - 1) > 0.0055:
            problems.append(f"{col} adds up to {alloc[col].sum():.3f}")
    perf = rep.performance
    funds = perf[perf["role"] == "fund"].set_index("asset_class")["market_value"]
    for cls, mv in alloc["market_value"].items():
        page5 = funds.get(cls, np.nan) + (funds.get("Overlay", 0.0) if cls == "Cash" else 0.0)
        if abs(page5 - mv) > tolerance:
            problems.append(f"{cls}: {mv:,.0f} on page 4, {page5:,.0f} on page 5")
    if abs(funds.get("Total Fund", np.nan) - rep.total) > tolerance:
        problems.append("the total fund differs between pages 4 and 5")
    # Each market also holds a little in accounts that are not managers
    # (about 0.1% of it), so its managers add up to a bit less than it.
    values = rep.manager_values
    for section, mv in rep.sections.items():
        part = values[values["section"] == section]["market_value"].sum()
        if part > mv + tolerance or part < 0.995 * mv:
            problems.append(f"{section} managers add up to {part:,.0f}, the market shows {mv:,.0f}")
    return problems


def parse_quarterly(path: pathlib.Path, quarter=None) -> QuarterlyReport:
    """The CTF pages of one quarterly report, checked as they are read."""
    path = pathlib.Path(path)
    pages = read_pages(path)
    i4 = next(i for i, (text, _) in enumerate(pages) if "Actual Asset Allocation" in text)
    text4 = pages[i4][0]
    as_of = quarter_of(text4) or quarter_of(pages[i4 + 1][0])
    if as_of is None:
        raise ValueError(f"{path.name}: no quarter end date on the allocation page")
    if quarter is not None and as_of != pd.Timestamp(quarter):
        raise ValueError(f"{path.name}: the report says {as_of:%Y-%m-%d}, the file name says {pd.Timestamp(quarter):%Y-%m-%d}")
    allocation, total = parse_allocation(text4)
    i5 = next(i for i, (text, _) in enumerate(pages) if re.search(r"CTF\W+Pe(r)?formance Quarter", text))
    performance = parse_performance(pages[i5][1])
    i6 = next(i for i, (text, _) in enumerate(pages) if "Public Equity Performance" in text)
    managers = parse_managers(pages[i6][1])
    text7 = pages[i6 + 1][0]
    unfunded = {}
    for text, _ in pages[i6 + 2:i6 + 4]:
        unfunded.update(parse_unfunded(text))
    rep = QuarterlyReport(as_of, total, allocation, performance, managers, parse_manager_values(text7),
                          section_values(text7), unfunded)
    problems = check_report(rep)
    if problems:
        raise ValueError(f"{path.name}: " + "; ".join(problems))
    return rep


# ---------------------------------------------------------------------------
# The monthly report of defined benefit plan market values

_MONTH = re.compile(r"^(JANUARY|FEBRUARY|MARCH|APRIL|MAY|JUNE|JULY|AUGUST|SEPTEMBER|OCTOBER|NOVEMBER|DECEMBER) (\d{4})$")
_PLAN = re.compile(r"^(?P<plan>.+?)\s+\$(?P<mv>[\d,]+)$")


def parse_monthly_text(pages: list[str]) -> pd.DataFrame:
    """One row per plan and month end, with each page's Total as plan
    'Total'. Each page must add up: its plans to its total."""
    rows = []
    for text in pages:
        month, plans, total = None, {}, None
        for line in text.splitlines():
            line = line.strip()
            found = _MONTH.match(line)
            if found:
                month = pd.Timestamp(f"{found.group(1).title()} {found.group(2)}") + pd.offsets.MonthEnd(0)
                continue
            found = _PLAN.match(line)
            if found and month is not None:
                if found["plan"] == "Total":
                    total = money(found["mv"])
                elif found["plan"] != "Program Market Value":
                    plans[found["plan"]] = money(found["mv"])
        if month is None:
            continue
        if total is None or abs(sum(plans.values()) - total) > len(plans):
            raise ValueError(f"the plans for {month:%B %Y} do not add up to the page's total")
        rows += [{"month": month, "plan": p, "market_value": v} for p, v in plans.items()]
        rows.append({"month": month, "plan": "Total", "market_value": total})
    return pd.DataFrame(rows)


def parse_monthly(path: pathlib.Path) -> pd.DataFrame:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        pages = [clean(p.extract_text() or "") for p in pdf.pages]
    if not any(_MONTH.match(line.strip()) for page in pages for line in page.splitlines()):
        raise ValueError(f"{path.name}: no month found; the file may be a scanned image")
    return parse_monthly_text(pages)


# ---------------------------------------------------------------------------
# The allocation policy

_EFFECTIVE = re.compile(r"Effective Date: (\d{1,2})/(\d{1,2})/(\d{2,4})")
_TARGET = re.compile(r"^(?P<cls>" + "|".join(CLASSES) + r")(?: Portfolio)?\s+(?P<t>[\d.]+)%\s")
_YEARS = re.compile(r"^Asset Class((?:\s+\d{4})+)")
_SCHEDULE = re.compile(r"^(?P<cls>" + "|".join(CLASSES) + r")((?:\s+[\d.]+%)+)")


def parse_policy_text(text: str) -> tuple[pd.Timestamp, pd.Series, pd.DataFrame]:
    """The policy's effective date, its long-term targets, and the
    calendar-year-end targets it sets on the way there."""
    found = _EFFECTIVE.search(text)
    if not found:
        raise ValueError("no effective date in the policy")
    month, day, year = (int(g) for g in found.groups())
    effective = pd.Timestamp(year=year + 2000 if year < 100 else year, month=month, day=day)
    targets, schedule, years = {}, {}, None
    for line in text.splitlines():
        line = line.strip()
        y = _YEARS.match(line)
        if y:
            years = [int(v) for v in y.group(1).split()]
            continue
        s = _SCHEDULE.match(line)
        if years and s:
            values = [float(v.rstrip("%")) / 100 for v in s.group(2).split()]
            if len(values) >= len(years):
                schedule[s["cls"]] = values[:len(years)]
                continue
        t = _TARGET.match(line)
        if t and years is None and t["cls"] not in targets:
            targets[t["cls"]] = float(t["t"]) / 100
    if abs(sum(targets.values()) - 1) > 1e-9:
        raise ValueError(f"the policy targets add up to {sum(targets.values()):.3f}")
    return effective, pd.Series(targets), pd.DataFrame(schedule, index=years) if years else pd.DataFrame()


def parse_policy(path: pathlib.Path):
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        text = "\n".join(clean(p.extract_text() or "") for p in pdf.pages)
    return parse_policy_text(text)

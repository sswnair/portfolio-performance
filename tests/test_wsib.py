import struct

import numpy as np
import pandas as pd
import pytest

from portfolio_performance import wsib

from conftest import words


def font_with_cmap() -> bytes:
    """A TrueType font cut down to its cmap table, built by hand. Three
    segments: 'a' and 'b' mapped by idDelta to glyphs 5 and 6, 'A' to 'C'
    mapped through glyphIdArray to glyphs 10, 20 and 30, and the 0xFFFF end
    segment. The second segment's idRangeOffset counts from its own entry,
    two bytes into the array, so it is 6 - 2 = 4."""
    seg = 3
    ends, starts = [0x62, 0x43, 0xFFFF], [0x61, 0x41, 0xFFFF]
    deltas, offsets = [5 - 0x61, 0, 1], [0, 4, 0]
    glyphs = [10, 20, 30]
    body = struct.pack(">HHHHHHH", 4, 0, 0, 2 * seg, 0, 0, 0)
    body += struct.pack(f">{seg}H", *ends) + b"\0\0" + struct.pack(f">{seg}H", *starts)
    body += struct.pack(f">{seg}h", *deltas) + struct.pack(f">{seg}H", *offsets) + struct.pack(">3H", *glyphs)
    body = body[:2] + struct.pack(">H", len(body)) + body[4:]
    cmap = struct.pack(">HH", 0, 1) + struct.pack(">HHL", 3, 1, 12) + body
    head = struct.pack(">LHHHH", 0x00010000, 1, 16, 0, 0) + struct.pack(">4sLLL", b"cmap", 0, 28, len(cmap))
    return head + cmap


def test_glyph_ids_from_a_format_4_cmap():
    # pdfminer reads the second segment's glyph ids two bytes too early, from
    # the idRangeOffset array itself; the right place is glyphIdArray.
    assert wsib.glyph_to_char(font_with_cmap()) == {5: "a", 6: "b", 10: "A", 20: "B", 30: "C"}


def test_a_page_header_gives_the_quarter():
    assert wsib.quarter_of("CTF • Performance Quarter Ended September 30, 2026") == pd.Timestamp("2026-09-30")
    assert wsib.quarter_of("no date here") is None


# Page 4 of the reports for September 30, 2026 and March 31, 2024, as pdfplumber reads them.
ALLOCATION_2026 = """Actual Asset Allocation
Asset Class Market Value by Asset Class With Overlay Market Value Changes
Fixed Income $30,073,377,947 15.3% 18.0%
Quarter
Tangible Assets $13,398,554,949 6.8% 6.8%
$1,752,899,255
Real Estate $34,314,458,635 17.5% 17.5%
Public Equity $56,832,003,641 29.0% 29.0% Fiscal Year
Private Equity $54,074,619,829 27.6% 27.6% $1,752,899,255
Innovation $2,136,303,034 1.1% 1.1%
Cash $5,420,584,662 2.8% 0.1%
Total Fund $196,249,902,697"""

ALLOCATION_2024 = """Fixed Income $24,337,940,214 14.7% 16.2%
Tangible Assets $12,356,873,137 7.5% 7.5% Quarter
Real Estate $32,090,977,776 19.4% 19.4% $4,029,016,787
Public Equity $44,177,877,885 26.8% 26.7%
Private Equity $47,898,262,032 29.0% 29.0% Fiscal Year
Innovation $1,911,333,160 1.2% 1.2% $9,409,006,576
Cash $2,316,522,124 1.4% 0.0%
Total Fund $165,089,786,327"""


def test_allocation_page():
    alloc, total = wsib.parse_allocation(ALLOCATION_2026)
    assert total == 196_249_902_697
    assert alloc.loc["Fixed Income"].tolist() == pytest.approx([30_073_377_947, 0.153, 0.180])
    assert alloc["market_value"].sum() == pytest.approx(total, abs=10)
    # The market value changes printed at the end of some lines are not weights.
    alloc, total = wsib.parse_allocation(ALLOCATION_2024)
    assert alloc.loc["Real Estate", "weight_with_overlay"] == pytest.approx(0.194)
    assert alloc.loc["Innovation", "market_value"] == 1_911_333_160


def performance(name):
    return wsib.parse_performance(words(name)).set_index(["asset_class", "role"])


def test_performance_page_2026():
    p = performance("qr093026_page5")
    assert p.loc[("Total Fund", "fund"), ["qtr", "1y", "3y", "5y", "10y", "20y"]].tolist() == pytest.approx(
        [0.0147, 0.0830, 0.0997, 0.0719, 0.0992, 0.0800])
    # The footnote number above 'Passive Benchmark' is not read as a value.
    assert p.loc[("Total Fund", "passive"), "qtr"] == pytest.approx(-0.0028)
    assert p.loc[("Total Fund", "iva"), "20y"] == pytest.approx(0.0808)
    # The TUCS medians have no 20-year figure, and the cell is empty.
    assert np.isnan(p.loc[("Total Fund", "tucs_public"), "20y"])
    assert p.loc[("Total Fund", "tucs_public"), "10y"] == pytest.approx(0.0898)
    assert p.loc[("Private Equity", "benchmark"), "qtr"] == pytest.approx(0.1584)
    # Real estate's 8% objective sits in the ten-year column only.
    obj = p.loc[("Real Estate", "objective")]
    assert obj["10y"] == pytest.approx(0.08) and np.isnan(obj["qtr"])
    assert p.loc[("Real Estate", "benchmark"), "label"] == "NCREIF (Lagged One Quarter)"
    assert p.loc[("Overlay", "fund"), "qtr"] == pytest.approx(-0.0013)
    assert p.loc[("Cash", "fund"), "market_value"] == 5_060_028_514


def test_performance_page_2024():
    # March 2024: footnote numbers stuck to the labels ('Benchmark2'),
    # N/A in empty cells, and no weight on the overlay line.
    p = performance("qr033124_page5")
    assert p.loc[("Total Fund", "passive"), "label"] == "Passive Benchmark"
    assert p.loc[("Total Fund", "passive"), "qtr"] == pytest.approx(0.0519)
    assert np.isnan(p.loc[("Total Fund", "iva"), "20y"])
    assert p.loc[("Overlay", "fund"), "qtr"] == pytest.approx(-0.0003)
    assert np.isnan(p.loc[("Overlay", "fund"), "weight"])
    assert p.loc[("Private Equity", "fund"), "weight"] == pytest.approx(0.290)


def test_performance_page_march_2026():
    # The footnote number sits on its own line between 'Passive Benchmark' and its values.
    p = performance("qr033126_page5")
    assert p.loc[("Total Fund", "passive"), "qtr"] == pytest.approx(-0.0187)
    assert p.loc[("Total Fund", "fund"), "qtr"] == pytest.approx(0.0036)


def test_manager_page():
    m = wsib.parse_managers(words("qr093026_page6"))
    state_street = m[m["label"] == "State Street"].iloc[0]
    # Three non-US lines are called 'Custom Benchmark'; the developed one is right below 'Total Developed'.
    assert state_street["group"] == "Total Developed"
    bench = m[(m["kind"] == "benchmark") & (m["group"] == "Total Developed")].iloc[0]
    assert bench["qtr"] == pytest.approx(0.0117)
    emerging = m[(m["group"] == "Total Emerging") & (m["kind"] == "manager")]
    assert list(emerging["label"]) == ["BlackRock Trust Company EM IMI", "Brandes Investment Partners", "GQG Partners",
                                       "LSV Asset Management"]
    # A manager too young for longer returns has blanks there.
    life = m[m["label"] == "Life Cycle Investment Partners"].iloc[0]
    assert life["qtr"] == pytest.approx(0.0496) and np.isnan(life["1y"])
    assert m[m["label"] == "BLS Capital"].iloc[0][["qtr", "1y", "3y"]].tolist() == pytest.approx([-0.0280, -0.0866, 0.0432])


MANAGER_VALUES = """CTF • Public Equity Quarter Ended September 30, 2026
Global Market $16,545,615,755
Arrowstreet Capital $7,258,563,467 43.9%
LSV Asset Management $3,056,416,684 18.5%
Non-U.S. Markets $14,960,466,605
Developed
SSIM $9,819,349,168 99.9%
Emerging
LSV Asset Management $1,768,557,824 34.5%
U.S. Markets $25,324,773,064
BlackRock Trust Company $25,324,773,033 100.0%
Transition Accounts for Public Equity $17,529,231"""


def test_manager_values():
    v = wsib.parse_manager_values(MANAGER_VALUES)
    lsv = v[v["label"] == "LSV Asset Management"]
    assert list(lsv["section"]) == ["Global", "Non-U.S."]
    assert pd.isna(lsv["part"].iloc[0]) and lsv["part"].iloc[1] == "Emerging"
    assert v.loc[v["label"] == "State Street", "market_value"].iloc[0] == 9_819_349_168
    assert wsib.section_values(MANAGER_VALUES) == {"Global": 16_545_615_755, "Non-U.S.": 14_960_466_605, "U.S.": 25_324_773_064}


def test_unfunded_commitments():
    # Pages 8 and 9 of the September 2026 report and page 8 of March 2024.
    text = """Innovation $2,136,303,034
Sector Distribution Industry Distribution
UUnnffuunnddeedd CCoommmmitimtmeenntst:s: $1.1 billion
Private Equity $54,074,619,829
Unfunded Commitments: $18.5 billion
Real Estate $34,314,458,635
Unfunded Commitments: $7.9 billion
Tangible Assets $13,398,554,949
Unfunded Commitments: $3.8 billion Minerals & Mining"""
    assert wsib.parse_unfunded(text) == {"Innovation": 1.1e9, "Private Equity": 18.5e9, "Real Estate": 7.9e9, "Tangible Assets": 3.8e9}
    assert wsib.parse_unfunded("Innovation $1,911,333,160\nUnfunded Commitments: $694.8 Million") == {"Innovation": 694.8e6}


# The November 2026 page of the monthly report, as pdfplumber reads it.
NOVEMBER_2026 = """Washington State Investment Board Monthly Defined Benefit Plan Market Values
NOVEMBER 2026
Program Market Value
Public Employees' Retirement System Plan 1 $9,010,610,417
Public Employees' Retirement System Plan 2/3 $82,408,784,973
Teachers' Retirement System Plan 1 $6,596,001,830
Teachers' Retirement System Plan 2/3 $42,506,659,783
Washington State Patrol Retirement System Plan 1 $1,706,457,286
Washington State Patrol Retirement System Plan 2 $407,206,606
Law Enforcement Officers' & Fire Fighters' Plan 1 $7,408,003,608
Law Enforcement Officers' & Fire Fighters' Plan 2 $26,177,148,012
School Employees' Retirement System Plan 2/3 $14,579,136,216
Public Safety Employees' Retirement System Plan 2 $2,410,622,444
Higher Education Retirement Plan $287,197,188
Target Date Funds $2,178,744,972
Total $195,676,573,335"""


def test_monthly_values():
    m = wsib.parse_monthly_text([NOVEMBER_2026])
    total = m[m["plan"] == "Total"].iloc[0]
    assert total["month"] == pd.Timestamp("2026-11-30") and total["market_value"] == 195_676_573_335
    assert len(m) == 13
    # Two digits swapped in one plan, as a misread would do, and the page no longer adds up.
    with pytest.raises(ValueError, match="do not add up"):
        wsib.parse_monthly_text([NOVEMBER_2026.replace("$2,178,744,972", "$2,178,744,927")])


POLICY = """Policy Number: 2.10.050 Effective Date: 12/18/25
Asset Class Target Policy Range Asset Class Range
Fixed Income 19% 15 - 23% ± 4%
Private Credit 3% 1 - 5% ± 2%*
Tangible Assets 9% 6- 12% ± 3%*
Real Estate 18% 15 - 21% ± 3%*
Public Equity 28% 23 - 33% ± 5%
Private Equity 23% 18 - 28% ± 5%**
Innovation Portfolio 0% 0 - 5% + 5%
Cash 0% 0 - 3% + 3%
Calendar Year-End Projected Targets Range
Asset Class 2026 2027 2028 2029
Fixed Income 18.5% 18.5% 19.0% 19.0% ± 4%
Private Credit 1.5% 2.0% 2.5% 3.0% ± 2%
Tangible Assets 7.0% 7.5% 8.0% 9.0% ± 3%
Real Estate 18.0% 18.0% 18.0% 18.0% ± 3%
Public Equity 28.0% 28.0% 28.0% 28.0% ± 5%
Private Equity 27.0% 26.0% 24.5% 23.0% ± 5%"""


def test_policy():
    effective, targets, schedule = wsib.parse_policy_text(POLICY)
    assert effective == pd.Timestamp("2025-12-18")
    assert targets["Private Equity"] == pytest.approx(0.23) and targets["Innovation"] == 0.0
    assert schedule.loc[2026, "Private Equity"] == pytest.approx(0.27)
    assert schedule.loc[2029, "Tangible Assets"] == pytest.approx(0.09)
    assert schedule.sum(axis=1).tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])


def test_a_report_that_does_not_add_up_is_caught():
    alloc, total = wsib.parse_allocation(ALLOCATION_2026)
    perf = wsib.parse_performance(words("qr093026_page5"))
    rep = wsib.QuarterlyReport(pd.Timestamp("2026-09-30"), total, alloc, perf, pd.DataFrame(), pd.DataFrame(columns=["section", "market_value"]),
                               {}, {})
    assert wsib.check_report(rep) == []
    alloc.loc["Real Estate", "market_value"] += 1_000_000
    assert any("asset classes add up" in p for p in wsib.check_report(rep))

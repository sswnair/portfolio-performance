import io

import numpy as np
import pandas as pd
import pytest

from portfolio_performance import data


# Lines as pdfplumber reads them from the WSIB report for September 30, 2025:
# the page heading, the column titles (garbled by overlapping text), the first
# strategy heading sharing its line with the tail of the titles, one fund from
# page 2, then the next page's heading and two funds from page 3.
SEPTEMBER_2025 = [
    "Washington State Investment Board",
    "Performance Summary By Strategy (Base)",
    "As of September 30, 2025",
    "Investment Name Initial I D n a v t e e stment Co C m ap m it it a t l e d P C a a ( i p A d i ) - t I a n l Unfunded Commitment",
    "Corporate Finance/Buyout - Large Contributions Unfunded - Local Adjusted Market Value Distributions",
    "Advent International GPE VII-B, L.P. 8/27/2012 400,000,000 384,020,122 16,000,020 32,117,988 663,657,497 695,775,485 1.8x 311,755,363 13.14%",
    "Hamilton Lane | 2-1",
    "Washington State Investment Board",
    "As of September 30, 2025",
    "Corporate Finance/Buyout - Mega",
    "TA XIV, L.P. 12/3/2021 525,000,000 524,120,644 90,562,500 539,654,195 89,683,144 629,337,339 1.2x 105,216,695 7.45%",
    "TA XV, L.P. 2/10/2025 750,000,000 180,000,000 570,000,000 163,661,638 - 163,661,638 0.9x (16,338,362) (13.29%)",
]


def test_wsib_lines_worked_example():
    as_of, rows = data.parse_wsib_lines(SEPTEMBER_2025)
    assert as_of == pd.Timestamp("2025-09-30")
    assert list(rows["fund"]) == ["Advent International GPE VII-B, L.P.", "TA XIV, L.P.", "TA XV, L.P."]
    assert list(rows["strategy"]) == ["Corporate Finance/Buyout - Large"] + ["Corporate Finance/Buyout - Mega"] * 2
    xv = rows.set_index("fund").loc["TA XV, L.P."]
    assert xv["distributed"] == 0.0
    assert xv["gain"] == -16_338_362
    assert xv["irr"] == pytest.approx(-0.1329)
    assert xv["initial_date"] == pd.Timestamp("2025-02-10")
    assert data.check_wsib_rows(rows).empty


def test_a_lost_closing_parenthesis_still_reads_as_negative():
    # Two rows of the December 2023 report come out of the PDF this way.
    lines = ["As of December 31, 2023", "Corporate Finance/Buyout - Mega",
             "KKR Asian Fund, L.P. 7/3/2007 400,000,000 516,069,908 682,717 (2,351,159 873,153,423 870,802,264 1.7x 354,732,356 13.57%",
             "Venture Capital",
             "Phoenix Partners, L.P. - WSIB Secondary 10/23/1990 923,036 923,036 - - 644,752 644,752 0.7x (278,284 (9.44%)"]
    _, rows = data.parse_wsib_lines(lines)
    assert list(rows["nav"]) == [-2_351_159, 0.0]
    assert list(rows["gain"]) == [354_732_356, -278_284]
    assert data.check_wsib_rows(rows).empty


def test_an_irr_above_100_percent_is_not_a_number():
    lines = ["As of December 31, 2025", "Corporate Finance/Buyout - Mega",
             "TPG Partners X, L.P. 10/6/2025 600,000,000 4,989,302 595,010,698 20,170,332 - 20,170,332 4.0x 15,181,030 > 100%"]
    _, rows = data.parse_wsib_lines(lines)
    assert np.isnan(rows.iloc[0]["irr"]) and rows.iloc[0]["nav"] == 20_170_332


def test_the_rows_must_add_up_to_the_report_total():
    # The total is the sum of the three funds above.
    total_line = "Total Portfolio $1,675,000,000 $1,088,140,766 $676,562,520 $735,433,821 $753,340,641 $1,488,774,462 1.4x $400,633,696 9.85%"
    total = data.wsib_total(SEPTEMBER_2025 + [total_line])
    assert list(total[list(data._TOTAL_COLUMNS)]) == [1_675_000_000, 1_088_140_766, 676_562_520, 735_433_821, 753_340_641, 1_488_774_462]
    assert total["irr"] == pytest.approx(0.0985)
    _, rows = data.parse_wsib_lines(SEPTEMBER_2025)
    assert data.check_wsib_total(rows, total) == []
    # Without TA XV every column is off except distributions, where it has none.
    assert data.check_wsib_total(rows.iloc[:2], total) == ["committed", "paid_in", "unfunded", "nav", "total_value"]


def test_a_misread_row_is_caught():
    lines = ["As of September 30, 2025", "Growth Equity",
             "TA XIV 5/14/2021 525,000,000 524,120,644 90,562,500 539,654,195 89,683,144 629,337,999 1.2x 105,216,695 7.45%"]
    _, rows = data.parse_wsib_lines(lines)
    assert len(data.check_wsib_rows(rows)) == 1


def test_wsib_numbers():
    assert data.wsib_number("1,234") == 1234.0
    assert data.wsib_number("(1,234)") == -1234.0
    assert data.wsib_number("-") == 0.0
    assert data.wsib_number("253,936,826.78") == pytest.approx(253936826.78)
    assert data.wsib_number("1.2x") == 1.2
    assert data.wsib_number("(0.60%)") == -0.60


def test_ecb_and_fred_files():
    ecb = "KEY,FREQ,TIME_PERIOD,OBS_VALUE\nEXR.D.USD.EUR.SP00.A,D,2025-01-02,1.0321\nEXR.D.USD.EUR.SP00.A,D,2025-01-03,1.0299\n"
    s = data.parse_ecb_csv(ecb)
    assert s.iloc[-1] == pytest.approx(1.0299)
    fred = "observation_date,TB3MS\n2025-01-01,4.21\n2025-02-01,.\n"
    f = data.parse_fred_csv(fred)
    assert len(f) == 1 and f.iloc[0] == pytest.approx(4.21)
    with pytest.raises(ValueError):
        data.parse_ecb_csv("a,b\n1,2\n")


def test_monthly_returns_from_adjusted_closes():
    prices = pd.Series([100.0, 101.0, 103.0, 99.0, 110.0],
                       index=pd.to_datetime(["2024-12-30", "2024-12-31", "2025-01-15", "2025-01-31", "2025-02-28"]))
    r = data.monthly_total_returns({"X": prices})
    assert list(r["X"]) == pytest.approx([99 / 101 - 1, 110 / 99 - 1])


def test_the_month_under_way_is_left_out():
    # Prices downloaded on Friday, October 23, 2026, cover September in full but not October.
    assert data.last_complete_month("2026-10-23") == pd.Timestamp("2026-09-30")
    assert data.last_complete_month("2026-10-30") == pd.Timestamp("2026-10-31")  # the last weekday of October
    assert data.last_complete_month("2026-09-30") == pd.Timestamp("2026-09-30")
    prices = pd.Series([100.0, 101.0, 102.0, 103.0], index=pd.to_datetime(["2026-08-31", "2026-09-30", "2026-10-15", "2026-10-23"]))
    r = data.monthly_total_returns({"X": prices})
    assert list(r.index) == [pd.Timestamp("2026-09-30")]


def test_price_files_and_monthly_averages():
    text = "Date,Close,Adj Close\n2025-01-02,10.0,9.5\n2025-01-03,10.2,9.7\n"
    s = data.parse_price_csv(io.StringIO(text))
    assert list(s) == [9.5, 9.7]
    daily = pd.Series([1.0, 3.0], index=pd.to_datetime(["2025-01-01", "2025-01-16"]))
    # January: 15 days at 1 and 16 days at 3, an average of 2.032.
    assert data.monthly_average(daily).iloc[0] == pytest.approx((15 * 1 + 16 * 3) / 31)


def test_expense_ratios_have_sources():
    frame = pd.read_csv(data.REFERENCE_DIR / "expense_ratios.csv")
    assert set(frame["ticker"]) == {"AGTHX", "AEPGX", "PTTRX"}
    assert frame["source"].str.len().min() > 20
    assert (frame["expense_ratio"].between(0, 0.02)).all()


def test_oregon_lines_worked_example():
    # Lines as pdfplumber reads them from Oregon's report as of March 31, 2026
    # ($ in millions). The fund rows are real; the total is theirs added up.
    lines = [
        "Oregon Public Employees Retirement Fund",
        "Private Equity Portfolio",
        "As of March 31, 2026",
        "($ in millions)",
        "Vintage Capital Total Capital Total Capital Fair Market Total Value",
        "Partnership IRR1",
        "Year Commitment Contributed Distributed Value Multiple 1",
        "2000 2000 Riverside Capital Appreciation Fund $50.0 $45.7 $80.4 $0.0 1.76x 19.1%",
        "* 2006 Affinity Asia Pacific Fund III $100.0 $95.8 $133.5 $0.0 1.39x 8.7%",
        "2001 BDCM Opportunity Fund $50.0 $115.2 $167.8 ($3.3) 1.43x 19.8%",
        "2025 Advent Global Technology III $100.0 $0.0 $0.0 $0.0 n.m.",
        "2023 Alpine Investors IX $200.0 $85.4 $0.3 $90.7 1.07x n.m.",
        "2021 Arsenal Capital Partners Growth $50.0 $30.2 $9.0 $10.8 0.66x -22.9%",
        "Total $550.0 $372.3 $391.0 $98.2 1.31x 12.0%",
        "* Fund sold in the secondary market; performance for a fund sold in the secondary market is not representative",
    ]
    as_of, rows = data.parse_oregon_lines(lines)
    assert as_of == pd.Timestamp("2026-03-31")
    assert len(rows) == 6
    assert list(rows["sold"]) == [False, True, False, False, False, False]
    first = rows.iloc[0]
    assert (first["vintage"], first["fund"], first["tvpi"]) == (2000, "2000 Riverside Capital Appreciation Fund", 1.76)
    assert first["irr"] == pytest.approx(0.191)
    assert rows.iloc[2]["value"] == -3.3
    assert np.isnan(rows.iloc[3]["tvpi"]) and np.isnan(rows.iloc[3]["irr"])
    assert rows.iloc[4]["tvpi"] == 1.07 and np.isnan(rows.iloc[4]["irr"])
    assert rows.iloc[5]["irr"] == pytest.approx(-0.229)
    # 50 + 100 + 50 + 100 + 200 + 50 = 550.0 committed; values 0 + 0 - 3.3 + 0 + 90.7 + 10.8 = 98.2.
    total = data.oregon_total(lines)
    assert list(total) == [550.0, 372.3, 391.0, 98.2]
    assert data.check_oregon_total(rows, total) == []
    assert data.check_oregon_total(rows.iloc[1:], total) == ["commitment", "contributed", "distributed"]


def test_oregon_money():
    assert data.oregon_money("$1,579.1") == 1579.1
    assert data.oregon_money("($3.5)") == -3.5
    assert data.oregon_money("$ 0.0") == 0.0


def test_a_line_with_amounts_that_is_not_a_fund_row_stops_the_parse():
    lines = ["As of September 30, 2025", "Growth Equity",
             "TA XIV 525,000,000 524,120,644 90,562,500 539,654,195 89,683,144 629,337,339 1.2x 105,216,695 7.45%"]
    with pytest.raises(ValueError, match="could not be read"):
        data.parse_wsib_lines(lines)

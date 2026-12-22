# Formulas and conventions

Every formula the code uses, with its conventions and where it comes from. Returns are simple decimal returns unless a line says otherwise. External cash flows are positive into a portfolio and negative out of it; in an IRR they are signed from the investor's side, money paid in negative.

## 1. Reading WSIB's reports

| Page of the quarterly report | What is read | Check |
|---|---|---|
| 4 | Market value of each asset class, its weight, and its weight with the cash overlay counted where it is invested | Classes add up to the total fund within $10; weights to 100% within half a point |
| 5 | Return of the fund, each class and each benchmark over the quarter and 1, 3, 5, 10 and 20 years | Class market values match page 4, with cash split into cash and the overlay |
| 6 | Return of each public equity manager and of each market's composite and benchmark | Each manager sits under one composite, whose benchmark line follows it |
| 7 | Market value of each manager | Managers add up to between 99.5% and 100% of their market; the rest sits in accounts that are not managers |
| 8 and 9 | Unfunded commitments of private equity, real estate, tangible assets and innovation | |

Values in columns are placed by position: a figure belongs to the column whose right edge is nearest its own, within 12 points. Words that sit two or three points above a line, the footnote numbers, join that line and are dropped from its label.

**Fonts without a Unicode map.** In three of the 2025 reports the fonts carry an empty ToUnicode map, so the text reads as glyph numbers, "(cid:N)". The fonts are embedded TrueType with Identity encoding, so N is the glyph id. The parser reads the font's own Unicode cmap (platform 3, encoding 1, format 4) and inverts it. In a format 4 segment with an idRangeOffset, the glyph id of character c sits at the address of that segment's idRangeOffset entry plus the offset plus 2(c - start); pdfminer counts from the start of the array instead, which shifts the text.

**Monthly values.** Each page of the monthly report must add up: its plans to its total, within a dollar a plan. A month whose every plan repeats the month before to the dollar, and a quarter end whose total differs from the quarterly report's by more than $10, are left out of the checks on the estimate.

## 2. Linking quarters

Four quarterly returns linked, prod(1 + r_q) - 1, against the one-year return of the same report. The quarterly figures have two decimals, so the two may differ by rounding only.

## 3. Where the excess return came from

Each quarter q, weights w_i from the report at the end of the quarter before, targets t_i in force on the quarter's first day, class returns r_i and benchmark returns b_i from the report for q:

| Effect | Formula |
|---|---|
| Policy mix | IVA - passive |
| Weights away from target (allocation) | sum (w_i - t_i)(b_i - B), B = sum t_i b_i |
| Returns within each class (selection with interaction) | sum t_i (r_i - b_i) + sum (w_i - t_i)(r_i - b_i) = sum w_i (r_i - b_i) |
| Cash overlay | the overlay's line on page 5, its gain or loss as a share of the fund |
| Other | fund - sum w_i r_i - overlay - (IVA - B) |

The five add up to fund - passive exactly. "Other" holds flows within the quarter, compounding within it, and the gap between B and the IVA benchmark WSIB computes month by month.

Asset classes: fixed income, tangible assets, real estate, public equity, private equity, innovation and cash, each with the benchmark on page 5 (real estate's quarterly benchmark is the NCREIF index lagged a quarter; its 8% objective has no quarterly figure). Private credit has targets from 2026 and no money or benchmark in the reports yet; the policy has fixed income make up for it, so its target is added to fixed income's.

**Targets.** The April 2022 policy set year-end targets for 2022 to 2025 (FY2022 annual report, page 49). The December 18, 2025 policy sets them for 2026 to 2029. A policy's first year takes effect when the board adopts it; each later year's targets take effect on January 1, which is the policy's own rule. Rebuilt with these targets and the class benchmarks, B lands within a few hundredths of a point of WSIB's IVA benchmark in every quarter.

**Brinson-Fachler and Carino linking.** As above, per class. Over several quarters each effect is linked with Carino's factors, k_t = [ln(1 + Rp_t) - ln(1 + Rb_t)] / (Rp_t - Rb_t), or 1 / (1 + Rp_t) when the two are equal, and K the same for the whole window: linked effect = sum (k_t / K) effect_t. Here Rp is the fund and Rb the passive benchmark, so the linked effects add up exactly to the fund's cumulative return less the passive benchmark's.

Sources: Brinson and Fachler (1985); Carino (1999); Bacon, Practical Portfolio Performance Measurement and Attribution (2008).

## 4. The public equity managers

From quarterly returns, n quarters, 4 a year:

| Measure | Formula |
|---|---|
| Return a year | prod(1 + r)^(4 / n) - 1 |
| Excess a year | return a year less the benchmark's |
| Hit rate | share of quarters with r > b |
| Tracking error | standard deviation of (r - b) * 2, from eight quarters |
| Information ratio | mean(r - b) * 4 / tracking error, from eight quarters |

A manager is measured against the benchmark of the composite it sits under: MSCI ACWI IMI for the global managers, the developed and emerging markets benchmarks for the non-US managers, MSCI US IMI for the US mandate. GQG and LSV run a global and an emerging markets mandate each, which count as two managers.

## 5. The daily estimate

value(t) = sum_i exposure_i * g_i(t)

- exposure_i = market value of class i at the last quarter end + (weight with overlay - weight) * fund value, from page 4. Cash gives up what the other classes gain, so the exposures add up to the fund.
- g_i(t) = prod(1 + daily total return) of the class's index fund from the quarter end to day t: ACWI for public equity, IUSB (Bloomberg US Universal) for fixed income, BIL for cash. g_i = 1 for private equity, real estate, tangible assets and innovation.

`nowcast.proxy_check` sets each index fund's quarterly return against the benchmark WSIB reports for its class, quarter by quarter; the review shows the average difference and its spread.

**Back-test on quarters.** From the report at the end of quarter q - 1, estimate = sum_i exposure_i (g_i(q) - 1) / fund value. Against the reported return, split into the public part, sum over public equity, fixed income and cash of w_i r_i plus the overlay, and the private part, sum over the private classes of w_i r_i.

**Check on months.** WSIB's month-end total against the estimate for the same day, from the latest quarterly report before the month: estimate / total - 1. WSIB's total also counts benefit payments less contributions.

## 6. Private equity's share of the fund

- June 30, 2022 and 2023: private equity / the CTF's fiduciary net investment position, from the audited statements in the annual reports.
- June 30, 2021: the June 2022 value less the change the FY2022 report states ("approximately $346.8 million higher than the previous fiscal year"), over the June 2021 position in the same report.
- Quarterly: page 4 of each quarterly report.
- Weight with no money moving over a fiscal year: w_start (1 + r_PE) / (1 + r_fund), with WSIB's returns for the year (private markets for the year to March, as WSIB reports them).
- Range: the target plus or minus five points, as both policies set it.

## 6. Private equity against public markets

From each WSIB report: commitment, paid-in capital (PIC), unfunded commitment, NAV, cumulative distributions (D), and the reported IRR and multiple.

- Contribution in a quarter = PIC_t - PIC_t-1; distribution = D_t - D_t-1; both dated at the quarter end.
- A fund in the first report starts from its NAV that quarter. A fund that first appears later brings its paid-in capital and distributions to date as flows in that quarter. A fund that drops out of the reports is taken as wound up at its last NAV in the next quarter.
- One name per fund. Names that differ only in punctuation, spacing or case are the same fund. Between two reports in a row, a fund that disappears and one that appears with the same initial investment date and strategy, a commitment within 1% and paid-in capital within 10% of the commitment are one fund under a new name.
- Checks on each report: its as-of date matches the file name, every row has total value = NAV + distributions and gain = total value - PIC (to $2), and the rows add up to the report's Total Portfolio line (to a dollar a row, the rounding of the figures).
- TVPI = (D + NAV) / PIC, DPI = D / PIC, RVPI = NAV / PIC.
- IRR over a window: the NAV at the start counts as money paid in, then the flows, then the NAV at the end.

**Public market equivalents**, index level I_t (MSCI ACWI through the iShares ETF, total return), end date T:

| Measure | Formula | Reads as |
|---|---|---|
| Kaplan-Schoar PME | (sum D_t I_T/I_t + NAV_T) / (sum C_t I_T/I_t) | above 1: private equity beat the index |
| Direct alpha | IRR of (D_t - C_t) I_T/I_t, with NAV_T at T | the annual return over and above the index |
| Long-Nickels | IRR of (-C_t, D_t) with final value sum (C_t - D_t) I_T/I_t | what the same flows earned in the index; fails if that value is negative |
| PME+ | IRR of (-C_t, lambda D_t, NAV_T), lambda = (sum C_t I_T/I_t - NAV_T) / sum D_t I_T/I_t | the same, scaled so the index ends at the fund's NAV |

**Program and fund returns.** Quarterly Modified Dietz with flows in the middle of the quarter: (NAV_t - NAV_t-1 - net flow) / (NAV_t-1 + net flow / 2). Strategy composites weight each fund by that denominator, and a fund counts in a quarter only when the denominator is at least $10 million, the composites' minimum size.

**Dimson beta.** OLS of the program's quarterly return on the index's return this quarter and last quarter; the summed beta is the sum of the two slopes. Private equity marks lag public prices, so the beta on this quarter alone understates the link. Source: Dimson (1979).

**J-curve.** Reported since-inception IRR against fund age (report date less first investment date), in half-year steps, across every fund in every report: median and quartiles.

**Peer quartiles.** For each vintage year, the 25th, 50th and 75th percentiles of the peer funds' net IRR and TVPI, from Oregon's report for the same quarter as the latest WSIB report. A fund in the top quartile has an IRR at or above the 75th percentile. Peers Oregon sold in the secondary market are left out, because their figures stop at the sale. Vintages younger than three years are not ranked, nor are vintages with fewer than five peers, and vintages before 2000 share one row. Oregon's rows are checked against its Total line, to $0.05 million a row.

Sources: Kaplan and Schoar (2005); Long and Nickels (1996); Rouvinez (2003); Gredil, Griffiths and Stucke (2014).

## 7. Pacing

Takahashi-Alexander, one commitment CC, year t:

- C_t = RC_t (CC - PIC_t), with RC_1 for the first year and RC_2 for every year after
- D_t = RD_t NAV_t-1 (1 + G), RD_t = min(max(Y, (t / L)^B), 1)
- NAV_t = NAV_t-1 (1 + G) + C_t - D_t

RC_1, RC_2, B, G and L are fitted by least squares to the median called share of commitment, DPI and RVPI in each of the first 20 years of fund life, across every WSIB fund in every report, with Y = 0.

**The year ahead.** For each fund in a report, in year of life t = floor(age) + 1 (a fund with no investment date yet is in year 1): calls = RC_t * unfunded commitment, distributions = RD_t * NAV * (1 + G). Summed over the funds.

**The test.** Fitted only on the reports up to a year before the latest, the model's year ahead for the funds in that report against what the reports show they called and paid out over the next four quarters: the increase in each fund's paid-in capital and in its distributions.

Source: Takahashi and Alexander (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management 28(2).

## 8. Returns (GIPS 2020)

| Measure | Formula | Where |
|---|---|---|
| Daily time-weighted return, flows at the end of the day | r_t = (V_t - F_t) / V_t-1 - 1 | `returns.daily_twr` |
| Daily time-weighted return, flows at the start of the day | r_t = V_t / (V_t-1 + F_t) - 1 | `returns.daily_twr` |
| Modified Dietz | R = (V1 - V0 - sum F_i) / (V0 + sum w_i F_i), w_i = days left after F_i / days in the period | `returns.modified_dietz` |
| Linking | prod(1 + r_t) - 1 | `returns.link` |
| Annualizing | (1 + R)^(1 / years) - 1, refused for less than a year | `returns.annualize` |
| Money-weighted return | r with sum CF_i / (1 + r)^(days_i / 365) = 0 | `returns.irr` |
| Gross of fees | net + fees / starting value | `returns.gross_from_net` |
| Composite return | sum w_i r_i / sum w_i, w_i = beginning value plus weighted flows | `returns.composite_return` |
| Dispersion | asset-weighted: sqrt(sum w_i (r_i - R_c)^2); equal-weighted: sample standard deviation | `returns.dispersion` |

GIPS 2020 requires a valuation at every large external cash flow for a true time-weighted return, does not allow returns for less than a year to be annualized, and does not require dispersion for a composite with fewer than six portfolios. The tests check, on an example worked by hand, that a fund dealing at its NAV per share earns, by the daily time-weighted return, exactly the change in its NAV per share, and that Modified Dietz misses when large flows meet large moves. The review uses the linking, annualizing, IRR, composite and dispersion functions; WSIB's own reports give the CTF's time-weighted returns.

Source: CFA Institute, Global Investment Performance Standards for Firms, 2020 edition, and its guidance statement on calculation methodology.


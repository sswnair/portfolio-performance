# Formulas and conventions

Every formula the code uses, with its conventions and where it comes from. Returns are simple decimal returns unless a line says otherwise. External cash flows are positive into a portfolio and negative out of it; in an IRR they are signed from the investor's side, money paid in negative.

## 1. Returns engine (GIPS 2020)

| Measure | Formula | Where |
|---|---|---|
| Daily time-weighted return, flows at the end of the day | r_t = (V_t - F_t) / V_t-1 - 1 | `returns.daily_twr` |
| Daily time-weighted return, flows at the start of the day | r_t = V_t / (V_t-1 + F_t) - 1 | `returns.daily_twr` |
| Modified Dietz | R = (V1 - V0 - sum F_i) / (V0 + sum w_i F_i), w_i = days left after F_i / days in the period | `returns.modified_dietz` |
| Linking | prod(1 + r_t) - 1 | `returns.link` |
| Annualizing | (1 + R)^(1 / years) - 1, refused for less than a year | `returns.annualize` |
| Money-weighted return | r with sum CF_i / (1 + r)^(days_i / 365) = 0 | `returns.irr` |
| Gross of fees | net + fees / starting value; for a mutual fund, net + expense ratio * days / 365 | `returns.gross_from_net`, `totalfund.build` |
| Composite return | sum w_i r_i / sum w_i, w_i = beginning value plus weighted flows | `returns.composite_return` |
| Dispersion | asset-weighted: sqrt(sum w_i (r_i - R_c)^2); equal-weighted: sample standard deviation | `returns.dispersion` |

GIPS 2020 requires a valuation at every large external cash flow for a true time-weighted return, does not allow returns for less than a year to be annualized, and does not require dispersion for a composite with fewer than six portfolios. The tests check that a fund dealing at its NAV per share earns, by the daily time-weighted return, exactly the change in its NAV per share, and that Modified Dietz misses when large flows meet large moves.

Source: CFA Institute, Global Investment Performance Standards for Firms, 2020 edition, and its guidance statement on calculation methodology.

## 2. The total fund

Quarterly. Each sleeve's dollar return for the quarter compounds its three monthly returns, which come from month-end adjusted closes.

Euro return of a sleeve with a share h hedged by a three-month forward struck at the start of the quarter, at covered interest parity:

R = (1 + r)(1 + e) - 1 + h [(1 + c_b) / (1 + c_l) - (1 + e)]

- r the dollar return, e the change in the euro value of a dollar = S_start / S_end - 1 with S in dollars per euro (ECB reference rate)
- c_l = 3-month Treasury bill rate in force at the start of the quarter * days / 360
- c_b = ECB deposit facility rate in force at the start of the quarter * days / 360

Fund return = sum w_i R_i with weights at the start of the quarter. Flows fall at quarter ends and are split in proportion to the sleeves, so they never change the weights and the return is time-weighted. At a quarter end the fund goes back to policy only when a weight is more than five points from it. The policy benchmark goes back to policy every quarter.

## 3. Attribution

**Brinson-Fachler**, one period, segment i, benchmark return R_b = sum wb_i rb_i:

| Effect | Formula |
|---|---|
| Allocation | (wp_i - wb_i)(rb_i - R_b) |
| Selection | wb_i (rp_i - rb_i) |
| Interaction | (wp_i - wb_i)(rp_i - rb_i) |

Brinson-Hood-Beebower uses rb_i instead of rb_i - R_b in allocation. The totals are the same, but by segment BHB rewards overweighting any segment with a positive return, while Brinson-Fachler rewards overweighting segments that beat the whole benchmark.

**Karnosky-Singer**, for a euro investor in dollar assets. The return of dollar cash over euro cash is f = (1 + e)(1 + c_l) / (1 + c_b) - 1. Allocation is measured on returns over local cash, x_i = r_i - c_l:

| Effect | Formula |
|---|---|
| Allocation | (wp_i - wb_i)(xb_i - X_b), X_b = sum wb_i xb_i |
| Selection | wb_i (rp_i - rb_i) |
| Interaction | (wp_i - wb_i)(rp_i - rb_i) |
| Currency | [wp_i (1 - hp_i) - wb_i (1 - hb_i)] f |
| Cross terms | exact excess return - the four above |

The cross terms are products of returns and currency moves (r e) that an arithmetic split leaves over.

**Carino linking.** k_t = [ln(1 + Rp_t) - ln(1 + Rb_t)] / (Rp_t - Rb_t), or 1 / (1 + Rp_t) when the two are equal, and K the same for the whole window. Linked effect = sum (k_t / K) effect_t. The linked effects add up exactly to the cumulative return less the cumulative benchmark return. The same linking splits the euro return less the dollar return into the dollar's moves on unhedged sleeves, sum w_i (1 - h_i)(1 + r_i) e, and the hedges, sum w_i h_i [r_i e + (1 + c_b) / (1 + c_l) - 1].

**Effects a year.** Over a window of n years longer than one, the linked effects are scaled in proportion so they add up to the excess return a year in the performance table:

effect a year = linked effect * [(1 + Rp)^(1/n) - (1 + Rb)^(1/n)] / (Rp - Rb), with Rp and Rb cumulative over the window.

The quarter, the year to date and the last four quarters are not scaled.

Sources: Brinson and Fachler (1985); Brinson, Hood and Beebower (1986); Karnosky and Singer (1994); Carino (1999); Bacon, Practical Portfolio Performance Measurement and Attribution (2008).

## 4. Risk measures

From periodic returns, n periods, p periods a year (12 for the managers, 4 for the total fund):

| Measure | Formula |
|---|---|
| Annual return | prod(1 + r)^(p / n) - 1 |
| Volatility | sample standard deviation * sqrt(p) |
| Tracking error | standard deviation of (r - b) * sqrt(p) |
| Information ratio | mean(r - b) * p / tracking error |
| Sharpe ratio | mean(r - rf) * p / (standard deviation of (r - rf) * sqrt(p)) |
| Sortino ratio | mean(r - rf) * p / (sqrt(mean(min(r - rf, 0)^2)) * sqrt(p)) |
| Beta | cov(r, b) / var(b) |
| Maximum drawdown | largest fall from a previous peak in the growth of 1 |
| Up capture | [prod(1 + r) over b > 0]^(1 / n_up) - 1, over the same for b |
| Down capture | the same over b < 0 |
| Alpha and t-statistic | intercept of OLS of r - rf on b - rf, times p; t = intercept / its standard error |

The risk-free rate is the 3-month Treasury bill rate for dollar returns and the ECB deposit facility rate for euro returns.

**Returns-based style analysis.** Weights w on style index returns S that minimize Var(r - S w) with w >= 0 and sum w = 1; R^2 = 1 - Var(r - S w) / Var(r). Source: Sharpe (1992).

## 5. Private equity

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

## 6. Pacing

Takahashi-Alexander, one commitment CC, year t:

- C_t = RC_t (CC - PIC_t), with RC_1 for the first year and RC_2 for every year after
- D_t = RD_t NAV_t-1 (1 + G), RD_t = min(max(Y, (t / L)^B), 1)
- NAV_t = NAV_t-1 (1 + G) + C_t - D_t

RC_1, RC_2, B, G and L are fitted by least squares to the median called share of commitment, DPI and RVPI in each of the first 20 years of fund life, across every WSIB fund in every report, with Y = 0.

The pension commits the same share k of its total assets at the start of every year. Public assets earn 6% a year, pay the contributions and receive the distributions. k is solved so that private equity sits at 15% of the fund after 30 years, when the program has settled. The shock takes 30% off public assets and the summed Dimson beta times 30% off private equity NAV at the end of the year the program first comes within half a point of its target. Two variants: no new commitments for the two years after the shock, and private equity marked down 15%, half the public fall.

Source: Takahashi and Alexander (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management 28(2).

# Total Portfolio Performance and Attribution

[![tests](https://github.com/sswnair/portfolio-performance/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/portfolio-performance/actions/workflows/tests.yml)

How a pension portfolio performed across public and private markets, what drove it, and what to do next. A quarterly review built on public data and the GIPS 2020 rules, ending in answers to five questions:

1. Did the total fund beat its policy benchmark, and how much came from asset allocation versus manager selection?
2. Did the active managers add value after fees?
3. How much did currency add or cost a euro investor?
4. Did the private equity program beat public markets once the timing of cash flows is taken into account, and which strategies and vintages drove it?
5. Is the private markets allocation on track for its target, and what would a 30% fall in public markets do to it?

## What it does

**Returns engine.** Daily time-weighted returns, Modified Dietz, geometric linking, annualizing (never for less than a year), money-weighted returns, gross and net of fees, and composites with asset-weighted dispersion, following GIPS 2020. The tests check it against a fund that deals at its NAV per share: the time-weighted return from its values and cash flows has to equal the change in its NAV per share.

**Public markets.** A euro pension fund invests through three real US mutual funds against a policy benchmark: The Growth Fund of America against the S&P 500 (40%), EUPAC Fund against the MSCI ACWI ex USA (25%) and PIMCO Total Return against US aggregate bonds (35%, hedged to euros). Each quarter the excess return is split by Brinson-Fachler into allocation, selection and interaction, with currency separated the Karnosky-Singer way using ECB exchange rates, and the quarters are linked with Carino's method so they add up to each year and to the whole period. The managers are measured on tracking error, information ratio, Sharpe, Sortino, drawdown, beta, up and down capture, alpha and a returns-based style analysis.

**Private markets.** The Washington State Investment Board's quarterly fund-by-fund private equity reports, stacked into one table. Every report is checked as it is read: each fund's figures have to agree with each other, and the funds have to add up to the report's own total. Funds that change their names between reports are matched up, so a renamed fund is not read as one fund wound up and another started. The changes from quarter to quarter give each fund's cash flows. From them: IRR, TVPI, DPI and RVPI, IRRs over one and three years, J-curves, strategy composites, and comparisons with public markets by the Kaplan-Schoar PME, Long-Nickels, PME+ and direct alpha. Funds are ranked by vintage against Oregon's private equity funds, leaving out the ones Oregon sold in the secondary market.

**Pacing.** A Takahashi-Alexander model of capital calls, distributions and NAV, fitted to the WSIB funds, and a commitment plan that takes the pension to a 15% private equity allocation. Then a 30% fall in public markets shows the denominator effect, with and without a pause in new commitments.

**The quarterly review.** One self-contained HTML report: performance for the quarter, year to date, 1, 3 and 5 years and since inception; the attribution waterfall and the currency breakdown; the managers; the private markets dashboard; the pacing chart; a short answer to each question; and the method and its limits. CSV files of every table sit next to it.

## Quick start

```bash
git clone https://github.com/sswnair/portfolio-performance.git
cd portfolio-performance
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

portfolio-performance run --sample
```

The run writes `output/report.html` and a CSV file of every table. `--sample` reads `data/sample` and needs no network. To download everything again from the sources and run on it:

```bash
portfolio-performance download
portfolio-performance run
```

Raw files are cached in `data/cache/`, and `run` reads only the cache. Reading the 14 PDF reports takes about a minute. `python scripts/make_sample.py` rebuilds `data/sample` from the cache.

## What the review shows

The sample is real data: monthly returns for the three funds, their indices and the style index funds from February 2006 to September 2026, the ECB's exchange rates and deposit rate, the US Treasury bill rate, the 13 WSIB private equity reports still online (March 2023 to March 2026) and Oregon's private equity report for March 2026. The review runs to September 30, 2026.

- Over the last year the fund returned 10.2% in euros against 12.2% for its policy benchmark. Manager selection explains the gap, -2.4 points against +0.3 from asset allocation.
- Since March 2006 it returned 7.6% a year against 6.7%. Manager selection gave +0.92 points a year; allocation, currency and cross terms together came to almost nothing.
- PIMCO Total Return is the only manager whose alpha is unlikely to be luck: +1.0% a year after fees, with a t-statistic of 2.36. EUPAC Fund beat its index by 1.2 points a year, but with a t-statistic of 1.41. The Growth Fund of America trailed the S&P 500 by 0.1 point a year.
- Currency cost 0.20 points a year: 7.60% a year in euros against 7.80% for the same holdings in dollars. The dollar's moves on the unhedged equities added 0.18 a year, and hedging the bonds cost 0.38 a year, mostly the gap between dollar and euro interest rates.
- WSIB's private equity earned an IRR of 8.6% from March 2023 to March 2026. The same cash flows in the MSCI ACWI would have earned 17.1%: a Kaplan-Schoar PME of 0.85 and direct alpha of -7.2% a year. The program's since-inception IRR slipped from 13.4% to 13.1%.
- Against Oregon's funds of the same vintage, half of WSIB's 288 ranked funds sit in the top half by IRR: 35% of those from the 2000s, 58% of those from the 2010s and 60% of those from 2020 to 2022.
- A program built from nothing reaches 15% of the fund in about eleven years by committing 2.8% of assets a year. A 30% fall in public markets that year takes it to 19.0%. At the same pace it is back at target in year 20; a two-year pause brings it back by year 14, but it then falls to 12.8% four years later.

## How it is organized

```
sources.py         downloads from WSIB, Oregon, Yahoo Finance, the ECB and FRED, cached in data/cache
data.py            parsers for each source, the sample folder, checks on the parsed reports
returns.py         time-weighted, Modified Dietz, linking, annualizing, IRR, fees, composites, dispersion
risk.py            tracking error, information ratio, Sharpe, Sortino, drawdown, beta, capture, alpha
attribution.py     Brinson-Fachler, Carino linking, Karnosky-Singer, hedged returns
style.py           returns-based style analysis
totalfund.py       the euro pension fund, quarter by quarter
managers.py        each manager against its index
private.py         private equity cash flows, multiples, IRRs, PMEs, J-curve, quartiles
privatemarkets.py  the WSIB program by window, strategy and vintage, composites, Dimson beta
pacing.py          Takahashi-Alexander model, its fit to the WSIB funds, the commitment plan
pipeline.py        runs the review
charts.py          inline SVG charts
report.py          the HTML review and CSV files
cli.py             the portfolio-performance command
```

`docs/formulas.md` lists every formula with its conventions and source. `data/reference/expense_ratios.csv` holds each mutual fund's expense ratio and where it comes from.

## Sources

- Washington State Investment Board, Private Equity Portfolio Overview by Strategy, quarterly: https://sib.wa.gov/reports.html
- Oregon State Treasury, OPERF Private Equity Portfolio, quarterly: https://www.oregon.gov/treasury/invested-for-oregon/pages/performance-holdings.aspx
- Yahoo Finance daily prices through yfinance: https://finance.yahoo.com
- European Central Bank Data Portal, euro reference rate for the US dollar (EXR.D.USD.EUR.SP00.A) and deposit facility rate (FM.D.U2.EUR.4F.KR.DFR.LEV): https://data.ecb.europa.eu
- 3-month Treasury bill secondary market rate (TB3MS), Board of Governors of the Federal Reserve System, retrieved from FRED: https://fred.stlouisfed.org/series/TB3MS
- Fund expense ratios: The Growth Fund of America summary prospectus (November 1, 2024), EuroPacific Growth Fund annual shareholder report (year to March 31, 2025) and PIMCO Total Return Fund summary prospectus (August 1, 2025), SEC EDGAR: https://www.sec.gov/edgar/search
- CFA Institute, Global Investment Performance Standards (GIPS) for Firms, 2020.
- Brinson, G. P. and Fachler, N. (1985), "Measuring Non-U.S. Equity Portfolio Performance", Journal of Portfolio Management.
- Carino, D. (1999), "Combining Attribution Effects Over Time", Journal of Performance Measurement.
- Karnosky, D. S. and Singer, B. D. (1994), Global Asset Management and Performance Attribution, Research Foundation of the ICFA.
- Sharpe, W. F. (1992), "Asset Allocation: Management Style and Performance Measurement", Journal of Portfolio Management.
- Kaplan, S. and Schoar, A. (2005), "Private Equity Performance: Returns, Persistence, and Capital Flows", Journal of Finance.
- Gredil, O., Griffiths, B. and Stucke, R. (2014), "Benchmarking Private Equity: The Direct Alpha Method".
- Long, A. and Nickels, C. (1996), "A Private Investment Benchmark"; Rouvinez, C. (2003), "Private Equity Benchmarking with PME+".
- Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management.
- Dimson, E. (1979), "Risk Measurement when Shares are Subject to Infrequent Trading", Journal of Financial Economics.

## What it leaves out

- The pension's size, flows, policy weights and rebalancing rule are made up. Every return, exchange rate and interest rate is real.
- The three mutual funds were chosen today, so they are survivors, and each fund's latest expense ratio stands in for every year.
- Indices come from ETFs where no free index series exists (ACWX, AGG and ACWI), so they carry the ETFs' small fees.
- Hedges assume covered interest parity, with no cross-currency basis and no trading costs.
- The WSIB keeps about three years of quarterly reports online, so the private equity windows stop at three years and its beta to public markets rests on 12 quarters with no crash in them.
- Private equity cash flows come from quarterly reports, so each is dated at a quarter end. A fund already in the first report starts from its NAV, and a fund that leaves the reports is taken as wound up at its last NAV.
- CalPERS used to publish the list of its private equity funds that most studies use for peer quartiles. It has taken the list offline, so the peers here are Oregon's funds. Oregon and WSIB invest in many of the same funds, which pulls the comparison toward the middle, and a few peers a vintage make for rough quartiles.
- The pacing model is deterministic, with one growth rate, one public market return and one shock.

## Tests

```bash
pytest
```

101 tests, offline. The formulas are checked against small cases worked out by hand, and the returns engine against a fund that deals at its NAV per share. The parsers are checked on lines from the real WSIB and Oregon reports, including what goes wrong when they are read from PDF, and a full review of the sample is checked against the numbers above.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)

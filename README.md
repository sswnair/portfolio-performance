# Total Portfolio Performance and Attribution

[![tests](https://github.com/sswnair/portfolio-performance/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/portfolio-performance/actions/workflows/tests.yml)

How the Washington State Investment Board's Commingled Trust Fund (CTF), a $196 billion pension fund, performed across public and private markets, what drove it, and where it stands today. A quarterly review built from WSIB's own reports, with a daily estimate of the fund's value between them, ending in answers to five questions:

1. Did the CTF beat its benchmarks, and where did the difference come from?
2. Did the public equity managers add value?
3. How did the CTF do against other large public funds?
4. Did private equity beat public markets once the timing of cash flows is taken into account?
5. Is private equity on track for its target, and what did the 2022 fall do to it?

## What it does

**Reads WSIB's reports.** Pages 4 to 9 of every quarterly report since March 2024: the market value and weight of each asset class, the returns of the fund, each class and every benchmark, the public equity managers, and the unfunded commitments. Each report is checked as it is read: the classes add up to the fund, the weights to 100%, the managers to their markets. Three of WSIB's 2025 reports carry fonts with an empty Unicode map, so their text comes out of the PDF as glyph numbers; the parser turns them back into text from each font's own character map. Also read: the monthly market values of the pension plans, the board's asset allocation policy, the annual reports for the years to June 2022 and 2023, and the quarterly fund-by-fund private equity reports.

**Attribution.** Each quarter, the fund's return against its passive benchmark (69% MSCI ACWI IMI, 31% Bloomberg US Universal) splits into the policy mix (WSIB's implementation value added benchmark less the passive one), weights away from the policy targets, returns within each asset class against its own benchmark, the cash overlay, and what quarterly figures cannot explain. Weights come from the report at the start of the quarter and targets from the policy in force then. The quarters are linked with Carino's method so the effects add up over any window, and the four quarters before each report are checked against its one-year return.

**Managers and peers.** Every public equity manager against the benchmark of its market, report by report: excess return, hit rate, tracking error and information ratio. The fund against the median US public fund over $1 billion in the TUCS survey.

**Private equity.** WSIB's fund-by-fund reports stacked into one table, with cash flows from the changes between reports: IRR, TVPI and DPI, the Kaplan-Schoar PME, Long-Nickels, PME+ and direct alpha against the MSCI ACWI, strategy composites, J-curves, and quartiles against Oregon's funds of the same vintage.

**Private equity's share.** Its weight at each June 30 from 2021 to 2023 from the audited annual statements, and every quarter since from the quarterly reports, against the target and range of the policy in force. What the 2022 fall did to it, and a Takahashi-Alexander model of calls and distributions fitted to WSIB's funds, tested on a year it was not fitted on.

**A daily estimate.** WSIB reports the fund once a quarter, about seven weeks late. Each weekday the review estimates the fund's value since the last report: public equity moves with the iShares MSCI ACWI ETF, fixed income with the iShares Core Total USD Bond Market ETF (Bloomberg US Universal) and cash with a Treasury bill ETF, while private markets stay at their last reported values. The estimate is tested on every past quarter and against WSIB's own month-end totals.

## Quick start

```bash
git clone https://github.com/sswnair/portfolio-performance.git
cd portfolio-performance
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

portfolio-performance run --sample
```

The run writes `output/report.html`, `output/summary.json` and a CSV file of every table. `--sample` reads `data/sample` and needs no network. To download everything again and run on it:

```bash
portfolio-performance download
portfolio-performance run
```

Raw files are cached in `data/cache/`, and `run` reads only the cache. `download` fetches reports only once, but prices, the current year's monthly values and the policy every time, because they change. WSIB keeps about three years of reports online; a report that drops off the website lives on in `data/sample`, which `run` reads for any quarter the cache lacks. `python scripts/make_sample.py` rebuilds `data/sample` from the cache. `python scripts/make_annual_reference.py` rebuilds `data/reference/wsib_annual_reports.csv`, the figures from the two annual reports, each with its page and the line it comes from.

The website runs `download` and `run` every weekday, so the estimate moves with markets and a new WSIB report is picked up on the first run after it is posted. The report's list of sources and the `sources` entry in `summary.json` give the date of the latest figure read from each source. `python scripts/make_figures.py` draws the three figures below from a run's output, into `docs/`.

## What the review shows

The sample holds WSIB's 11 quarterly reports from March 2024 to September 2026, its month-end values for 2023, 2025 and 2026 (the 2024 file is a scanned image), its 14 private equity reports from March 2023 to June 2026, Oregon's private equity report for June 2026, and index fund returns to December 21, 2026.

- In the year to September 30, 2026 the CTF returned 8.3% against 11.0% for its passive benchmark and 13.3% for its IVA benchmark. Over ten years it returned 9.9% a year against 9.1% and 9.8%.
- Over the ten quarters from March 2024 the fund gained 24.3% and the passive benchmark 35.5%. The policy mix gave +0.3 points, weights away from target +0.9, returns within the asset classes -12.4, the overlay -0.3 and the rest +0.2. Private equity alone gave -12.1: its benchmark is the MSCI ACWI IMI a quarter earlier plus 3% a year, and in two strong years for stocks its marks rose far less.

![The CTF's return less its passive benchmark, by source](docs/attribution.svg)

- Linking the four quarters before each report reproduces its one-year return to within 0.02 points.
- Eight active managers ran money through all eleven reports. Arrowstreet (+7.5 points a year), Brandes (+6.8) and LSV in emerging markets (+6.2) and globally (+4.7) beat their benchmarks; GQG globally (-8.7) and in emerging markets (-12.5), Mawer (-12.8) and BLS (-17.0) trailed. The US mandate, 45% of public equity, matched its index.
- Against the TUCS median public fund over $1 billion: 8.3% against 9.4% over one year, 10.0% against 12.6% over three, 7.2% against 7.2% over five and 9.9% against 9.0% over ten.
- WSIB's private equity earned an IRR of 9.4% from March 2023 to June 2026. The same cash flows in the MSCI ACWI would have earned 20.3%: a Kaplan-Schoar PME of 0.80 and direct alpha of -9.0% a year. Half of WSIB's 288 ranked funds sit in the top half of Oregon's funds of the same vintage.
- Private equity was 27.6% of the fund on September 30, 2026, against a target of 27% for 2026 and a range of 22% to 32%. The board's December 2025 policy steps the target down to 23% by 2029; the policy before it was heading for 25% by 2025.

![Private equity's share of the CTF, against the policy target and range](docs/private-equity.svg)

- In the year to June 2022 public equities lost 16.0% and private equity, reported a quarter late, gained 19.9%. With no money moving its weight would have gone from 27.8% to 31.6%, past the 31% top of its range; it ended at 28.0%, and WSIB moved $3.6 billion out of public equities. The next year private equity lost 2.8%, yet its share rose to 29.1%.
- The cash flow model, fitted on the reports to June 2025, expected the funds to call $6.0 billion and pay out $9.5 billion in the year to June 2026; they called $5.3 billion and paid out $8.4 billion. For the year after June 2026 it expects $5.9 billion of calls and $10.2 billion of distributions.
- The estimate for December 21, 2026 is $194.3 billion, 1.0% below the $196.2 billion of September 30. It is an estimate, with private markets held flat.

![The CTF's estimated value each weekday since September 30, 2026](docs/estimate.svg)

- Made from the report before each quarter, the estimate came in below the reported return in all ten quarters, by 0.93 points on average: the private markets' part of the return, which averaged 0.98 points. Against WSIB's 21 usable month-end totals it was 0.40% below on average and never more than 1.72% away.
- WSIB's monthly report gives January 2026 the same figures as December 2025, plan by plan, and its December total ($189.44 billion) differs from the quarterly report's figure for December 31, 2025 ($187.62 billion). Both months are left out of the checks.

## How it is organized

```
sources.py         downloads from WSIB, Oregon and Yahoo Finance, cached in data/cache
wsib.py            parsers for WSIB's quarterly and monthly reports and its policy, with their checks
data.py            the private equity and Oregon parsers, price files, the sample folder, the dataset
ctf.py             the CTF quarter by quarter, the one-year check, the attribution, Carino linking
managers.py        each public equity manager against its market's benchmark
nowcast.py         the daily estimate, its test on past quarters and the check against month ends
pacing.py          private equity's weight, the 2022 fall, the Takahashi-Alexander model and its test
private.py         private equity cash flows, multiples, IRRs, PMEs, J-curve, quartiles
privatemarkets.py  the WSIB program by window, strategy and vintage, composites, Dimson beta
attribution.py     Brinson-Fachler and Carino linking
returns.py         linking, annualizing, IRR, composites and dispersion, following GIPS 2020
risk.py            tracking error, information ratio and other statistics from periodic returns
pipeline.py        runs the review
charts.py          inline SVG charts
report.py          the HTML review, summary.json and the CSV files
cli.py             the portfolio-performance command
```

`docs/formulas.md` lists every formula with its conventions and source. In `scripts/`, `make_figures.py` draws the figures, `make_sample.py` rebuilds `data/sample` and `make_annual_reference.py` rebuilds the annual report figures.

## Sources

- Washington State Investment Board, Quarterly Report, March 2024 to September 2026: https://sib.wa.gov/reports.html
- Washington State Investment Board, Monthly Defined Benefit Plan Market Values, 2023, 2025 and 2026: https://sib.wa.gov/reports.html
- Washington State Investment Board, Policy 2.10.050, Retirement CTF Asset Allocation, effective December 18, 2025: https://sib.wa.gov/policies.html
- Washington State Investment Board, Annual Reports for the fiscal years to June 30, 2022 and 2023: https://sib.wa.gov/reports.html
- Washington State Investment Board, Private Equity Portfolio Overview by Strategy, quarterly: https://sib.wa.gov/reports.html
- Oregon State Treasury, OPERF Private Equity Portfolio, quarterly: https://www.oregon.gov/treasury/invested-for-oregon/pages/performance-holdings.aspx
- Yahoo Finance daily prices through yfinance (ACWI, IUSB, BIL and the S&P 500 total return index): https://finance.yahoo.com
- CFA Institute, Global Investment Performance Standards (GIPS) for Firms, 2020.
- Brinson, G. P. and Fachler, N. (1985), "Measuring Non-U.S. Equity Portfolio Performance", Journal of Portfolio Management.
- Carino, D. (1999), "Combining Attribution Effects Over Time", Journal of Performance Measurement.
- Kaplan, S. and Schoar, A. (2005), "Private Equity Performance: Returns, Persistence, and Capital Flows", Journal of Finance.
- Gredil, O., Griffiths, B. and Stucke, R. (2014), "Benchmarking Private Equity: The Direct Alpha Method".
- Long, A. and Nickels, C. (1996), "A Private Investment Benchmark"; Rouvinez, C. (2003), "Private Equity Benchmarking with PME+".
- Takahashi, D. and Alexander, S. (2002), "Illiquid Alternative Asset Fund Modeling", Journal of Portfolio Management.
- Dimson, E. (1979), "Risk Measurement when Shares are Subject to Infrequent Trading", Journal of Financial Economics.

## What it leaves out

- The attribution works from quarterly figures. Money moving within a quarter, compounding, and WSIB's monthly calculation of its IVA benchmark leave a remainder of a few hundredths of a point a quarter, shown as "Other".
- Private credit has a target from 2026 but no money and no benchmark in the reports yet, so its target is counted with fixed income's, as the policy's offset rule says.
- The estimate leaves private markets flat until WSIB reports them, and leaves out benefit payments and contributions. The index funds carry small fees and close in New York, after most non-US markets.
- The quarterly reports online start in March 2024, so the attribution covers ten quarters. The years before come from WSIB's own trailing returns and from the annual reports, which give June figures only.
- The annual reports' June figures are audited fair values; the quarterly reports carry private markets at the latest valuation known plus cash flows. The two are close but not the same.
- The June 2021 private equity value is June 2022's less the change the FY2022 annual report states, which it rounds to a tenth of a million.
- WSIB's 2024 monthly values are a scanned image and are not read.
- Private equity cash flows come from quarterly reports, so each is dated at a quarter end, and the windows stop at the three years the reports cover.
- Oregon and WSIB invest in many of the same funds, which pulls the peer comparison toward the middle.
- The cash flow model is deterministic, with one growth rate. Its year ahead is an estimate from WSIB's own funds, not a view on markets.

## Tests

```bash
pytest
```

115 tests, offline. Formulas are checked against small cases worked out by hand, the parsers against excerpts of WSIB's real reports (including a font table built by hand to check the glyph fix), and a full review of the sample against the numbers above.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)

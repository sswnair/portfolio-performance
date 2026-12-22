"""Downloads from public sources, cached as raw files in data/cache/.

This is the only module that touches the network. Every file is saved
exactly as the source sends it, and a review reads only the cache.

Sources
    WSIB quarterly   Washington State Investment Board quarterly report, one
                     PDF a quarter: the Commingled Trust Fund's asset
                     allocation, returns, managers and commitments.
    WSIB monthly     Monthly defined benefit plan market values, one PDF a
                     year, updated each month.
    WSIB policy      The CTF's asset allocation policy (2.10.050).
    WSIB private     Private Equity Portfolio Overview by Strategy, one PDF
    equity           a quarter, fund by fund.
    WSIB annual      Annual reports for the years to June 2022 and 2023, read
                     once by scripts/make_annual_reference.py.
    Oregon           Oregon State Treasury, OPERF Private Equity Portfolio,
                     one PDF a quarter, the peer group for quartiles.
    Prices           Daily closes and adjusted closes from Yahoo Finance, via
                     yfinance.

Reports that do not change once posted are downloaded once. Prices, the
monthly values for the current year and the policy are downloaded again
on every run, because they change.
"""

from __future__ import annotations

import datetime as dt
import pathlib
import re
import ssl
import time
import urllib.error
import urllib.request

import pandas as pd

WSIB = "https://sib.wa.gov/docs/reports/"
QUARTERLY_URL = WSIB + "quarterly/qr{date:%m%d%y}.pdf"
WSIB_URL = WSIB + "quarterly/ir{date:%m%d%y}.pdf"
MONTHLY_URL = WSIB + "monthly/dbp{yy:02d}.pdf"
ANNUAL_URL = WSIB + "annual/ar{yy:02d}.pdf"
POLICY_URL = "https://sib.wa.gov/docs/policies/2_10_050.pdf"
OREGON_BASE = "https://www.oregon.gov/treasury/invested-for-oregon/Documents/Invested-for-OR-Performance-and-Holdings/{year}/"
OREGON_NAMES = (
    "OPERF-Private-Equity-Portfolio-Quarter-{q}-{year}.pdf",
    "OPERF_Private_Equity_Portfolio_-_Quarter_{q}_{year}.pdf",
)

# Index funds that stand in for the CTF's public benchmarks in the daily
# estimate: the MSCI ACWI for public equity (MSCI ACWI IMI), the iShares Core
# Total USD Bond Market ETF for fixed income (Bloomberg US Universal) and a
# 1-3 month Treasury bill fund for cash. ACWI and the S&P 500 total return
# index are also the public markets the private equity program is compared with.
PROXIES = ("ACWI", "IUSB", "BIL")
PUBLIC_INDICES = ("ACWI", "^SP500TR")
TICKERS = tuple(dict.fromkeys(PROXIES + PUBLIC_INDICES))

USER_AGENT = "portfolio-performance/0.2"
DEFAULT_CACHE = pathlib.Path("data/cache")
# The WSIB keeps about three years of reports online. The quarterly reports
# start in March 2024, the private equity reports a year earlier.
FIRST_CTF_QUARTER = pd.Timestamp("2024-03-31")
FIRST_QUARTER = pd.Timestamp("2023-03-31")
FIRST_MONTHLY_YEAR = 2023
OREGON_FIRST_QUARTER = pd.Timestamp("2024-03-31")
PRICE_START = "2006-01-01"
POLICY_FILE = pathlib.Path("wsib/policy_2_10_050.pdf")


def price_file(ticker: str) -> pathlib.Path:
    return pathlib.Path("prices") / f"{ticker}.csv"


def _ssl_context() -> ssl.SSLContext:
    """Python from python.org on macOS ships without root certificates until
    its Install Certificates script is run, so use certifi's bundle when it
    is installed (yfinance brings it in)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, path: pathlib.Path, refresh: bool = False, user_agent: str = USER_AGENT) -> bytes:
    """The bytes at url, saved to path the first time and read from there after."""
    if path.exists() and not refresh:
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
        body = response.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return body


def quarter_ends(first: pd.Timestamp = FIRST_QUARTER, last: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """Every quarter end from first to the last one before today."""
    last = last or pd.Timestamp(dt.date.today()) - pd.offsets.QuarterEnd(1)
    return list(pd.date_range(first, last, freq="QE"))


def _pdf_or_none(url: str, path: pathlib.Path) -> bytes | None:
    """A PDF from url, or None if the server has no such file. A file
    already in the cache is kept if the server no longer has it."""
    try:
        body = fetch(url, path.with_suffix(".part"), refresh=True)
    except urllib.error.HTTPError as err:
        if err.code in (403, 404):
            return None
        raise
    finally:
        time.sleep(1.0)
    part = path.with_suffix(".part")
    if not body.startswith(b"%PDF"):
        part.unlink(missing_ok=True)
        return None
    part.replace(path)
    return body


def _reports(url: str, folder: pathlib.Path, stem: str, first: pd.Timestamp, refresh: bool) -> dict[pd.Timestamp, pathlib.Path]:
    found = {}
    for quarter in quarter_ends(first):
        path = folder / f"{stem}{quarter:%m%d%y}.pdf"
        if path.exists() and not refresh:
            found[quarter] = path
            continue
        if _pdf_or_none(url.format(date=quarter), path) is not None or path.exists():
            found[quarter] = path
    return found


def quarterly_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> dict[pd.Timestamp, pathlib.Path]:
    """Every WSIB quarterly report from March 2024 that exists, saved as
    data/cache/wsib/qr<mmddyy>.pdf."""
    return _reports(QUARTERLY_URL, cache / "wsib", "qr", FIRST_CTF_QUARTER, refresh)


def wsib_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, first: pd.Timestamp = FIRST_QUARTER) -> dict[pd.Timestamp, pathlib.Path]:
    """Every quarterly private equity report that exists, saved as
    data/cache/wsib/ir<mmddyy>.pdf. Quarters the WSIB never posted are skipped."""
    return _reports(WSIB_URL, cache / "wsib", "ir", first, refresh)


def monthly_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> dict[int, pathlib.Path]:
    """The monthly market values for each year from 2023, saved as
    data/cache/wsib/dbp<yy>.pdf. The current year's file grows every month,
    so it is downloaded again on every run."""
    found = {}
    this_year = dt.date.today().year
    for year in range(FIRST_MONTHLY_YEAR, this_year + 1):
        path = cache / "wsib" / f"dbp{year % 100:02d}.pdf"
        again = refresh or year >= this_year - (1 if dt.date.today().month <= 2 else 0)
        if path.exists() and not again:
            found[year] = path
            continue
        if _pdf_or_none(MONTHLY_URL.format(yy=year % 100), path) is not None or path.exists():
            found[year] = path
    return found


def policy(cache: pathlib.Path = DEFAULT_CACHE) -> pathlib.Path:
    """The CTF asset allocation policy, downloaded again on every run."""
    path = cache / POLICY_FILE
    if _pdf_or_none(POLICY_URL, path) is None and not path.exists():
        raise RuntimeError("the WSIB allocation policy could not be downloaded")
    return path


def oregon_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, first: pd.Timestamp = OREGON_FIRST_QUARTER) -> dict[pd.Timestamp, pathlib.Path]:
    """Oregon's quarterly private equity portfolio reports, saved as
    data/cache/oregon/operf_pe_<yyyy>q<q>.pdf. The file name changed in
    2026, and a fourth-quarter report sits in the next year's folder, so
    both spellings are tried in both folders."""
    found = {}
    folder = cache / "oregon"
    for quarter in quarter_ends(first):
        q = (quarter.month - 1) // 3 + 1
        path = folder / f"operf_pe_{quarter.year}q{q}.pdf"
        if path.exists() and not refresh:
            found[quarter] = path
            continue
        urls = [OREGON_BASE.format(year=y) + name.format(q=q, year=quarter.year) for y in (quarter.year, quarter.year + 1) for name in OREGON_NAMES]
        for url in urls:
            if _pdf_or_none(url, path) is not None:
                found[quarter] = path
                break
    return found


def _cached(folder: pathlib.Path, pattern: str, stem: str) -> dict[pd.Timestamp, pathlib.Path]:
    found = {}
    for path in folder.glob(pattern):
        if re.fullmatch(stem + r"\d{6}", path.stem):
            found[pd.to_datetime(path.stem[len(stem):], format="%m%d%y")] = path
    return dict(sorted(found.items()))


def cached_quarterly_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[pd.Timestamp, pathlib.Path]:
    return _cached(cache / "wsib", "qr*.pdf", "qr")


def cached_wsib_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[pd.Timestamp, pathlib.Path]:
    return _cached(cache / "wsib", "ir*.pdf", "ir")


def cached_monthly_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[int, pathlib.Path]:
    found = {}
    for path in (cache / "wsib").glob("dbp*.pdf"):
        if re.fullmatch(r"dbp\d{2}", path.stem):
            found[2000 + int(path.stem[3:])] = path
    return dict(sorted(found.items()))


def cached_oregon_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[pd.Timestamp, pathlib.Path]:
    """Oregon's reports already in the cache, by quarter (operf_pe_<yyyy>q<q>.pdf)."""
    found = {}
    for path in (cache / "oregon").glob("operf_pe_*.pdf"):
        match = re.fullmatch(r"operf_pe_(\d{4})q([1-4])", path.stem)
        if match:
            found[pd.Timestamp(year=int(match[1]), month=3 * int(match[2]), day=1) + pd.offsets.MonthEnd(0)] = path
    return dict(sorted(found.items()))


def prices(tickers=TICKERS, start: str = PRICE_START, end: str | None = None, cache: pathlib.Path = DEFAULT_CACHE,
           refresh: bool = True) -> dict[str, pd.DataFrame]:
    """Daily Close and Adj Close for each ticker from Yahoo Finance, saved as
    data/cache/prices/<ticker>.csv. Tickers are downloaded one at a time,
    because yfinance's threaded download can fail on its own timezone cache.
    end is exclusive, as in yfinance."""
    import yfinance as yf

    end = end or (dt.date.today() + dt.timedelta(days=1)).isoformat()
    out = {}
    for ticker in tickers:
        path = cache / price_file(ticker)
        if path.exists() and not refresh:
            out[ticker] = pd.read_csv(path, index_col="Date", parse_dates=True)
            continue
        frame = yf.download(ticker, start=start, end=end, auto_adjust=False, actions=False, progress=False, threads=False)
        if frame.empty:
            raise RuntimeError(f"Yahoo Finance returned no prices for {ticker}")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame[["Close", "Adj Close"]].dropna()
        frame.index.name = "Date"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path)
        out[ticker] = frame
        time.sleep(0.5)
    return out


def download_all(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, log=print) -> None:
    """Fetches every source into the cache, saying what it found. A source
    that fails does not stop the others; the failures are listed at the end."""
    failed = []

    def attempt(name, step):
        try:
            step()
        except Exception as err:  # noqa: BLE001 - report every failure, then stop
            failed.append(f"{name}: {err}")
            log(f"{name}: failed ({err})")

    def span(found: dict, name: str):
        if not found:
            raise RuntimeError("no reports found")
        keys = sorted(found)
        log(f"{name}: {len(found)} reports, {keys[0]:%b %Y} to {keys[-1]:%b %Y}")

    def quarterly():
        span(quarterly_reports(cache, refresh), "WSIB quarterly")

    def monthly():
        found = monthly_reports(cache, refresh)
        if not found:
            raise RuntimeError("no monthly reports found")
        log(f"WSIB monthly market values: {min(found)} to {max(found)}")

    def rules():
        policy(cache)
        log("WSIB allocation policy saved")

    def private():
        span(wsib_reports(cache, refresh), "WSIB private equity")

    def oregon():
        span(oregon_reports(cache, refresh), "Oregon private equity")

    def yahoo():
        prices(cache=cache)
        log(f"Yahoo Finance: {len(TICKERS)} price histories saved")

    attempt("WSIB quarterly", quarterly)
    attempt("WSIB monthly", monthly)
    attempt("WSIB policy", rules)
    attempt("WSIB private equity", private)
    attempt("Oregon", oregon)
    attempt("Yahoo Finance", yahoo)
    if failed:
        raise RuntimeError("some downloads failed:\n  " + "\n  ".join(failed))

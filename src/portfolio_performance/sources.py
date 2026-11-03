"""Downloads from public sources, cached as raw files in data/cache/.

This is the only module that touches the network. Every file is saved
exactly as the source sends it, and a review reads only the cache, so a
second run gives the same numbers as the first.

Sources
    WSIB           Washington State Investment Board, Private Equity Portfolio
                   Overview by Strategy, one PDF per quarter.
    Oregon         Oregon State Treasury, OPERF Private Equity Portfolio, one
                   PDF per quarter, used as the peer group for quartiles.
    Fund prices    Daily closes and adjusted closes from Yahoo Finance, via yfinance.
    FX             ECB euro reference rates, US dollars per euro, daily.
    Euro rate      ECB deposit facility rate, daily.
    Dollar rate    Three-month US Treasury bill rate, monthly average, from FRED.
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

WSIB_URL = "https://sib.wa.gov/docs/reports/quarterly/ir{date:%m%d%y}.pdf"
OREGON_BASE = "https://www.oregon.gov/treasury/invested-for-oregon/Documents/Invested-for-OR-Performance-and-Holdings/{year}/"
OREGON_NAMES = (
    "OPERF-Private-Equity-Portfolio-Quarter-{q}-{year}.pdf",
    "OPERF_Private_Equity_Portfolio_-_Quarter_{q}_{year}.pdf",
)
ECB_URL = "https://data-api.ecb.europa.eu/service/data/{flow}/{key}?startPeriod={start}&format=csvdata"
FX_FLOW, FX_KEY = "EXR", "D.USD.EUR.SP00.A"
DFR_FLOW, DFR_KEY = "FM", "D.U2.EUR.4F.KR.DFR.LEV"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
TBILL_SERIES = "TB3MS"

# The three managers, their index benchmarks, the style indices for
# returns-based style analysis, and the public index for the private
# equity comparison.
MANAGERS = ("AGTHX", "AEPGX", "PTTRX")
BENCHMARKS = ("^SP500TR", "ACWX", "AGG")
STYLE_INDICES = ("IVW", "IVE", "IJH", "IWM", "EFA", "EEM", "BIL", "SHY", "IEF", "TLT", "LQD", "HYG", "MBB")
PUBLIC_INDEX = ("ACWI",)
TICKERS = MANAGERS + BENCHMARKS + STYLE_INDICES + PUBLIC_INDEX

USER_AGENT = "portfolio-performance/0.1"
DEFAULT_CACHE = pathlib.Path("data/cache")
# The WSIB keeps about three years of quarterly reports online; asking for
# older ones returns 404, so the search starts in 2023.
FIRST_QUARTER = pd.Timestamp("2023-03-31")
OREGON_FIRST_QUARTER = pd.Timestamp("2024-03-31")
PRICE_START = "2006-01-01"

# Where each download is kept, relative to the cache folder.
FX_FILE = pathlib.Path("ecb/exr_usd_eur_daily.csv")
DFR_FILE = pathlib.Path("ecb/dfr_daily.csv")
TBILL_FILE = pathlib.Path("fred") / f"{TBILL_SERIES}.csv"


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
    """A PDF from url, or None if the server has no such file."""
    try:
        body = fetch(url, path, refresh=True)
    except urllib.error.HTTPError as err:
        if err.code in (403, 404):
            return None
        raise
    finally:
        time.sleep(1.0)
    if not body.startswith(b"%PDF"):
        path.unlink(missing_ok=True)
        return None
    return body


def wsib_reports(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False, first: pd.Timestamp = FIRST_QUARTER) -> dict[pd.Timestamp, pathlib.Path]:
    """Every quarterly WSIB private equity report that exists, saved as
    data/cache/wsib/ir<mmddyy>.pdf. Quarters the WSIB never posted are skipped."""
    found = {}
    folder = cache / "wsib"
    for quarter in quarter_ends(first):
        path = folder / f"ir{quarter:%m%d%y}.pdf"
        if path.exists() and not refresh:
            found[quarter] = path
            continue
        if _pdf_or_none(WSIB_URL.format(date=quarter), path) is not None:
            found[quarter] = path
    return found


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


def cached_wsib_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[pd.Timestamp, pathlib.Path]:
    """The WSIB reports already in the cache, by quarter, read from the
    file names (ir<mmddyy>.pdf)."""
    found = {}
    for path in (cache / "wsib").glob("ir*.pdf"):
        if re.fullmatch(r"ir\d{6}", path.stem):
            found[pd.to_datetime(path.stem[2:], format="%m%d%y")] = path
    return dict(sorted(found.items()))


def cached_oregon_reports(cache: pathlib.Path = DEFAULT_CACHE) -> dict[pd.Timestamp, pathlib.Path]:
    """Oregon's reports already in the cache, by quarter (operf_pe_<yyyy>q<q>.pdf)."""
    found = {}
    for path in (cache / "oregon").glob("operf_pe_*.pdf"):
        match = re.fullmatch(r"operf_pe_(\d{4})q([1-4])", path.stem)
        if match:
            found[pd.Timestamp(year=int(match[1]), month=3 * int(match[2]), day=1) + pd.offsets.MonthEnd(0)] = path
    return dict(sorted(found.items()))


def ecb_series(flow: str, key: str, path: pathlib.Path, start: str = PRICE_START, refresh: bool = False) -> str:
    return fetch(ECB_URL.format(flow=flow, key=key, start=start[:7]), path, refresh).decode("utf-8")


def fx_rates(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    """ECB reference rates, US dollars per euro, daily, as CSV text."""
    return ecb_series(FX_FLOW, FX_KEY, cache / FX_FILE, refresh=refresh)


def deposit_rate(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    """ECB deposit facility rate, percent, daily, as CSV text."""
    return ecb_series(DFR_FLOW, DFR_KEY, cache / DFR_FILE, refresh=refresh)


def tbill_rate(cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> str:
    """Three-month US Treasury bill rate, monthly average, percent, as CSV text."""
    return fetch(FRED_URL.format(series=TBILL_SERIES), cache / TBILL_FILE, refresh).decode("utf-8")


def prices(tickers=TICKERS, start: str = PRICE_START, end: str | None = None, cache: pathlib.Path = DEFAULT_CACHE, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Daily Close and Adj Close for each ticker from Yahoo Finance.

    Each ticker is cached as data/cache/prices/<ticker>.csv. Tickers are
    downloaded one at a time, because yfinance's threaded download can fail
    on its own timezone cache. end is exclusive, as in yfinance.
    """
    import yfinance as yf

    end = end or dt.date.today().isoformat()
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
        frame = frame[["Close", "Adj Close"]]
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

    def wsib():
        reports = wsib_reports(cache, refresh)
        if not reports:
            raise RuntimeError("no reports found")
        quarters = sorted(reports)
        log(f"WSIB: {len(reports)} quarterly reports, {quarters[0]:%b %Y} to {quarters[-1]:%b %Y}")

    def oregon():
        reports = oregon_reports(cache, refresh)
        if not reports:
            raise RuntimeError("no reports found")
        quarters = sorted(reports)
        log(f"Oregon: {len(reports)} quarterly reports, {quarters[0]:%b %Y} to {quarters[-1]:%b %Y}")

    def rates():
        fx_rates(cache, refresh)
        deposit_rate(cache, refresh)
        tbill_rate(cache, refresh)
        log("ECB exchange rates, ECB deposit rate and US T-bill rates saved")

    def yahoo():
        prices(cache=cache, refresh=refresh)
        log(f"Yahoo Finance: {len(TICKERS)} price histories saved")

    attempt("WSIB", wsib)
    attempt("Oregon", oregon)
    attempt("Rates", rates)
    attempt("Yahoo Finance", yahoo)
    if failed:
        raise RuntimeError("some downloads failed:\n  " + "\n  ".join(failed))

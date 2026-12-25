"""Market data ingestion: calibrated sample generator, cleaning, realized vol and live feed."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from core.schemas import (
    COMMODITY_SPECS,
    REQUIRED_TICKERS,
    CommoditySpec,
    MarketLoadResult,
    MarketQuote,
)

DEFAULT_SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_prices.csv"

MIN_LIVE_OBSERVATIONS = 40
FX_TICKERS: dict[str, str] = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "CHF": "CHFUSD=X"}
# Yahoo Finance closes observed on 2026-11-20, used when the live FX request fails (USD per unit of currency).
FX_FALLBACK: dict[str, float] = {"EUR": 1.096972, "GBP": 1.308644, "CHF": 1.184694}
FX_FALLBACK_DATE = "2026-11-20"
LIVE_TIMEOUT_SECONDS = 10
log = logging.getLogger("workbench.data")
SYNTHETIC_PRICES = "Synthetic sample prices"
OBSERVED_LABELS = ("Live", "Custom")     # prefixes of `source_label` for prices that are not synthetic


def is_synthetic(market: MarketLoadResult) -> bool:
    """True unless the prices are live or were uploaded by the user."""
    return market.used_fallback or not market.source_label.startswith(OBSERVED_LABELS)


def file_stamp(market: MarketLoadResult) -> str:
    """File name part: the price date, or `sample` for synthetic prices."""
    return "sample" if is_synthetic(market) else market.as_of_date.replace("-", "")

SAMPLE_CALIBRATION: dict[str, dict[str, float]] = {
    "GC=F": {"start": 2380.0, "target_end": 2710.0, "annual_vol": 0.155, "drift": 0.10},
    "HG=F": {"start": 3.85, "target_end": 4.35, "annual_vol": 0.235, "drift": 0.08},
    "LBR=F": {"start": 495.0, "target_end": 565.0, "annual_vol": 0.385, "drift": 0.09},
    "CC=F": {"start": 6950.0, "target_end": 8150.0, "annual_vol": 0.510, "drift": 0.12},
    "KC=F": {"start": 238.0, "target_end": 275.0, "annual_vol": 0.360, "drift": 0.08},
    "SB=F": {"start": 19.40, "target_end": 17.10, "annual_vol": 0.270, "drift": -0.05},
}


def generate_sample_csv(output_path: Path | str = DEFAULT_SAMPLE_CSV_PATH, seed: int = 42) -> pd.DataFrame:
    """Generate the deterministic 260-business-day calibrated GBM price series."""
    rng = np.random.default_rng(seed=seed)
    n_days = 260
    dates = pd.bdate_range(end="2026-11-20", periods=n_days)
    data: dict[str, np.ndarray] = {}
    for ticker in REQUIRED_TICKERS:
        cfg = SAMPLE_CALIBRATION[ticker]
        mu = cfg["drift"]
        sigma = cfg["annual_vol"]
        dt = 1.0 / 252.0
        z = rng.standard_normal(n_days - 1)
        tail = z[-30:]
        tail = (tail - np.mean(tail)) / (np.std(tail, ddof=1) + 1e-12)
        z[-30:] = tail
        log_rets = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        log_path = np.concatenate([[0.0], np.cumsum(log_rets)])
        raw_prices = cfg["start"] * np.exp(log_path)
        scale_factor = cfg["target_end"] / raw_prices[-1]
        data[ticker] = np.round(raw_prices * scale_factor, 4 if ticker in ("HG=F", "KC=F", "SB=F") else 2)
    df = pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="Date"))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=True)
    return df


def _clean_price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw price frame to a sorted, positive, gap-filled REQUIRED_TICKERS frame."""
    frame = df.copy()
    if "Date" in frame.columns:
        frame = frame.set_index(pd.DatetimeIndex(pd.to_datetime(frame["Date"]), name="Date"))
        frame = frame.drop(columns=["Date"])
    else:
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index), name="Date")
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    frame = frame.sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]

    missing = [t for t in REQUIRED_TICKERS if t not in frame.columns]
    if missing:
        raise ValueError(f"Price data is missing required tickers: {', '.join(missing)}")

    frame = frame.loc[:, list(REQUIRED_TICKERS)].copy()
    for ticker in REQUIRED_TICKERS:
        frame[ticker] = pd.to_numeric(frame[ticker], errors="coerce") * COMMODITY_SPECS[ticker].quote_scale
    frame = frame.where(frame > 0.0)
    frame = frame.ffill(limit=5)
    frame = frame.dropna(how="all")

    too_short = [t for t in REQUIRED_TICKERS if int(frame[t].notna().sum()) < 2]
    if too_short:
        raise ValueError(
            "Each ticker needs at least 2 positive price observations; insufficient: "
            + ", ".join(too_short)
        )
    frame.index.name = "Date"
    return frame


def compute_realized_volatility(
    prices_df: pd.DataFrame,
    window: int = 30,
    min_periods: int = 20,
    winsorize_sigma: float | None = 5.0,
) -> pd.DataFrame:
    """Rolling annualized realized volatility of daily log returns, with optional winsorization."""
    log_rets = np.log(prices_df / prices_df.shift(1))
    if winsorize_sigma is not None and winsorize_sigma > 0:
        for t in log_rets.columns:
            col_std = log_rets[t].std(ddof=1)
            if pd.notna(col_std) and col_std > 0:
                log_rets.loc[:, t] = log_rets[t].clip(
                    lower=-winsorize_sigma * col_std, upper=winsorize_sigma * col_std
                )
    return log_rets.rolling(window=window, min_periods=min_periods).std(ddof=1) * np.sqrt(252.0)


def build_market_snapshot(
    prices_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    specs: dict[str, CommoditySpec] = COMMODITY_SPECS,
) -> dict[str, MarketQuote]:
    """Latest spot, returns and realized vol per ticker (ref_vol fallback for short histories)."""
    snapshot: dict[str, MarketQuote] = {}
    for t in REQUIRED_TICKERS:
        s = prices_df[t].dropna()
        spot = float(s.iloc[-1])
        prev = float(s.iloc[-2])
        ret_30d = float(s.iloc[-1] / s.iloc[-31] - 1.0) if len(s) >= 31 else float(s.iloc[-1] / s.iloc[0] - 1.0)
        vols = vol_df[t].dropna() if t in vol_df.columns else pd.Series(dtype=float)
        if vols.empty:
            ref = specs[t].ref_vol
            vol, vmin, vmax, fallback = ref, ref, ref, True
        else:
            vol, vmin, vmax, fallback = float(vols.iloc[-1]), float(vols.min()), float(vols.max()), False
        snapshot[t] = MarketQuote(
            ticker=t,
            spot_price=spot,
            prev_price=prev,
            ret_1d=float(np.log(spot / prev)),
            ret_30d=ret_30d,
            realized_vol_30d=vol,
            vol_30d_min=vmin,
            vol_30d_max=vmax,
            as_of_date=s.index[-1].strftime("%Y-%m-%d"),
            vol_fallback_used=fallback,
        )
    return snapshot


def _build_load_result(
    raw: pd.DataFrame,
    source_label: str,
    winsorize_sigma: float | None,
    used_fallback: bool = False,
    status_message: str = "",
) -> MarketLoadResult:
    prices = _clean_price_frame(raw)
    vol = compute_realized_volatility(prices, winsorize_sigma=winsorize_sigma)
    snapshot = build_market_snapshot(prices, vol)
    return MarketLoadResult(
        prices_df=prices,
        vol_df=vol,
        snapshot=snapshot,
        source_label=source_label,
        as_of_date=prices.index[-1].strftime("%Y-%m-%d"),
        used_fallback=used_fallback,
        status_message=status_message,
    )


def load_sample_market_data(
    csv_path: Path | str = DEFAULT_SAMPLE_CSV_PATH,
    winsorize_sigma: float | None = 5.0,
) -> MarketLoadResult:
    """Load the calibrated offline sample (regenerating it deterministically if missing)."""
    path = Path(csv_path)
    if not path.exists():
        generate_sample_csv(path)
    raw = pd.read_csv(path)
    return _build_load_result(
        raw,
        source_label=SYNTHETIC_PRICES,
        winsorize_sigma=winsorize_sigma,
        status_message="Synthetic prices made for this demo (random series, seed 42). Not market prices.",
    )


def load_custom_csv_market_data(file_obj_or_path: Any, winsorize_sigma: float | None = 5.0) -> MarketLoadResult:
    """Load a user CSV with a Date column and the four required ticker columns."""
    raw = pd.read_csv(file_obj_or_path)
    result = _build_load_result(raw, source_label="Custom CSV Upload", winsorize_sigma=winsorize_sigma)
    fallback_tickers = [t for t, q in result.snapshot.items() if q.vol_fallback_used]
    message = f"Custom CSV loaded: {len(result.prices_df)} rows."
    if fallback_tickers:
        message += (
            " Insufficient history for 30d realized vol on "
            + ", ".join(fallback_tickers)
            + "; reference volatility used."
        )
    return result.model_copy(update={"status_message": message})


def _extract_close_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            return raw["Close"].copy()
        if "Close" in raw.columns.get_level_values(-1):
            return raw.xs("Close", axis=1, level=-1).copy()
        raise ValueError("Yahoo Finance response has no 'Close' field.")
    if all(t in raw.columns for t in REQUIRED_TICKERS):
        return raw.loc[:, list(REQUIRED_TICKERS)].copy()
    raise ValueError("Yahoo Finance response has unrecognized flat columns: " + ", ".join(map(str, raw.columns)))


# Delivery months and Yahoo suffix per futures root, used when the continuous front-month series is broken.
CONTRACT_CYCLES: dict[str, tuple[str, str, str]] = {
    "GC=F": ("GC", "GJMQVZ", "CMX"), "HG=F": ("HG", "HKNUZ", "CMX"), "LBR=F": ("LBR", "FHKNUX", "CME"),
    "CC=F": ("CC", "HKNUZ", "NYB"), "KC=F": ("KC", "HKNUZ", "NYB"), "SB=F": ("SB", "HKNV", "NYB"),
}
MONTH_CODES = "FGHJKMNQUVXZ"
CONTRACTS_TO_TRY = 3
CONTRACT_MATCH_TOLERANCE = 0.005      # the contract's last close must agree with the front-month quote
SOURCE_LIVE = "Live, front month"
SOURCE_SAMPLE = "Synthetic sample"


def next_contracts(ticker: str, today: pd.Timestamp, count: int = CONTRACTS_TO_TRY) -> list[tuple[str, str]]:
    """The next delivery months of a future as (Yahoo symbol, readable month), starting with the current month."""
    root, months, suffix = CONTRACT_CYCLES[ticker]
    out: list[tuple[str, str]] = []
    for step in range(24):
        month = pd.Timestamp(today.year, today.month, 1) + pd.DateOffset(months=step)
        code = MONTH_CODES[month.month - 1]
        if code in months:
            out.append((f"{root}{code}{month.year % 100:02d}.{suffix}", month.strftime("%B %Y")))
        if len(out) == count:
            break
    return out


def _download_close(symbols: list[str], period: str) -> pd.DataFrame:
    raw = yf.download(tickers=symbols if len(symbols) > 1 else symbols[0], period=period, interval="1d",
                      auto_adjust=True, progress=False, threads=False, timeout=LIVE_TIMEOUT_SECONDS)
    if raw is None or raw.empty:
        raise ValueError("Yahoo Finance returned an empty frame (possible HTTP 429 rate limit).")
    if len(symbols) > 1:
        return _extract_close_frame(raw)
    close = raw["Close"]
    series = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
    return series.to_frame(symbols[0])


def _usable(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    s = pd.to_numeric(series, errors="coerce").dropna()
    s = s[s > 0.0]
    index = pd.DatetimeIndex(s.index)
    s.index = index.tz_localize(None) if index.tz is not None else index
    return s


def _retry_one(ticker: str, period: str, seen: pd.Series) -> tuple[pd.Series, str]:
    """One more try for a ticker on its own, then the listed contract that carries the front-month price."""
    reasons = [f"{len(seen)} daily prices in the joint request"]
    quote = seen
    try:
        alone = _usable(_download_close([ticker], period)[ticker])
        if len(alone) >= MIN_LIVE_OBSERVATIONS:
            return alone, SOURCE_LIVE
        quote = alone if len(alone) else quote
        reasons.append(f"{len(alone)} when requested alone")
    except Exception as exc:  # noqa: BLE001 - every failure is a reason to try the next source
        reasons.append(f"retry failed ({type(exc).__name__}: {str(exc)[:120]})")
    for symbol, month in next_contracts(ticker, pd.Timestamp.now()):
        try:
            s = _usable(_download_close([symbol], period)[symbol])
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"{symbol} failed ({type(exc).__name__})")
            continue
        if len(s) < MIN_LIVE_OBSERVATIONS:
            reasons.append(f"{symbol} has {len(s)} daily prices")
        elif len(quote) and abs(float(s.iloc[-1]) / float(quote.iloc[-1]) - 1.0) > CONTRACT_MATCH_TOLERANCE:
            reasons.append(f"{symbol} does not match the front-month price")
        else:
            return s, f"Live, {month} contract"
    raise ValueError("; ".join(reasons))


def _names(tickers: list[str]) -> str:
    names = [COMMODITY_SPECS[t].name.lower() for t in tickers]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def load_live_market_data(
    period: str = "1y",
    winsorize_sigma: float | None = 5.0,
    fallback_csv_path: Path | str = DEFAULT_SAMPLE_CSV_PATH,
) -> MarketLoadResult:
    """Futures closes from Yahoo Finance, checked and repaired per commodity.

    A commodity without enough history is requested once more on its own and then from its listed contract. If that
    fails too, only that commodity uses the synthetic sample: `ticker_sources` and `failed_tickers` say so and the
    sample series is laid onto the live dates by position. If nothing loads, the whole sample is used. Technical
    reasons go to the log, never into the message for the reader.
    """
    sample = load_sample_market_data(fallback_csv_path, winsorize_sigma=winsorize_sigma)
    try:
        closes = _download_close(list(REQUIRED_TICKERS), period)
    except Exception as exc:  # noqa: BLE001 - any live failure must degrade to the offline sample
        log.warning("Live price request failed: %s: %s", type(exc).__name__, exc)
        return sample.model_copy(update={
            "used_fallback": True, "failed_tickers": list(REQUIRED_TICKERS),
            "ticker_sources": {t: SOURCE_SAMPLE for t in REQUIRED_TICKERS},
            "status_message": "Live prices are unavailable. Using sample prices."})

    series: dict[str, pd.Series] = {}
    sources: dict[str, str] = {}
    failed: list[str] = []
    for t in REQUIRED_TICKERS:
        s = _usable(closes[t]) if t in closes.columns else _usable(None)
        if len(s) >= MIN_LIVE_OBSERVATIONS:
            series[t], sources[t] = s, SOURCE_LIVE
            continue
        try:
            series[t], sources[t] = _retry_one(t, period, s)
            log.info("%s: joint request had %d prices, using %s", t, len(s), sources[t])
        except Exception as exc:  # noqa: BLE001
            log.warning("Live prices for %s failed: %s", t, exc)
            failed.append(t)
    if not series:
        return sample.model_copy(update={
            "used_fallback": True, "failed_tickers": failed,
            "ticker_sources": {t: SOURCE_SAMPLE for t in REQUIRED_TICKERS},
            "status_message": "Live prices are unavailable. Using sample prices."})

    live = pd.concat(series, axis=1).sort_index()
    for t in failed:
        # The sample frame is already in USD; divide by the quote scale that cleaning applies again.
        tail = sample.prices_df[t].dropna().tail(len(live)) / COMMODITY_SPECS[t].quote_scale
        live[t] = pd.Series(tail.to_numpy(), index=live.index[-len(tail):])
        sources[t] = SOURCE_SAMPLE
    result = _build_load_result(live, source_label="Live Yahoo Finance", winsorize_sigma=winsorize_sigma)
    if failed:
        label = f"Live Yahoo Finance, except synthetic sample prices for {_names(failed)}"
        message = f"Live {_names(failed)} prices are unavailable. Using sample prices."
    else:
        label, message = "Live Yahoo Finance", f"Live futures prices, {len(result.prices_df)} sessions."
        single = [t for t in REQUIRED_TICKERS if sources[t] not in (SOURCE_LIVE, SOURCE_SAMPLE)]
        if single:
            message += (f" Yahoo's front-month series for {_names(single)} is incomplete, so one listed contract is "
                        "used instead.")
    return result.model_copy(update={"source_label": label, "status_message": message,
                                     "ticker_sources": sources, "failed_tickers": failed})


def load_fx_rate(code: str, download: Any = None) -> tuple[float, str, str]:
    """USD per one unit of `code` as (rate, source, as_of). USD is 1.0; failures fall back to FX_FALLBACK."""
    if code == "USD":
        return 1.0, "model currency", ""
    if code not in FX_TICKERS:
        raise ValueError(f"Unsupported reporting currency: {code}")
    fetch = download or yf.download
    try:
        raw = fetch(tickers=FX_TICKERS[code], period="10d", interval="1d", auto_adjust=True, progress=False,
                    threads=False, timeout=LIVE_TIMEOUT_SECONDS)
        closes = raw["Close"] if raw is not None and not raw.empty else pd.DataFrame()
        series = closes.squeeze("columns") if isinstance(closes, pd.DataFrame) else closes
        series = pd.to_numeric(series, errors="coerce").dropna()
        series = series[series > 0.0]
        if series.empty:
            raise ValueError("empty FX response")
        return float(series.iloc[-1]), "Yahoo Finance", pd.Timestamp(series.index[-1]).strftime("%Y-%m-%d")
    except Exception:  # noqa: BLE001 - FX is display-only; any failure uses the bundled rate
        return FX_FALLBACK[code], "bundled rate", FX_FALLBACK_DATE


def _main() -> None:
    parser = argparse.ArgumentParser(description="Commodity workbench market data utilities.")
    parser.add_argument("--generate-sample", action="store_true", help="Regenerate data/sample_prices.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_SAMPLE_CSV_PATH, help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    args = parser.parse_args()
    if not args.generate_sample:
        parser.print_help()
        return
    generate_sample_csv(args.output, seed=args.seed)
    result = load_sample_market_data(args.output)
    print(f"Generated sample prices: {args.output}")
    print(f"{'Ticker':<8}{'Spot':>14}{'30d Vol':>10}")
    for t, q in result.snapshot.items():
        print(f"{t:<8}{q.spot_price:>14,.4f}{q.realized_vol_30d:>10.2%}")


if __name__ == "__main__":
    _main()

"""
data_fetcher.py
─────────────────────────────────────────────────────────────────────────────
Streaming 1-minute OHLCV data via ccxt.

Architecture
────────────
  DataFetcher            – synchronous bootstrap & one-shot fetch
  StreamingDataFetcher   – background thread that keeps a rolling DataFrame
                           updated every `poll_interval_seconds`.

Supported exchanges (no API key required for public OHLCV data):
  binance, bybit, kraken, kucoin, okx, coinbase, gateio, mexc, bitget …
  Any ccxt exchange that exposes `fetch_ohlcv` works.
"""

from __future__ import annotations

import threading
import time
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Callable, Deque, Optional

import ccxt
import numpy as np
import pandas as pd

from config import AppConfig, CONFIG

logger = logging.getLogger(__name__)


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _build_exchange(exchange_id: str) -> ccxt.Exchange:
    """Instantiate a ccxt exchange with sane defaults."""
    try:
        ExchangeClass = getattr(ccxt, exchange_id)
    except AttributeError:
        raise ValueError(
            f"Unknown ccxt exchange '{exchange_id}'. "
            f"Run `python -c 'import ccxt; print(ccxt.exchanges)'` for the full list."
        )
    return ExchangeClass({
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })


def _ohlcv_to_df(raw: list) -> pd.DataFrame:
    """Convert raw ccxt OHLCV list → clean DataFrame."""
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    df = df.astype(float)
    # Drop any duplicate timestamps (can happen at exchange boundaries)
    df = df[~df.index.duplicated(keep="last")]
    df.sort_index(inplace=True)
    return df


def validate_symbol(exchange_id: str, symbol: str) -> str:
    """
    Normalise user input → canonical ccxt symbol (e.g. 'btc/usdt' → 'BTC/USDT').
    Raises ValueError with helpful message if symbol not found on exchange.
    """
    exchange = _build_exchange(exchange_id)
    exchange.load_markets()
    # Try exact match first
    symbol_upper = symbol.upper().replace("-", "/")
    if symbol_upper in exchange.markets:
        return symbol_upper
    # Try inserting a '/' if user typed 'BTCUSDT'
    for sep_pos in range(2, len(symbol_upper) - 1):
        candidate = symbol_upper[:sep_pos] + "/" + symbol_upper[sep_pos:]
        if candidate in exchange.markets:
            return candidate
    available = [s for s in exchange.markets if "USDT" in s or "USD" in s or "BTC" in s][:20]
    raise ValueError(
        f"Symbol '{symbol}' not found on {exchange_id}.\n"
        f"Some available pairs: {available}"
    )


# ── Core Fetcher ─────────────────────────────────────────────────────────────────

class DataFetcher:
    """
    One-shot OHLCV fetcher – use this for initial bootstrap and manual refreshes.
    """

    def __init__(self, cfg: AppConfig = CONFIG):
        self.cfg = cfg
        self.exchange = _build_exchange(cfg.data.exchange)

    def fetch(self, symbol: str, limit: Optional[int] = None) -> pd.DataFrame:
        """Fetch the last `limit` 1-minute candles for *symbol*."""
        limit = limit or self.cfg.data.lookback_candles
        retries = 0
        while retries < self.cfg.data.max_retries:
            try:
                raw = self.exchange.fetch_ohlcv(symbol, self.cfg.data.timeframe, limit=limit)
                df = _ohlcv_to_df(raw)
                logger.debug("Fetched %d candles for %s", len(df), symbol)
                return df
            except (ccxt.NetworkError, ccxt.RequestTimeout) as e:
                retries += 1
                logger.warning("Network error (%d/%d): %s", retries, self.cfg.data.max_retries, e)
                time.sleep(self.cfg.data.retry_delay * retries)
            except ccxt.BadSymbol as e:
                raise ValueError(str(e)) from e
        raise ConnectionError(f"Failed to fetch data after {self.cfg.data.max_retries} retries.")


# ── Streaming Fetcher ─────────────────────────────────────────────────────────────

class StreamingDataFetcher:
    """
    Background-thread OHLCV streamer.

    • Bootstraps a rolling DataFrame on start().
    • Polls the exchange every `poll_interval_seconds`.
    • Only appends truly new completed candles (skips the in-progress live candle).
    • Calls registered `on_new_candle` callbacks with the full updated DataFrame.
    • Thread-safe via a RLock.
    """

    def __init__(self, symbol: str, cfg: AppConfig = CONFIG):
        self.symbol = symbol
        self.cfg = cfg
        self._fetcher = DataFetcher(cfg)
        self._df: Optional[pd.DataFrame] = None
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._callbacks: list[Callable[[pd.DataFrame], None]] = []
        self._candle_count: int = 0
        self.last_error: Optional[str] = None
        self.is_running: bool = False

    # ── Public API ──────────────────────────────────────────────────────────────

    def start(self) -> "StreamingDataFetcher":
        """Bootstrap data and launch background polling thread."""
        logger.info("Bootstrapping %d candles for %s …", self.cfg.data.lookback_candles, self.symbol)
        self._df = self._fetcher.fetch(self.symbol)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ohlcv-stream")
        self._thread.start()
        self.is_running = True
        logger.info("Streaming started for %s", self.symbol)
        return self

    def stop(self):
        """Signal the background thread to stop and join."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.is_running = False
        logger.info("Streaming stopped.")

    def get_df(self) -> Optional[pd.DataFrame]:
        """Return a thread-safe copy of the current OHLCV DataFrame."""
        with self._lock:
            return self._df.copy() if self._df is not None else None

    def register_callback(self, fn: Callable[[pd.DataFrame], None]):
        """Register a function called with the full DataFrame on every new candle."""
        self._callbacks.append(fn)

    @property
    def candle_count(self) -> int:
        return self._candle_count

    # ── Internal ───────────────────────────────────────────────────────────────

    def _run(self):
        """Main polling loop (runs in background thread)."""
        poll = self.cfg.data.poll_interval_seconds
        while not self._stop_event.is_set():
            try:
                self._refresh()
            except Exception as exc:
                self.last_error = str(exc)
                logger.error("Stream error: %s", exc)
            self._stop_event.wait(poll)

    def _refresh(self):
        """Fetch latest candles and merge into rolling buffer."""
        # Fetch only the last 3 candles (cheap); one may still be in-progress
        fresh = self._fetcher.fetch(self.symbol, limit=3)

        with self._lock:
            if self._df is None:
                self._df = fresh
                return

            # Identify new *completed* candles (timestamp < latest exchange minute)
            latest_known = self._df.index[-1]
            # The very last candle from the exchange is the in-progress one – skip it
            completed_fresh = fresh.iloc[:-1]
            new_rows = completed_fresh[completed_fresh.index > latest_known]

            if new_rows.empty:
                return  # No new completed candle yet

            # Append and trim to rolling window
            self._df = pd.concat([self._df, new_rows])
            max_candles = self.cfg.data.lookback_candles
            if len(self._df) > max_candles:
                self._df = self._df.iloc[-max_candles:]

            self._candle_count += len(new_rows)
            snapshot = self._df.copy()

        logger.debug("+%d new candle(s) | total=%d", len(new_rows), len(snapshot))

        for cb in self._callbacks:
            try:
                cb(snapshot)
            except Exception as exc:
                logger.error("Callback error: %s", exc)


# ── Utility ──────────────────────────────────────────────────────────────────────

def get_available_symbols(exchange_id: str = "binance", quote: str = "USDT", top_n: int = 30) -> list[str]:
    """Return the first `top_n` USDT-quoted trading pairs on the given exchange."""
    exchange = _build_exchange(exchange_id)
    exchange.load_markets()
    symbols = sorted([s for s in exchange.markets if s.endswith(f"/{quote}")])
    return symbols[:top_n]

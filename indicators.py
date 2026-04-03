"""
indicators.py
─────────────────────────────────────────────────────────────────────────────
Pure-numpy / pandas implementations of every required technical indicator.
All functions are stateless: they accept a DataFrame and return it enriched
with new columns.  No external TA library dependency.

Indicators implemented
──────────────────────
  TREND       EMA (fast / slow / long), MACD + Signal + Histogram
  MOMENTUM    RSI (Wilder smoothing), Stochastic %K / %D
  VOLATILITY  Bollinger Bands (upper/mid/lower/width/pct_b), ATR
  VOLUME      OBV + OBV-EMA, CMF (Chaikin Money Flow), A/D Line + A/D EMA
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import IndicatorConfig, CONFIG


# ══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average using pandas ewm (span-based, adjust=False)."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's Smoothing (RMA) – used in RSI and ATR."""
    result = np.full(len(series), np.nan)
    values = series.values
    # Find first valid index
    start = period - 1
    while start < len(values) and np.isnan(values[start]):
        start += 1
    if start >= len(values):
        return pd.Series(result, index=series.index)
    # Seed with SMA
    result[start + period - 1] = np.nanmean(values[start : start + period])
    for i in range(start + period, len(values)):
        if not np.isnan(values[i]):
            result[i] = (result[i - 1] * (period - 1) + values[i]) / period
    return pd.Series(result, index=series.index)


# ══════════════════════════════════════════════════════════════════════════════
#  TREND indicators
# ══════════════════════════════════════════════════════════════════════════════

def add_ema(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Add EMA columns:
      ema_fast  – short-term momentum
      ema_slow  – medium-term trend
      ema_long  – long-term bias filter
    """
    close = df["close"]
    df["ema_fast"] = _ema(close, cfg.ema_fast_period)
    df["ema_slow"] = _ema(close, cfg.ema_slow_period)
    df["ema_long"] = _ema(close, cfg.ema_long_period)

    # Crossover flags (+1 golden, -1 death)
    df["ema_cross"] = np.sign(df["ema_fast"] - df["ema_slow"]).diff().fillna(0)
    return df


def add_macd(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    MACD Line, Signal Line, and Histogram.
      macd        = EMA(fast) − EMA(slow)
      macd_signal = EMA(macd, signal_period)
      macd_hist   = macd − macd_signal
    """
    ema_fast = _ema(df["close"], cfg.ema_fast_period)
    ema_slow = _ema(df["close"], cfg.ema_slow_period)
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = _ema(df["macd"], cfg.ema_signal_period)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Histogram direction change: +1 expanding bullish, -1 expanding bearish
    df["macd_hist_dir"] = np.sign(df["macd_hist"])
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  MOMENTUM indicators
# ══════════════════════════════════════════════════════════════════════════════

def add_rsi(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    RSI via Wilder's Smoothing (standard approach used on TradingView).
    Produces: rsi  ∈ [0, 100]
    """
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = _wilder_smooth(gain, cfg.rsi_period)
    avg_loss = _wilder_smooth(loss, cfg.rsi_period)

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    df["rsi"] = df["rsi"].clip(0, 100)
    return df


def add_stochastic(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Full Stochastic Oscillator (Slow %K / %D).
      %K_raw  = (close − low_n) / (high_n − low_n) × 100
      %K      = SMA(%K_raw, smooth_k)   ← smoothed fast K
      %D      = SMA(%K, d_period)       ← signal line
    """
    n = cfg.stoch_k_period
    lo = df["low"].rolling(n).min()
    hi = df["high"].rolling(n).max()
    raw_k = 100 * (df["close"] - lo) / (hi - lo).replace(0, np.nan)
    df["stoch_k"] = raw_k.rolling(cfg.stoch_smooth_k).mean()
    df["stoch_d"] = df["stoch_k"].rolling(cfg.stoch_d_period).mean()
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  VOLATILITY indicators
# ══════════════════════════════════════════════════════════════════════════════

def add_bollinger_bands(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Bollinger Bands (SMA ± n×σ).
      bb_mid    – middle band (SMA)
      bb_upper  – upper band
      bb_lower  – lower band
      bb_width  – (upper − lower) / mid  [normalised squeeze measure]
      bb_pct_b  – (close − lower) / (upper − lower)  [position 0..1]
    """
    close = df["close"]
    mid = close.rolling(cfg.bb_period).mean()
    std = close.rolling(cfg.bb_period).std(ddof=0)

    df["bb_mid"] = mid
    df["bb_upper"] = mid + cfg.bb_std_dev * std
    df["bb_lower"] = mid - cfg.bb_std_dev * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_pct_b"] = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    return df


def add_atr(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Average True Range (Wilder's smoothing).
      True Range = max(high−low, |high−prev_close|, |low−prev_close|)
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    df["atr"] = _wilder_smooth(tr, cfg.atr_period)
    df["atr_pct"] = df["atr"] / df["close"] * 100  # ATR as % of price
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  VOLUME / SENTIMENT indicators
# ══════════════════════════════════════════════════════════════════════════════

def add_obv(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    On-Balance Volume + smoothed OBV-EMA.
    OBV accumulates volume on up days, subtracts on down days.
    obv_signal is an EMA of OBV used to detect OBV trend reversals.
    """
    direction = np.sign(df["close"].diff().fillna(0))
    df["obv"] = (direction * df["volume"]).cumsum()
    df["obv_signal"] = _ema(df["obv"], cfg.obv_ema_period)
    df["obv_trend"] = np.sign(df["obv"] - df["obv_signal"])
    return df


def add_cmf(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Chaikin Money Flow (CMF).
      Money Flow Multiplier = (close − low − (high − close)) / (high − low)
      Money Flow Volume     = MFM × volume
      CMF                   = Σ(MFV, n) / Σ(volume, n)
    CMF ∈ [−1, +1]; positive = buying pressure, negative = selling pressure.
    """
    hl_range = (df["high"] - df["low"]).replace(0, np.nan)
    mfm = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl_range
    mfv = mfm * df["volume"]
    n = cfg.cmf_period
    df["cmf"] = mfv.rolling(n).sum() / df["volume"].rolling(n).sum()
    return df


def add_adl(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """
    Accumulation/Distribution Line + smoothed signal.
      CLV (Close Location Value) = ((close−low) − (high−close)) / (high−low)
      A/D = Σ(CLV × volume)
    adl_signal is an EMA used to detect A/D divergence.
    """
    hl_range = (df["high"] - df["low"]).replace(0, np.nan)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / hl_range
    df["adl"] = (clv * df["volume"]).cumsum()
    df["adl_signal"] = _ema(df["adl"], cfg.adl_ema_period)
    df["adl_trend"] = np.sign(df["adl"] - df["adl_signal"])
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  Master pipeline
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_indicators(df: pd.DataFrame, cfg: IndicatorConfig = CONFIG.indicators) -> pd.DataFrame:
    """
    Run all indicator functions in the correct dependency order and return
    the enriched DataFrame.  Input must have columns: open, high, low, close, volume.
    """
    df = df.copy()

    # ── Trend ─────────────────────────────────────────────────────────────────
    df = add_ema(df, cfg)
    df = add_macd(df, cfg)

    # ── Momentum ──────────────────────────────────────────────────────────────
    df = add_rsi(df, cfg)
    df = add_stochastic(df, cfg)

    # ── Volatility ────────────────────────────────────────────────────────────
    df = add_bollinger_bands(df, cfg)
    df = add_atr(df, cfg)

    # ── Volume / Sentiment ───────────────────────────────────────────────────
    df = add_obv(df, cfg)
    df = add_cmf(df, cfg)
    df = add_adl(df, cfg)

    return df


def get_latest_indicators(df: pd.DataFrame) -> dict:
    """Extract the last row's indicator values as a clean dict."""
    row = df.iloc[-1]
    return {
        # Price
        "close":      row["close"],
        "volume":     row["volume"],
        # Trend
        "ema_fast":   row.get("ema_fast", np.nan),
        "ema_slow":   row.get("ema_slow", np.nan),
        "ema_long":   row.get("ema_long", np.nan),
        "ema_cross":  row.get("ema_cross", 0.0),
        "macd":       row.get("macd", np.nan),
        "macd_signal":row.get("macd_signal", np.nan),
        "macd_hist":  row.get("macd_hist", np.nan),
        # Momentum
        "rsi":        row.get("rsi", np.nan),
        "stoch_k":    row.get("stoch_k", np.nan),
        "stoch_d":    row.get("stoch_d", np.nan),
        # Volatility
        "bb_upper":   row.get("bb_upper", np.nan),
        "bb_mid":     row.get("bb_mid", np.nan),
        "bb_lower":   row.get("bb_lower", np.nan),
        "bb_pct_b":   row.get("bb_pct_b", np.nan),
        "bb_width":   row.get("bb_width", np.nan),
        "atr":        row.get("atr", np.nan),
        "atr_pct":    row.get("atr_pct", np.nan),
        # Volume
        "obv":        row.get("obv", np.nan),
        "obv_trend":  row.get("obv_trend", 0.0),
        "cmf":        row.get("cmf", np.nan),
        "adl":        row.get("adl", np.nan),
        "adl_trend":  row.get("adl_trend", 0.0),
    }

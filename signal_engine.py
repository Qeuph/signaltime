"""
signal_engine.py
─────────────────────────────────────────────────────────────────────────────
Combines TimesFM forecast + all technical indicators into a composite
trading signal with an explanatory breakdown.

Signal Scoring Model
─────────────────────
Each component returns a score in [−1, +1]:
  +1 → strongly bullish
   0 → neutral
  −1 → strongly bearish

Weighted sum → composite score ∈ [−1, +1]:
  |score| > threshold  → BUY or SELL
  otherwise            → HOLD

Component weights are defined in SignalConfig.weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config import SignalConfig, CONFIG
from indicators import get_latest_indicators


# ══════════════════════════════════════════════════════════════════════════════
#  Data classes
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class ComponentScore:
    """Individual indicator score with human-readable label."""
    name: str
    score: float           # ∈ [−1, +1]
    weight: float
    weighted: float        # score × weight
    label: str             # e.g. "RSI oversold (27.4)"


@dataclass
class TradingSignal:
    """Full trading signal output."""
    timestamp: datetime
    symbol: str
    action: str                           # BUY / SELL / HOLD
    composite_score: float                # raw ∈ [−1, +1]
    confidence_pct: float                 # |composite_score| × 100
    components: list[ComponentScore]

    # Price info
    price: float
    price_change_pct: float               # vs previous close

    # Forecast
    forecast_prices: np.ndarray           # shape (horizon,)
    forecast_return_pct: float
    forecast_model: str                   # "timesfm" | "fallback"
    forecast_confidence: float

    # Key indicator snapshots
    rsi: float
    macd_hist: float
    bb_pct_b: float
    atr_pct: float
    cmf: float

    # Risk levels derived from ATR
    stop_loss_pct: float
    take_profit_pct: float


# ══════════════════════════════════════════════════════════════════════════════
#  Scoring helpers
# ══════════════════════════════════════════════════════════════════════════════

def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _score_ema_trend(ind: dict) -> tuple[float, str]:
    """EMA fast/slow crossover + price above/below long EMA."""
    fast, slow, long_ema = ind["ema_fast"], ind["ema_slow"], ind["ema_long"]
    close = ind["close"]
    if any(math.isnan(v) for v in [fast, slow, long_ema]):
        return 0.0, "EMA: no data"

    cross_score = 1.0 if fast > slow else -1.0
    # If price is above long-term EMA, align trend; below → penalise
    trend_score = 0.3 if close > long_ema else -0.3
    score = _clamp(cross_score * 0.7 + trend_score)
    label = f"EMA {'↑' if cross_score > 0 else '↓'} | {'above' if close > long_ema else 'below'} EMA200"
    return score, label


def _score_macd(ind: dict) -> tuple[float, str]:
    """MACD line vs signal line + histogram momentum."""
    macd, sig, hist = ind["macd"], ind["macd_signal"], ind["macd_hist"]
    if any(math.isnan(v) for v in [macd, sig, hist]):
        return 0.0, "MACD: no data"

    line_score = 1.0 if macd > sig else -1.0
    # Histogram growing → stronger signal
    hist_score = _clamp(hist * 5)   # scale; normalise to ±1
    score = _clamp(line_score * 0.6 + hist_score * 0.4)
    label = f"MACD {'bullish' if score > 0 else 'bearish'} | hist={hist:.5f}"
    return score, label


def _score_rsi(ind: dict, cfg: SignalConfig) -> tuple[float, str]:
    """RSI momentum: oversold → bullish, overbought → bearish."""
    rsi = ind["rsi"]
    if math.isnan(rsi):
        return 0.0, "RSI: no data"

    if rsi <= cfg.rsi_oversold:
        score = _clamp((cfg.rsi_oversold - rsi) / cfg.rsi_oversold)   # +ve
        label = f"RSI oversold ({rsi:.1f})"
    elif rsi >= cfg.rsi_overbought:
        score = _clamp(-(rsi - cfg.rsi_overbought) / (100 - cfg.rsi_overbought))
        label = f"RSI overbought ({rsi:.1f})"
    else:
        # Neutral zone: slight push toward mean
        score = _clamp((50 - rsi) / 50 * 0.3)
        label = f"RSI neutral ({rsi:.1f})"
    return score, label


def _score_stochastic(ind: dict, cfg: SignalConfig) -> tuple[float, str]:
    """Stochastic %K / %D cross in extreme zones."""
    k, d = ind["stoch_k"], ind["stoch_d"]
    if any(math.isnan(v) for v in [k, d]):
        return 0.0, "Stoch: no data"

    cross = 1.0 if k > d else -1.0
    if k < cfg.stoch_oversold:
        zone = 1.0
        label = f"Stoch oversold K={k:.1f}"
    elif k > cfg.stoch_overbought:
        zone = -1.0
        label = f"Stoch overbought K={k:.1f}"
    else:
        zone = 0.0
        label = f"Stoch neutral K={k:.1f}"

    score = _clamp(cross * 0.5 + zone * 0.5)
    return score, label


def _score_bb_position(ind: dict) -> tuple[float, str]:
    """Price position within Bollinger Bands."""
    pct_b = ind["bb_pct_b"]
    if math.isnan(pct_b):
        return 0.0, "BB: no data"

    # pct_b: 0 = at lower, 0.5 = at mid, 1 = at upper
    if pct_b < 0:     # below lower band → very oversold
        score = 1.0
        label = f"Price below BB lower (pct_b={pct_b:.2f})"
    elif pct_b > 1:   # above upper band → very overbought
        score = -1.0
        label = f"Price above BB upper (pct_b={pct_b:.2f})"
    else:
        score = _clamp((0.5 - pct_b) * 2)   # 0 → +1, 1 → -1
        label = f"BB position {pct_b*100:.0f}% of band"
    return score, label


def _score_obv_trend(ind: dict) -> tuple[float, str]:
    """OBV trend vs its EMA signal."""
    trend = ind["obv_trend"]
    label = f"OBV {'expanding' if trend > 0 else ('contracting' if trend < 0 else 'flat')}"
    return float(trend), label


def _score_cmf(ind: dict) -> tuple[float, str]:
    """Chaikin Money Flow: positive → accumulation, negative → distribution."""
    cmf = ind["cmf"]
    if math.isnan(cmf):
        return 0.0, "CMF: no data"
    score = _clamp(cmf * 3)    # scale CMF (typically ±0.1~0.3) to ±1
    direction = "accumulation" if cmf > 0 else "distribution"
    label = f"CMF {direction} ({cmf:.3f})"
    return score, label


def _score_timesfm(forecast_result: dict) -> tuple[float, str]:
    """TimesFM price forecast direction weighted by model confidence."""
    direction   = forecast_result.get("forecast_direction", 0)
    ret_pct     = forecast_result.get("forecast_return_pct", 0.0)
    confidence  = forecast_result.get("forecast_confidence", 0.5)
    model       = forecast_result.get("model", "unknown")

    # Scale: 1% expected return → 0.5 score (cap at ±1)
    magnitude = _clamp(abs(ret_pct) / 2.0)
    score = _clamp(direction * magnitude * (0.5 + 0.5 * confidence))
    label = (
        f"TimesFM ({model}): {'+' if ret_pct>=0 else ''}{ret_pct:.3f}% "
        f"| conf={confidence*100:.0f}%"
    )
    return score, label


# ══════════════════════════════════════════════════════════════════════════════
#  Signal Engine
# ══════════════════════════════════════════════════════════════════════════════

class SignalEngine:
    """
    Generates composite trading signals from indicator values + TimesFM forecast.
    """

    def __init__(self, symbol: str, cfg: SignalConfig = CONFIG.signals):
        self.symbol = symbol
        self.cfg = cfg
        self._prev_close: Optional[float] = None

    def generate(self, df: pd.DataFrame, forecast_result: dict) -> TradingSignal:
        """
        Parameters
        ──────────
        df              : OHLCV + all indicators (from compute_all_indicators)
        forecast_result : dict from TimesFMForecaster.forecast()

        Returns
        ───────
        TradingSignal
        """
        ind = get_latest_indicators(df)
        close = ind["close"]
        price_change_pct = ((close / self._prev_close) - 1) * 100 if self._prev_close else 0.0
        self._prev_close = close

        # ── Compute each component score ─────────────────────────────────────
        scores_raw = {
            "timesfm_forecast": _score_timesfm(forecast_result),
            "ema_trend":        _score_ema_trend(ind),
            "macd":             _score_macd(ind),
            "rsi":              _score_rsi(ind, self.cfg),
            "stoch":            _score_stochastic(ind, self.cfg),
            "bb_position":      _score_bb_position(ind),
            "obv_trend":        _score_obv_trend(ind),
            "cmf":              _score_cmf(ind),
        }

        weights = self.cfg.weights
        components: list[ComponentScore] = []
        composite = 0.0

        for name, (score, label) in scores_raw.items():
            w = weights.get(name, 0.0)
            weighted = score * w
            composite += weighted
            components.append(ComponentScore(
                name=name, score=score, weight=w, weighted=weighted, label=label
            ))

        composite = _clamp(composite)

        # ── Determine action ─────────────────────────────────────────────────
        threshold = self.cfg.min_signal_score
        if composite >= threshold:
            action = self.cfg.BUY
        elif composite <= -threshold:
            action = self.cfg.SELL
        else:
            action = self.cfg.HOLD

        # ── Risk levels (ATR-based) ───────────────────────────────────────────
        atr_pct = ind.get("atr_pct", 0.5) or 0.5
        stop_loss_pct   = round(atr_pct * 1.5, 3)
        take_profit_pct = round(atr_pct * 3.0, 3)

        return TradingSignal(
            timestamp           = datetime.now(timezone.utc),
            symbol              = self.symbol,
            action              = action,
            composite_score     = round(composite, 4),
            confidence_pct      = round(abs(composite) * 100, 1),
            components          = components,
            price               = close,
            price_change_pct    = round(price_change_pct, 4),
            forecast_prices     = forecast_result.get("point_forecast", np.array([])),
            forecast_return_pct = forecast_result.get("forecast_return_pct", 0.0),
            forecast_model      = forecast_result.get("model", "unknown"),
            forecast_confidence = forecast_result.get("forecast_confidence", 0.0),
            rsi                 = ind.get("rsi", np.nan),
            macd_hist           = ind.get("macd_hist", np.nan),
            bb_pct_b            = ind.get("bb_pct_b", np.nan),
            atr_pct             = atr_pct,
            cmf                 = ind.get("cmf", np.nan),
            stop_loss_pct       = stop_loss_pct,
            take_profit_pct     = take_profit_pct,
        )

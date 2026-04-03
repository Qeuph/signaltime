"""
config.py
─────────────────────────────────────────────────────────────────────────────
Central configuration for the TimesFM Signal Generator.
All tuneable parameters live here so nothing is hard-coded elsewhere.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    """Real-time data fetching parameters."""
    exchange: str = "binance"          # ccxt exchange ID
    timeframe: str = "1m"              # candle interval (1m = 1 minute)
    lookback_candles: int = 512        # rolling window kept in memory
    min_candles_required: int = 50     # minimum before any signal is issued
    poll_interval_seconds: float = 15  # how often to check for a new candle
    max_retries: int = 5               # connection retry limit
    retry_delay: float = 3.0          # seconds between retries


@dataclass
class TimesFMConfig:
    """Google TimesFM model configuration."""
    huggingface_repo_id: str = "google/timesfm-1.0-200m-pytorch"
    backend: str = "pytorch"           # "pytorch" | "jax"
    context_len: int = 512             # input context window
    horizon_len: int = 12              # steps to forecast (12 min ahead)
    per_core_batch_size: int = 32
    num_layers: int = 20
    use_positional_embedding: bool = False


@dataclass
class IndicatorConfig:
    """Technical indicator periods."""
    # Trend
    ema_fast_period: int = 12
    ema_slow_period: int = 26
    ema_signal_period: int = 9         # MACD signal line
    ema_long_period: int = 200         # Long-term trend filter

    # Momentum
    rsi_period: int = 14
    stoch_k_period: int = 14
    stoch_d_period: int = 3
    stoch_smooth_k: int = 3

    # Volatility
    bb_period: int = 20
    bb_std_dev: float = 2.0
    atr_period: int = 14

    # Volume / Sentiment
    obv_ema_period: int = 20           # OBV signal smoothing
    cmf_period: int = 20               # Chaikin Money Flow
    adl_ema_period: int = 20           # A/D Line smoothing


@dataclass
class SignalConfig:
    """Signal generation thresholds and weights."""
    # Overbought / Oversold
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stoch_overbought: float = 80.0
    stoch_oversold: float = 20.0

    # Confirmation threshold
    min_signal_score: float = 0.30     # score in [-1, +1]; |score| > this → trade

    # Component weights (must sum to 1.0)
    weights: dict = field(default_factory=lambda: {
        "timesfm_forecast": 0.35,      # model price forecast direction
        "ema_trend":        0.12,      # EMA crossover alignment
        "macd":             0.12,      # MACD histogram & crossover
        "rsi":              0.12,      # RSI momentum
        "stoch":            0.08,      # Stochastic %K/%D
        "bb_position":      0.08,      # Price vs Bollinger Band position
        "obv_trend":        0.07,      # OBV divergence / trend
        "cmf":              0.06,      # Chaikin Money Flow pressure
    })

    # Signal labels
    BUY: str = "BUY  ▲"
    SELL: str = "SELL ▼"
    HOLD: str = "HOLD ◆"


@dataclass
class DisplayConfig:
    """Terminal dashboard display settings."""
    refresh_rate: float = 1.0          # Rich Live refresh rate (Hz)
    history_length: int = 20           # Signal log rows to keep
    price_decimals: int = 4            # Default price decimal places
    forecast_sparkline_width: int = 30


@dataclass
class AppConfig:
    """Top-level config aggregating all sub-configs."""
    data: DataConfig = field(default_factory=DataConfig)
    timesfm: TimesFMConfig = field(default_factory=TimesFMConfig)
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    signals: SignalConfig = field(default_factory=SignalConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


# ── Default singleton ───────────────────────────────────────────────────────────
CONFIG = AppConfig()

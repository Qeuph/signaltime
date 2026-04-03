"""
timesfm_forecaster.py
─────────────────────────────────────────────────────────────────────────────
Wrapper around Google's TimesFM foundation model for time-series forecasting.

TimesFM is a pre-trained transformer that takes a time-series context and
returns point forecasts (and optional quantile forecasts).

Reference: https://github.com/google-research/timesfm

Pipeline
────────
  1. Feed the rolling close-price series as context (up to context_len bars).
  2. Receive `horizon_len` point forecasts (future minute close prices).
  3. Derive:
       forecast_direction  – net price change direction over horizon
       forecast_return_pct – expected % change from current price
       confidence          – quantile spread used as uncertainty proxy
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd

from config import TimesFMConfig, CONFIG

logger = logging.getLogger(__name__)

# ── Suppress noisy HuggingFace / JAX / PyTorch warnings ──────────────────────
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")


class TimesFMForecaster:
    """
    Lazy-loaded TimesFM wrapper.

    Usage
    ─────
        forecaster = TimesFMForecaster()
        forecaster.load()                   # downloads weights (~800 MB) on first call
        result = forecaster.forecast(df)
    """

    def __init__(self, cfg: TimesFMConfig = CONFIG.timesfm):
        self.cfg = cfg
        self._model = None
        self._loaded: bool = False
        self._load_error: Optional[str] = None

    # ── Public ─────────────────────────────────────────────────────────────────

    def load(self) -> bool:
        """
        Download (first time) and initialise the TimesFM model.
        Returns True on success, False if the model cannot be loaded
        (in which case forecasts will fall back to a momentum baseline).
        """
        if self._loaded:
            return True
        try:
            import timesfm  # noqa: F401 – deferred import to avoid slow startup

            logger.info("Loading TimesFM model: %s …", self.cfg.huggingface_repo_id)
            self._model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend=self.cfg.backend,
                    per_core_batch_size=self.cfg.per_core_batch_size,
                    horizon_len=self.cfg.horizon_len,
                    num_layers=self.cfg.num_layers,
                    use_positional_embedding=self.cfg.use_positional_embedding,
                    context_len=self.cfg.context_len,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id=self.cfg.huggingface_repo_id,
                ),
            )
            self._loaded = True
            logger.info("TimesFM model loaded successfully.")
            return True

        except ImportError:
            self._load_error = (
                "timesfm package not found. "
                "Install it with: pip install timesfm[torch]"
            )
        except Exception as exc:
            self._load_error = f"TimesFM load error: {exc}"

        logger.error(self._load_error)
        return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def forecast(self, df: pd.DataFrame) -> dict:
        """
        Generate a price forecast for the next `horizon_len` minutes.

        Parameters
        ──────────
        df : DataFrame with at least a 'close' column (latest row = most recent bar).

        Returns
        ───────
        {
            "point_forecast"       : np.ndarray of shape (horizon_len,)
            "quantile_forecasts"   : dict keyed by quantile level (may be empty)
            "forecast_direction"   : +1 (bullish) | -1 (bearish) | 0 (neutral)
            "forecast_return_pct"  : expected % price change over horizon
            "forecast_confidence"  : float in [0, 1]; higher = tighter quantile range
            "model"                : "timesfm" | "fallback"
        }
        """
        if self._loaded and self._model is not None:
            return self._run_timesfm(df)
        return self._run_fallback(df)

    # ── TimesFM inference ──────────────────────────────────────────────────────

    def _run_timesfm(self, df: pd.DataFrame) -> dict:
        """Run actual TimesFM inference."""
        close_prices = df["close"].dropna().values.astype(np.float32)

        # Truncate to model's context window
        max_ctx = self.cfg.context_len
        if len(close_prices) > max_ctx:
            close_prices = close_prices[-max_ctx:]

        # TimesFM expects a list of 1-D arrays
        forecast_input = [close_prices]
        # freq=0 → high-frequency (intraday); freq=1 → daily; freq=2 → weekly
        frequency_input = [0]

        try:
            point_forecast, quantile_forecast = self._model.forecast(
                forecast_input,
                freq=frequency_input,
            )
            # point_forecast shape: (1, horizon_len)
            pts = point_forecast[0]  # shape: (horizon_len,)
            current_price = close_prices[-1]

            # Direction: use the midpoint of the horizon
            mid_idx = len(pts) // 2
            end_price = pts[-1]
            net_change = end_price - current_price
            forecast_return_pct = (net_change / current_price) * 100

            direction = 0
            if abs(forecast_return_pct) > 0.02:  # filter micro-noise < 0.02%
                direction = 1 if forecast_return_pct > 0 else -1

            # Confidence from quantile spread (if available)
            confidence = self._compute_confidence(quantile_forecast, current_price)

            return {
                "point_forecast":      pts,
                "quantile_forecasts":  quantile_forecast,
                "forecast_direction":  direction,
                "forecast_return_pct": round(forecast_return_pct, 4),
                "forecast_confidence": round(confidence, 4),
                "model":               "timesfm",
            }

        except Exception as exc:
            logger.warning("TimesFM inference failed, using fallback: %s", exc)
            return self._run_fallback(df)

    def _compute_confidence(self, quantile_forecast, current_price: float) -> float:
        """
        Derive a confidence score [0, 1] from the quantile spread.
        A tight spread (low uncertainty) → high confidence.
        """
        try:
            if quantile_forecast is None or len(quantile_forecast) == 0:
                return 0.5
            qf = quantile_forecast[0]  # (horizon, num_quantiles)
            if qf.ndim < 2 or qf.shape[1] < 2:
                return 0.5
            q_low  = qf[:, 0].mean()   # lowest quantile
            q_high = qf[:, -1].mean()  # highest quantile
            spread_pct = abs(q_high - q_low) / (abs(current_price) + 1e-9) * 100
            # Map spread_pct to confidence: 0% spread → 1.0, 5%+ spread → 0.0
            confidence = max(0.0, 1.0 - (spread_pct / 5.0))
            return float(confidence)
        except Exception:
            return 0.5

    # ── Fallback ───────────────────────────────────────────────────────────────

    def _run_fallback(self, df: pd.DataFrame) -> dict:
        """
        Momentum-based price projection used when TimesFM is unavailable.
        Projects prices using a linear regression of the last N closes.
        """
        close = df["close"].dropna()
        n = min(30, len(close))
        if n < 5:
            pts = np.full(self.cfg.horizon_len, close.iloc[-1] if len(close) else np.nan)
            return {
                "point_forecast":      pts,
                "quantile_forecasts":  {},
                "forecast_direction":  0,
                "forecast_return_pct": 0.0,
                "forecast_confidence": 0.1,
                "model":               "fallback",
            }

        y = close.values[-n:].astype(float)
        x = np.arange(n)
        coeffs = np.polyfit(x, y, 1)       # linear fit
        slope, intercept = coeffs[0], coeffs[1]

        # Project forward
        future_x = np.arange(n, n + self.cfg.horizon_len)
        pts = slope * future_x + intercept
        current_price = close.iloc[-1]
        net_change = pts[-1] - current_price
        forecast_return_pct = (net_change / current_price) * 100
        direction = 1 if forecast_return_pct > 0.02 else (-1 if forecast_return_pct < -0.02 else 0)

        return {
            "point_forecast":      pts,
            "quantile_forecasts":  {},
            "forecast_direction":  direction,
            "forecast_return_pct": round(forecast_return_pct, 4),
            "forecast_confidence": 0.3,      # lower confidence for fallback
            "model":               "fallback",
        }

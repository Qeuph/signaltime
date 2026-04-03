"""
main.py
─────────────────────────────────────────────────────────────────────────────
TimesFM AI Signal Generator
────────────────────────────
Entry point for the automated forecasting pipeline.

Architecture
────────────
  main()
    ├─ prompt user for trading pair
    ├─ validate symbol on exchange
    ├─ load TimesFM model (background thread)
    ├─ bootstrap OHLCV data
    ├─ launch StreamingDataFetcher  (background thread)
    ├─ compute indicators on each new candle
    ├─ run TimesFM forecast
    ├─ generate composite signal (SignalEngine)
    └─ update Rich dashboard (main thread)

Press  Ctrl+C  to exit gracefully.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rich.console import Console
from rich.prompt import Prompt
from rich import print as rprint

from config import CONFIG
from data_fetcher import StreamingDataFetcher, validate_symbol, get_available_symbols
from indicators import compute_all_indicators
from timesfm_forecaster import TimesFMForecaster
from signal_engine import SignalEngine
from display import Dashboard

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[logging.FileHandler("signal_generator.log")],
)
logger = logging.getLogger(__name__)
console = Console()


# ══════════════════════════════════════════════════════════════════════════════
#  Startup banner
# ══════════════════════════════════════════════════════════════════════════════

BANNER = r"""
[bold cyan]
 ████████╗██╗███╗   ███╗███████╗███████╗███████╗███╗   ███╗
    ██╔══╝██║████╗ ████║██╔════╝██╔════╝██╔════╝████╗ ████║
    ██║   ██║██╔████╔██║█████╗  ███████╗█████╗  ██╔████╔██║
    ██║   ██║██║╚██╔╝██║██╔══╝  ╚════██║██╔══╝  ██║╚██╔╝██║
    ██║   ██║██║ ╚═╝ ██║███████╗███████║██║     ██║ ╚═╝ ██║
    ╚═╝   ╚═╝╚═╝     ╚═╝╚══════╝╚══════╝╚═╝     ╚═╝     ╚═╝
[/bold cyan]
[bold white]  AI Signal Generator  ·  Google TimesFM  ·  Real-Time 1-Minute OHLCV[/bold white]
[dim]  Indicators: EMA · MACD · RSI · Stochastic · Bollinger Bands · ATR · OBV · CMF · A/D[/dim]
"""


# ══════════════════════════════════════════════════════════════════════════════
#  Pipeline orchestrator
# ══════════════════════════════════════════════════════════════════════════════

class SignalPipeline:
    """
    Wires together all pipeline stages and coordinates execution.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.cfg = CONFIG

        # Components
        self.streamer    = StreamingDataFetcher(symbol, self.cfg)
        self.forecaster  = TimesFMForecaster(self.cfg.timesfm)
        self.engine      = SignalEngine(symbol, self.cfg.signals)
        self.dashboard   = Dashboard(symbol, self.cfg.display)

        # State
        self._model_ready       = threading.Event()
        self._model_load_error  = None
        self._running           = False
        self._signal_count      = 0

    # ── Lifecycle ───────────────────────────────────────────────────────────────

    def start(self):
        """Start model loading in background, then start data stream."""
        # Load TimesFM asynchronously so the stream can bootstrap in parallel
        model_thread = threading.Thread(
            target=self._load_model, daemon=True, name="timesfm-loader"
        )
        model_thread.start()

        # Register callback: called by StreamingDataFetcher on every new candle
        self.streamer.register_callback(self._on_new_candle)
        self.streamer.start()
        self._running = True

    def stop(self):
        self.streamer.stop()
        self._running = False

    # ── Model loading ───────────────────────────────────────────────────────────

    def _load_model(self):
        success = self.forecaster.load()
        if not success:
            self._model_load_error = self.forecaster.load_error
            logger.error("Model load failed: %s", self._model_load_error)
        self._model_ready.set()

    # ── Candle callback ────────────────────────────────────────────────────────

    def _on_new_candle(self, df: pd.DataFrame):
        """
        Called from the streamer thread on every new completed 1-minute candle.
        Runs the full indicator + forecast + signal pipeline.
        """
        min_required = self.cfg.data.min_candles_required
        if len(df) < min_required:
            logger.debug("Not enough candles yet (%d / %d)", len(df), min_required)
            return

        try:
            # 1. Compute all technical indicators
            df_enriched = compute_all_indicators(df, self.cfg.indicators)

            # 2. Run TimesFM forecast (or fallback if model not ready)
            forecast_result = self.forecaster.forecast(df_enriched)

            # 3. Generate composite trading signal
            signal = self.engine.generate(df_enriched, forecast_result)

            # 4. Update dashboard
            self._signal_count += 1
            self.dashboard.update(
                signal,
                candle_count=len(df),
                model_loaded=self.forecaster.is_loaded,
            )

            # Log to file
            logger.info(
                "[%s] %s | score=%.4f | price=%.6g | forecast_return=%.3f%% | model=%s",
                signal.timestamp.strftime("%H:%M:%S"),
                signal.action,
                signal.composite_score,
                signal.price,
                signal.forecast_return_pct,
                signal.forecast_model,
            )

        except Exception as exc:
            logger.error("Pipeline error: %s", exc, exc_info=True)
            self.dashboard.print_status(f"[red]Pipeline error: {exc}[/red]")


# ══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ══════════════════════════════════════════════════════════════════════════════

def prompt_trading_pair() -> str:
    """Interactively ask the user for a trading pair with validation."""
    rprint(BANNER)
    rprint(f"[dim]Exchange: [cyan]{CONFIG.data.exchange}[/cyan]  │  "
           f"Timeframe: [cyan]{CONFIG.data.timeframe}[/cyan]  │  "
           f"Lookback: [cyan]{CONFIG.data.lookback_candles} candles[/cyan][/dim]\n")

    # Show popular pairs as suggestion
    rprint("[dim]Popular pairs:[/dim]  BTC/USDT  ETH/USDT  SOL/USDT  BNB/USDT  XRP/USDT\n")

    while True:
        raw = Prompt.ask(
            "[bold cyan]Enter trading pair[/bold cyan]",
            default="BTC/USDT",
        ).strip()

        rprint(f"[dim]Validating [cyan]{raw}[/cyan] on {CONFIG.data.exchange} …[/dim]")
        try:
            canonical = validate_symbol(CONFIG.data.exchange, raw)
            rprint(f"[green]✓[/green] Symbol validated: [bold cyan]{canonical}[/bold cyan]\n")
            return canonical
        except ValueError as e:
            rprint(f"[red]✗ {e}[/red]\n")


def main():
    # ── Get trading pair ───────────────────────────────────────────────────────
    symbol = prompt_trading_pair()

    # ── Initialise pipeline ────────────────────────────────────────────────────
    pipeline = SignalPipeline(symbol)

    console.print(f"[dim]Bootstrapping data for [cyan]{symbol}[/cyan] …[/dim]")
    console.print(f"[dim]Loading TimesFM ([cyan]{CONFIG.timesfm.huggingface_repo_id}[/cyan]) in background …[/dim]")
    console.print("[dim]Press [bold]Ctrl+C[/bold] to exit.[/dim]\n")

    pipeline.start()

    # ── Wait for initial data ──────────────────────────────────────────────────
    timeout = 30
    waited  = 0
    while pipeline.streamer.get_df() is None and waited < timeout:
        time.sleep(0.5)
        waited += 0.5

    if pipeline.streamer.get_df() is None:
        console.print("[red]Failed to fetch initial data. Check your internet connection.[/red]")
        pipeline.stop()
        sys.exit(1)

    df0 = pipeline.streamer.get_df()
    console.print(
        f"[green]✓[/green] Data ready: [cyan]{len(df0)}[/cyan] candles loaded "
        f"| first={df0.index[0].strftime('%H:%M')} last={df0.index[-1].strftime('%H:%M')}\n"
    )

    # ── Trigger immediate first signal (don't wait for new candle) ─────────────
    pipeline._on_new_candle(df0)

    # ── Run live dashboard ─────────────────────────────────────────────────────
    try:
        with pipeline.dashboard.live_context() as live:
            while True:
                time.sleep(1)
                # Keep rendering even without new candles
                if pipeline.dashboard._latest_signal is not None:
                    live.update(pipeline.dashboard._render())
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        console.print("\n[bold cyan]TimesFM Signal Generator stopped.[/bold cyan]")
        console.print(f"[dim]Signals generated: {pipeline._signal_count}  │  "
                      f"Candles processed: {pipeline.streamer.candle_count}[/dim]")
        console.print(f"[dim]Full log: [cyan]signal_generator.log[/cyan][/dim]\n")


if __name__ == "__main__":
    # Python 3.10+ required for TimesFM
    if sys.version_info < (3, 10):
        console.print("[red]Python 3.10+ is required. Current: "
                      f"{sys.version_info.major}.{sys.version_info.minor}[/red]")
        sys.exit(1)

    main()

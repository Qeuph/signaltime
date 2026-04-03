"""
display.py
─────────────────────────────────────────────────────────────────────────────
Terminal dashboard powered by `rich`.

Layout (three-row grid)
───────────────────────
 ┌─ HEADER ─────────────────────────────────────────────────────────────────┐
 │  [Symbol]  [Price ±%]  [TimesFM model]  [candle count]  [timestamp]      │
 ├─ LEFT ──────────────────────────┬─ RIGHT ──────────────────────────────  │
 │  SIGNAL PANEL                   │  INDICATOR DASHBOARD                   │
 │  • Action (BUY/SELL/HOLD)       │  Trend: EMA, MACD                      │
 │  • Composite score              │  Momentum: RSI, Stochastic             │
 │  • Confidence bar               │  Volatility: BB, ATR                   │
 │  • Stop-Loss / Take-Profit      │  Volume: OBV, CMF, ADL                 │
 │  • Component breakdown          │                                         │
 ├─ FORECAST ──────────────────────┴─ SIGNAL LOG ───────────────────────────│
 │  TimesFM sparkline              │  Last N signals with timestamps        │
 └──────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import math
from collections import deque
from datetime import datetime, timezone
from typing import Optional, Deque

import numpy as np
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text
from rich import box

from config import DisplayConfig, CONFIG
from signal_engine import TradingSignal


# ── Colour palette ─────────────────────────────────────────────────────────────
BUY_COLOUR    = "bright_green"
SELL_COLOUR   = "bright_red"
HOLD_COLOUR   = "bright_yellow"
NEUTRAL       = "bright_white"
DIM           = "grey62"
ACCENT        = "cyan"
PRICE_UP      = "green"
PRICE_DOWN    = "red"
HEADER_BG     = "on grey11"


def _signal_colour(action: str) -> str:
    if "BUY"  in action: return BUY_COLOUR
    if "SELL" in action: return SELL_COLOUR
    return HOLD_COLOUR


def _pct_colour(v: float, invert: bool = False) -> str:
    if math.isnan(v): return DIM
    pos = v > 0
    if invert: pos = not pos
    return PRICE_UP if pos else PRICE_DOWN


def _fmt(v, decimals: int = 4, prefix: str = "") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "[dim]—[/dim]"
    return f"{prefix}{v:.{decimals}f}"


def _score_bar(score: float, width: int = 20) -> str:
    """Render a coloured ASCII bar for a score ∈ [−1, +1]."""
    filled = int(abs(score) * width)
    empty  = width - filled
    bar    = "█" * filled + "░" * empty
    colour = BUY_COLOUR if score >= 0 else SELL_COLOUR
    return f"[{colour}]{bar}[/{colour}]"


def _sparkline(values: np.ndarray, width: int = 32) -> str:
    """Render a Unicode block sparkline for an array of values."""
    if len(values) == 0:
        return "[dim]no forecast[/dim]"
    blocks = " ▁▂▃▄▅▆▇█"
    v_min, v_max = values.min(), values.max()
    rng = v_max - v_min or 1e-9
    chars = []
    for v in values:
        idx = int((v - v_min) / rng * (len(blocks) - 1))
        chars.append(blocks[idx])
    raw = "".join(chars)
    # Colour gradient: first half one colour, second half another
    mid = len(raw) // 2
    start_col = ACCENT
    end_col   = BUY_COLOUR if values[-1] >= values[0] else SELL_COLOUR
    return f"[{start_col}]{raw[:mid]}[/{start_col}][{end_col}]{raw[mid:]}[/{end_col}]"


# ══════════════════════════════════════════════════════════════════════════════
#  Panel builders
# ══════════════════════════════════════════════════════════════════════════════

def _build_header(signal: TradingSignal, candle_count: int, model_loaded: bool) -> Panel:
    price_col = PRICE_UP if signal.price_change_pct >= 0 else PRICE_DOWN
    price_sign = "+" if signal.price_change_pct >= 0 else ""
    model_badge = (
        f"[green]●[/green] TimesFM" if signal.forecast_model == "timesfm"
        else f"[yellow]◌[/yellow] Fallback"
    )
    ts = signal.timestamp.strftime("%Y-%m-%d  %H:%M:%S UTC")

    text = Text(justify="center")
    text.append("  ⬡  TIMESFM SIGNAL GENERATOR  ⬡  ", style=f"bold {ACCENT}")
    text.append(f"   {signal.symbol}   ", style="bold white")
    text.append(
        f"${signal.price:,.6g}  ({price_sign}{signal.price_change_pct:.3f}%)",
        style=f"bold {price_col}"
    )
    text.append(f"   │   {model_badge}   │   {candle_count} candles   │   {ts}  ",
                style=DIM)

    return Panel(text, style=HEADER_BG, box=box.HEAVY, padding=(0, 1))


def _build_signal_panel(signal: TradingSignal) -> Panel:
    colour = _signal_colour(signal.action)

    lines = Text()

    # ── Action ───────────────────────────────────────────────────────────────
    lines.append(f"\n  {signal.action}\n", style=f"bold {colour} on grey7")
    lines.append(f"\n  Score     ", style=DIM)
    lines.append(f"{signal.composite_score:+.4f}\n", style=f"bold {colour}")

    # Confidence bar
    lines.append(f"  Confidence  ", style=DIM)
    lines.append(_score_bar(signal.composite_score), style="")
    lines.append(f"  {signal.confidence_pct:.1f}%\n", style=f"bold {colour}")

    # Risk
    lines.append(f"\n  Stop-Loss   ", style=DIM)
    lines.append(f"-{signal.stop_loss_pct:.3f}%\n", style=SELL_COLOUR)
    lines.append(f"  Take-Profit ", style=DIM)
    lines.append(f"+{signal.take_profit_pct:.3f}%\n", style=BUY_COLOUR)

    # ── Forecast ─────────────────────────────────────────────────────────────
    lines.append(f"\n  ─── TimesFM Forecast ───\n", style=DIM)
    ret_col = BUY_COLOUR if signal.forecast_return_pct >= 0 else SELL_COLOUR
    sign = "+" if signal.forecast_return_pct >= 0 else ""
    lines.append(f"  Expected Δ  ", style=DIM)
    lines.append(f"{sign}{signal.forecast_return_pct:.3f}%\n", style=f"bold {ret_col}")
    lines.append(f"  Model conf  ", style=DIM)
    lines.append(f"{signal.forecast_confidence*100:.0f}%\n", style=ACCENT)

    if len(signal.forecast_prices) > 0:
        lines.append(f"\n  {_sparkline(signal.forecast_prices)}\n")

    # ── Component breakdown ──────────────────────────────────────────────────
    lines.append(f"\n  ─── Component Breakdown ───\n", style=DIM)
    for c in sorted(signal.components, key=lambda x: abs(x.weighted), reverse=True):
        bar_w = 10
        filled = int(abs(c.score) * bar_w)
        col = BUY_COLOUR if c.score >= 0 else SELL_COLOUR
        mini_bar = f"[{col}]{'█'*filled}{'░'*(bar_w-filled)}[/{col}]"
        lines.append(f"  {c.name:<18} ", style=DIM)
        lines.append(mini_bar)
        lines.append(f"  {c.score:+.2f}  wt={c.weight:.2f}\n", style=f"bold {col}")

    return Panel(lines, title=f"[bold {colour}]◈  SIGNAL[/bold {colour}]",
                 border_style=colour, box=box.ROUNDED, padding=(0, 1))


def _build_indicators_panel(signal: TradingSignal) -> Panel:
    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 1), expand=True)
    t.add_column("Name", style=DIM, width=18)
    t.add_column("Value", style=NEUTRAL, width=14)
    t.add_column("Note", style=DIM)

    def _row(name, value_str, note="", value_col=NEUTRAL):
        t.add_row(
            f"[{DIM}]{name}[/{DIM}]",
            f"[{value_col}]{value_str}[/{value_col}]",
            f"[{DIM}]{note}[/{DIM}]",
        )

    # Trend
    t.add_row(Text("── TREND ──", style=f"bold {ACCENT}"), "", "")
    _row("EMA Fast",   _fmt(signal.components[0].score, 4))   # placeholder
    # Use indicator values from signal object
    _row("RSI (14)",   _fmt(signal.rsi, 1),
         "oversold" if signal.rsi < 30 else ("overbought" if signal.rsi > 70 else "neutral"),
         BUY_COLOUR if signal.rsi < 30 else (SELL_COLOUR if signal.rsi > 70 else NEUTRAL))
    _row("MACD Hist",  _fmt(signal.macd_hist, 6),
         "bullish" if signal.macd_hist > 0 else "bearish",
         BUY_COLOUR if signal.macd_hist > 0 else SELL_COLOUR)

    # Volatility
    t.add_row(Text("── VOLATILITY ──", style=f"bold {ACCENT}"), "", "")
    _row("BB %B",      _fmt(signal.bb_pct_b, 3),
         "near lower" if signal.bb_pct_b < 0.2 else ("near upper" if signal.bb_pct_b > 0.8 else "mid"),
         BUY_COLOUR if signal.bb_pct_b < 0.2 else (SELL_COLOUR if signal.bb_pct_b > 0.8 else NEUTRAL))
    _row("ATR %",      _fmt(signal.atr_pct, 3) + "%",
         "high vol" if signal.atr_pct > 0.5 else "low vol")

    # Volume / Sentiment
    t.add_row(Text("── VOLUME/SENTIMENT ──", style=f"bold {ACCENT}"), "", "")
    cmf_col = BUY_COLOUR if signal.cmf > 0.05 else (SELL_COLOUR if signal.cmf < -0.05 else NEUTRAL)
    _row("CMF (20)",   _fmt(signal.cmf, 4),
         "accumulating" if signal.cmf > 0 else "distributing", cmf_col)

    # Component detail table
    t.add_row(Text("── COMPONENT SCORES ──", style=f"bold {ACCENT}"), "", "")
    for c in signal.components:
        col = BUY_COLOUR if c.score > 0.1 else (SELL_COLOUR if c.score < -0.1 else NEUTRAL)
        t.add_row(
            f"[{DIM}]{c.name[:18]}[/{DIM}]",
            f"[{col}]{c.score:+.3f}[/{col}]",
            f"[{DIM}]{c.label[:35]}[/{DIM}]",
        )

    return Panel(t, title=f"[bold {ACCENT}]📊  INDICATORS[/bold {ACCENT}]",
                 border_style=ACCENT, box=box.ROUNDED)


def _build_log_panel(history: Deque[TradingSignal]) -> Panel:
    t = Table(box=box.SIMPLE, show_header=True, padding=(0, 1), expand=True)
    t.add_column("Time (UTC)",   style=DIM,   width=10)
    t.add_column("Action",       width=10)
    t.add_column("Price",        width=14)
    t.add_column("Score",        width=8)
    t.add_column("Conf %",       width=8)
    t.add_column("Δ Forecast",   width=12)
    t.add_column("Model",        style=DIM, width=10)

    for sig in reversed(list(history)):
        col = _signal_colour(sig.action)
        ret_col = BUY_COLOUR if sig.forecast_return_pct >= 0 else SELL_COLOUR
        sign = "+" if sig.forecast_return_pct >= 0 else ""
        t.add_row(
            sig.timestamp.strftime("%H:%M:%S"),
            f"[bold {col}]{sig.action}[/bold {col}]",
            f"${sig.price:,.6g}",
            f"[{col}]{sig.composite_score:+.3f}[/{col}]",
            f"{sig.confidence_pct:.1f}%",
            f"[{ret_col}]{sign}{sig.forecast_return_pct:.3f}%[/{ret_col}]",
            sig.forecast_model,
        )

    return Panel(t, title=f"[bold white]📋  SIGNAL LOG[/bold white]",
                 border_style="grey30", box=box.ROUNDED)


# ══════════════════════════════════════════════════════════════════════════════
#  Dashboard
# ══════════════════════════════════════════════════════════════════════════════

class Dashboard:
    """
    Manages a Rich Live display for the signal generator.

    Usage
    ─────
        dash = Dashboard(symbol="BTC/USDT")
        with dash.live_context():
            # inside the loop:
            dash.update(signal, candle_count=300, model_loaded=True)
    """

    def __init__(self, symbol: str, cfg: DisplayConfig = CONFIG.display):
        self.symbol = symbol
        self.cfg = cfg
        self._console = Console()
        self._history: Deque[TradingSignal] = deque(maxlen=cfg.history_length)
        self._live: Optional[Live] = None
        self._latest_signal: Optional[TradingSignal] = None
        self._candle_count: int = 0
        self._model_loaded: bool = False

    def live_context(self) -> Live:
        self._live = Live(
            self._render(),
            console=self._console,
            refresh_per_second=self.cfg.refresh_rate,
            screen=True,
            transient=False,
        )
        return self._live

    def update(self, signal: TradingSignal, candle_count: int = 0, model_loaded: bool = True):
        """Push a new signal and refresh the display."""
        self._latest_signal = signal
        self._candle_count = candle_count
        self._model_loaded = model_loaded
        self._history.append(signal)
        if self._live:
            self._live.update(self._render())

    def print_status(self, message: str, style: str = "dim"):
        """Print a status line outside the live panel (before it starts)."""
        self._console.print(message, style=style)

    # ── Internal ───────────────────────────────────────────────────────────────

    def _render(self):
        if self._latest_signal is None:
            return Panel(
                "[cyan]Waiting for first signal…[/cyan]",
                title="TimesFM Signal Generator",
                box=box.HEAVY,
            )

        sig = self._latest_signal
        header   = _build_header(sig, self._candle_count, self._model_loaded)
        sig_pnl  = _build_signal_panel(sig)
        ind_pnl  = _build_indicators_panel(sig)
        log_pnl  = _build_log_panel(self._history)

        # Two-column middle section
        middle = Columns([sig_pnl, ind_pnl], equal=True, expand=True)

        from rich.console import Group
        return Group(header, middle, log_pnl)

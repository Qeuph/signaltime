# TimesFM AI Signal Generator

**Real-time AI-powered trading signals using Google's TimesFM Foundation Model.**

Streams live 1-minute OHLCV data, computes 9 technical indicators across 4 categories, feeds the price series to TimesFM for multi-step forecasting, and fuses everything into a scored BUY / SELL / HOLD signal with risk levels — all displayed in a live terminal dashboard.

---

## Architecture

```
  ┌──────────────────────────────────────────────────────────────────────────┐
  │                     TIMESFM SIGNAL PIPELINE                              │
  │                                                                          │
  │  Exchange (ccxt)                                                         │
  │       │ 1-min OHLCV                                                     │
  │       ▼                                                                  │
  │  StreamingDataFetcher  ──────────────────────────────────────────────   │
  │       │ DataFrame (512 rolling candles)                                  │
  │       ▼                                                                  │
  │  compute_all_indicators()                                                │
  │       │                                                                  │
  │       ├──  TREND      EMA (12/26/200) · MACD (12/26/9)                 │
  │       ├──  MOMENTUM   RSI (14) · Stochastic (14/3/3)                   │
  │       ├──  VOLATILITY Bollinger Bands (20,2σ) · ATR (14)              │
  │       └──  VOLUME     OBV · CMF (20) · A/D Line                        │
  │       │                                                                  │
  │       ▼                                                                  │
  │  TimesFMForecaster                                                       │
  │       │  close prices → TimesFM → 12-step point forecast               │
  │       │  (falls back to linear regression if model unavailable)         │
  │       ▼                                                                  │
  │  SignalEngine                                                            │
  │       │  weighted composite score ∈ [−1, +1]                           │
  │       │  ┌─ timesfm_forecast  35%                                       │
  │       │  ├─ ema_trend         12%                                       │
  │       │  ├─ macd              12%                                       │
  │       │  ├─ rsi               12%                                       │
  │       │  ├─ stoch              8%                                       │
  │       │  ├─ bb_position        8%                                       │
  │       │  ├─ obv_trend          7%                                       │
  │       │  └─ cmf                6%                                       │
  │       │                                                                  │
  │       ▼  BUY ▲ / SELL ▼ / HOLD ◆ + ATR-based Stop-Loss / Take-Profit  │
  │                                                                          │
  │  Rich Terminal Dashboard  (live updating)                                │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

## Installation

### 1. Python version

Python **3.10 or newer** is required (TimesFM dependency).

```bash
python --version   # must be ≥ 3.10
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate.bat       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `timesfm[torch]` pulls in PyTorch (~2 GB). If you have a GPU and want JAX:
> ```bash
> pip install timesfm[jax]
> ```
> Then set `backend = "jax"` in `config.py → TimesFMConfig`.

### 4. First-run model download

On the first run, TimesFM downloads its weights from Hugging Face Hub (~800 MB):
```
google/timesfm-1.0-200m-pytorch
```
This is automatic — no HF account required.  Weights are cached in `~/.cache/huggingface/`.

---

## Usage

```bash
python main.py
```

You will be prompted:
```
Enter trading pair [BTC/USDT]:
```

Type any valid pair, e.g. `ETH/USDT`, `SOL/USDT`, `BNB/USDT`, `XRP/USDT`, or just press **Enter** for BTC/USDT.

Press **Ctrl+C** to exit cleanly.

---

## Configuration

All settings are in `config.py`.  Key tuneable parameters:

| Parameter | Default | Description |
|---|---|---|
| `data.exchange` | `"binance"` | Any ccxt exchange ID |
| `data.lookback_candles` | `512` | Rolling candle window |
| `timesfm.horizon_len` | `12` | Forecast steps (minutes) |
| `timesfm.backend` | `"pytorch"` | `"pytorch"` or `"jax"` |
| `signals.min_signal_score` | `0.30` | Score threshold for BUY/SELL |
| `signals.weights` | see config | Per-component weight dict |

---

## File Structure

```
timesfm_signals/
├── main.py                # Entry point & pipeline orchestration
├── config.py              # All configuration (dataclasses)
├── data_fetcher.py        # Real-time OHLCV streaming via ccxt
├── indicators.py          # Technical indicators (pure numpy/pandas)
├── timesfm_forecaster.py  # Google TimesFM model wrapper
├── signal_engine.py       # Composite signal scoring
├── display.py             # Rich terminal dashboard
├── requirements.txt       # Python dependencies
└── signal_generator.log   # Auto-created runtime log
```

---

## Indicator Reference

| Category | Indicator | Column(s) |
|---|---|---|
| Trend | EMA 12/26/200 | `ema_fast`, `ema_slow`, `ema_long` |
| Trend | MACD (12,26,9) | `macd`, `macd_signal`, `macd_hist` |
| Momentum | RSI (14) | `rsi` |
| Momentum | Stochastic (14,3,3) | `stoch_k`, `stoch_d` |
| Volatility | Bollinger Bands (20, 2σ) | `bb_upper`, `bb_mid`, `bb_lower`, `bb_pct_b`, `bb_width` |
| Volatility | ATR (14) | `atr`, `atr_pct` |
| Volume | OBV + EMA signal | `obv`, `obv_signal`, `obv_trend` |
| Volume | CMF (20) | `cmf` |
| Volume | A/D Line + EMA | `adl`, `adl_signal`, `adl_trend` |

---

## Notes

- **No API key needed** – all data fetched from public exchange endpoints via ccxt.
- **TimesFM fallback** – if the model fails to load (e.g. no internet), a linear regression projection is used automatically with reduced confidence.
- **Not financial advice** – this is an educational engineering project. Do not trade real funds based on automated signals without additional validation and risk management.
- All signals are logged to `signal_generator.log` with timestamps for back-analysis.

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `timesfm` not found | `pip install timesfm[torch]` |
| Symbol not found | Check exchange: `python -c "import ccxt; e = ccxt.binance(); e.load_markets(); print([s for s in e.markets if 'USDT' in s][:20])"` |
| Slow model load | First run downloads ~800 MB – wait 2–5 min depending on connection |
| `torch` CUDA errors | Set `backend = "cpu"` in `config.py` or install CPU-only torch |
| Rate limit errors | Increase `poll_interval_seconds` in `DataConfig` |

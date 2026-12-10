# 📈 MarketFormer: US Stock Forecasting

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FinBERT](https://img.shields.io/badge/NLP-ProsusAI%2FFinBERT-FFD21E)](https://huggingface.co/ProsusAI/finbert)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Predicts the distribution of each stock's price **1, 5, and 20 trading days ahead** (10 / 25 / 50 / 75 / 90% quantiles) for the ~500 most liquid US stocks, including the 100 stocks with Google Trends coverage, alongside a **5-minute intraday** model and **FinBERT news-outcome** model.
Data comes from the [yadavsaurabh](https://huggingface.co/yadavsaurabh) Hugging Face datasets.

## 👥 Authors & Academic Context

- **Authors:** **Aryan Vora**, **Saurabh Kumar Yadav**, **Ritika Rajak**
- **Program:** Academic Project for the Minor in Applied Machine Learning, School of Electronics Engineering, **Kalinga Institute of Industrial Technology (Deemed to be University)**
- **Supervisor:** Prof. Pravin Kumar Samanta, Assistant Professor (II), School of Electronics Engineering

## Table of Contents

- [What the model looks at](#what-the-model-looks-at)
- [Leakage guards](#leakage-guards)
- [Data gaps (checked)](#data-gaps-checked)
- [Usage](#usage)
- [What to expect](#what-to-expect)
- [Intraday model (5-minute bars)](#intraday-model-5-minute-bars)
- [Combined forecast (make forecast)](#combined-forecast-make-forecast)
- [Project](#project)
- [License](#license)

## What the model looks at

| Signal | How |
|---|---|
| **Its own trend** | 256 trading days (~1 year) of 41 daily features per stock: returns, gaps, intraday range, volume shocks, 5–250 day momentum, distance to 52w high/low, MA20/50/200, RSI, volatility regime, beta and residual return vs SPY, max/min daily move, dividend and split flags. A patch-Transformer reads them as 32 tokens of 8 days each, plus a high-resolution token for the last 5 days. |
| **Peers / sector** (AMD → NVDA) | A cross-sectional Transformer: every stock and 24 sector/asset ETFs (SMH, XLK, KRE, XBI, TLT, GLD, …) on the same day attend to each other. A learned per-stock embedding lets it discover who moves with whom and who leads whom. |
| **Similar patterns in history** | Analog retrieval: the shape of each stock's last 64 days is matched against ~650k historical paths of all 527 assets since 1990. The 64 nearest analogs' *subsequent* returns (mean, spread, % up) are fed to the model. A neighbour is eligible only if its outcome was already known on the query date, so the retrieval is leak-free. |
| **Market regime / macro** | A separate encoder over 83 daily series: S&P/Nasdaq/Russell/SOX, VIX and VVIX, the 3m–30y yield curve, the dollar and FX, oil, gold, copper, natgas, Europe and Asia indices, BTC and ETH, breadth (% above the 50/200-day MA, advance/decline, new highs and lows), cross-sectional dispersion, and calendar effects (day-of-week, turn-of-month, options-expiry week, quarter end). It conditions every stock (FiLM) and is a token in the cross-attention. |
| **Search interest** | Google Trends for the 100 most-traded stocks: trailing z-score and 1- and 4-week change, plus an availability flag. Each week only becomes visible 10 days after it starts, which mimics the real publishing delay. |

The model predicts **volatility-scaled returns**: forward log return ÷ (trailing 60-day daily vol × √h). It's trained with pinball (quantile) loss plus a cross-sectional correlation loss that rewards ranking stocks correctly on each day. Prices are reconstructed as `close × exp(quantile × vol × √h)`.

Default size is ~22M parameters (d_model 384; 4 temporal, 3 market and 4 cross-sectional layers).

## Leakage guards
- Every feature on day t uses data up to the US close of day t. Futures, FX and crypto bars close after 16:00 ET, so they're lagged one day.
- Feature normalization statistics come from the training period only.
- Train / val / test are split by time: train 1998–2018, val 2019–2021, test 2022–Sep 2026. A 20-day purge at each boundary keeps target windows from overlapping.

## Data gaps (checked)
- **Prices:** one missing day in the whole panel (FISV, 2025-11-12). The only calendar gaps are real market closures (9/11, Ford funeral, Hurricane Sandy). Stocks listed recently (CBRS, SPCX, SKHY in 2026) are masked until they have 20 days of history. 18 one-bar Yahoo glitch spikes were removed.
- **Trends:** LITE, GEV, CRWV, IREN and BMNR have whole 5-year windows missing. Several young names (CRDO, ASTS, ALAB, NBIS, CRWV, BMNR) are 83–92% zeros. Both cases are handled by the availability flag.
- **Survivorship:** the dataset only contains symbols that trade today, so delisted companies are absent. Absolute backtest returns are therefore optimistic. Compare against the baselines instead.

## Usage
```bash
make setup     # once: venv + deps
make data      # download + panel + features + analogs (~5 min, already done)
make train     # trains run "main"; Ctrl-C to stop (saves), `make train` again to resume
make eval      # val/test report vs baselines -> runs/main/report.md, test_plots.png
make predict                        # LIVE: fetch newest Yahoo bars, forecast the 100 trended stocks
make predict ARGS="NVDA AMD TSLA"
make predict ARGS="--top 15"        # biggest predicted 5-day up/down moves across all 500
make predict ARGS="--intraday NVDA" # during market hours: use the live price as today's close (provisional)
make predict-offline                # no download: as of the HF snapshot's last day
make eval RUN=v2,v2s1,main          # ensemble: average several runs' forecasts (also works for predict)
.venv/bin/python src/predict.py --date 2025-04-07 NVDA   # what the model would have said on a past date
```

### Live prediction
`make predict` downloads ~4 months of daily bars for the 527 symbols and 33 macro series, using the same yfinance call as `stock_dataset_fetcher` (`auto_adjust=False`). It appends the trading days the HF snapshot doesn't have yet and forecasts from the most recent close. It takes about 50 s. It's safe to run while training (it uses about 1 GB).
- **Same inputs as training:** features are recomputed over the last ~950 days with the frozen training normalisation (`data/norm_stats.npz`, `data/analog_stats.npz`). On the snapshot's own days, this reproduces the stored training features to fp16 precision, and live/offline forecasts agree to the cent.
- **Splicing:** Yahoo re-bases "Adj Close" after every dividend or split. Fresh prices are rescaled to the snapshot at the last shared day, so returns stay continuous. If Yahoo's history disagrees with the snapshot by more than 1% on any shared day, the symbol is listed as a warning.
- **Market hours:** while the market is open, today's unfinished bar is ignored unless you pass `--intraday`. With it, the partial-day volume is extrapolated to a full session and the output is marked provisional. The daily range is still incomplete, so the post-close forecast is the real one.
- **Trends:** Google Trends can't be fetched quickly because of rate limits, so the snapshot's last weekly value is carried forward for up to 3 weeks, the same staleness limit used in training. After that the model sees "no trends data" and prints a warning. Run `make refresh` once you've re-uploaded the dataset with the fetcher.
- **Universe:** the stock list is frozen in `data/universe.txt`, because the model's per-stock embeddings depend on it. `make refresh` keeps the same list. Delete the file only when you intend to retrain from scratch.

### Training controls
```bash
.venv/bin/python -u src/train.py                        # train / resume run "main"
.venv/bin/python -u src/train.py --hours 20             # auto-stop (and save) after 20h
.venv/bin/python -u src/train.py --run big --d-model 512 --temporal-layers 6 --cross-layers 6
.venv/bin/python -u src/train.py --run main --fresh     # wipe the run and restart
```
- Ctrl-C finishes the current step, saves `runs/<run>/last.pt` and exits. A second Ctrl-C forces quit; you lose at most 200 steps.
- `best.pt` is the checkpoint with the best validation rank IC. Validation runs at the end of each epoch.
- Early stopping triggers after 6 validations without improvement.
- Every hyperparameter in `config.py` (`TrainConfig`, `ModelConfig`) can be overridden from the command line, e.g. `--lr 2e-4 --stocks-per-date 256 --dates-per-batch 2`.
- On resume, the architecture is taken from the checkpoint. To change size, use a new `--run` name.
- The log is in `runs/<run>/log.jsonl`. Watch `batch-IC` in training, and `rank-IC` at validation, which is what matters.

### Speed and memory (measured on this 8 GB M1)
- Defaults: fp16 mixed precision, 2 dates × 320 assets per step. That runs at **~1.45 s/step, ~65 min per epoch** (2,631 steps), plus ~2 min of validation. The GPU uses ~4.6 GB.
- Early stopping usually ends training well before the 30-epoch cap. Budget roughly 12–30 h.
- Apple GPUs share RAM with the CPU, and once GPU tensors spill to swap, MPS throughput collapses (a stalled job is the symptom). Close browsers and video while training. If memory pressure in Activity Monitor goes yellow or red, use `--stocks-per-date 256`.
- `--checkpointing true` saves memory but is ~5× slower on MPS. Use it only for much bigger models.
- Turning fp16 off (`--amp false`) is ~2.5× slower.

## What to expect
Daily stock returns are mostly noise. A rank IC of 0.02–0.05 with a directional hit rate of 51–54% is a *good* result, and it's the range professional quant signals live in. The model's 80% intervals should contain the realised price about 80% of the time. If the test IC is near zero, the model has learned nothing beyond the baselines. `report.md` makes that comparison explicit.


## Intraday model (5-minute bars)

A second model that answers "where is this stock going in the next 15 minutes to the close, how high or low will it get in the next hour, and when?"

**Data:** Alpaca's free market-data API, consolidated (SIP) 5-minute bars for the same 527 symbols from Jan 2016 to now (about 110M regular-session bars), plus VIXY, UUP and USO as intraday volatility, dollar and oil proxies. Keys are read from `ALPACA_KEY_ID` / `ALPACA_SECRET_KEY` or `~/.config/mlsp/alpaca.env`, never from the repo.

**Inputs per stock:** the last 156 five-minute bars (2 sessions). Each bar carries:
- its return, body, range and close location
- volume vs the normal volume for that time of day
- distance from the day's open, running high, running low and exact VWAP
- the overnight gap
- cumulative volume
- average trade size vs normal (a proxy for institutional flow)

On top of that, the stock gets its daily-model features as of the previous close, and the market gets proxy-ETF moves, breadth and the previous close's macro picture. All stocks and ETFs at the same moment attend to each other, as in the daily model.

**Outputs:**
- return ranges at +15m, +30m, +1h, +2h and to the close
- quantiles of the highest high and lowest low over the next hour
- a probability for each 5-minute bucket of when the high and the low happen

**Split:** train 2016–2023, choose checkpoints on 2024, test on 2025–now. Training arrays are memory-mapped from `data/intra/` (~6 GB), so RAM use stays low.

```bash
make intra-data                      # download + build (first time ~4.5 h; already scheduled)
make intra-train                     # ~19 h full schedule; Ctrl-C saves, run again to resume
make intra-eval                      # val/test report incl. baselines and the "big move" study
make intra-predict ARGS="NVDA AMD"   # live during market hours
make intra-predict ARGS='--at "2026-10-02 11:00" NVDA'   # replay a past moment vs what happened
```

**Baselines the model must beat** (all in `intra_report.md`):
- "no change" for price error
- 30-minute reversal and momentum rules for ranking
- the typical high/low for that time of day
- the time-of-day distribution for when the high/low happens. It's U-shaped: extremes cluster at the start and end of the hour, which is what a random walk does.

**The "big move" study:** after a stock moves more than 2σ in 30 minutes, how often does it reverse within the hour, and does the model know when it won't?

**Live data:** the free plan's consolidated data is 15 minutes delayed. `intra-predict` bridges the gap with real-time IEX bars, whose volume is rescaled to consolidated volume using each stock's ratio earlier that day. When the market is closed, it replays the last session at 14:00 and shows the actual outcome next to the forecast.

### News features (intraday)
Benzinga articles via Alpaca's news API (2016 → now), tagged with the stocks they mention.
- **Sentiment:** each headline is scored with FinBERT (`ProsusAI/finbert`) as P(positive) − P(negative).
- **When an article counts:** only from 1 minute after its original publish time (`created_at`). The API filters on `updated_at`, so the publish time must be used to avoid leakage. Pre-market, after-hours and weekend articles go into the next session's overnight bucket.
- **Weighting:** articles tagging many stocks (roundups, "top movers" lists) count 1/√(#stocks).
- **Per stock and bar:** article counts in the last 5 min, 30 min and 2 h; overnight count; today's count; today vs the stock's 20-day norm; time since the last article; recent / today / latest sentiment.
- **Market-wide:** news intensity and tone.

```bash
make news-data                                  # fetch + score + build data/intra/news.npy
make intra-train IRUN=intra_news                # new runs use the news features by default
make intra-eval IRUN=intra_news                 # the big-move study is also split into WITH news / NO news
```
Runs trained before the news features existed (`intra`) keep working unchanged and can be ensembled with news runs.

### News-reading model (FinBERT fine-tuned on outcomes)
`src/news_labels.py` builds about 790k (article, stock) pairs, each labelled with what the stock did *after* the article became visible. Moves are relative to SPY and measured in the stock's normal-move units:
- **imm:** the next 30 minutes, or for overnight news the gap from the previous close to 09:35
- **drift:** from there to the close
- **nextday**

`src/news_model.py` fine-tunes FinBERT on headline + summary plus the pre-article move and context, and compares it with plain FinBERT sentiment.

**Key finding:** during market hours Benzinga headlines are already priced in. Sentiment lines up best with the move 5–15 minutes *before* publication, and almost not at all afterwards. The only strong predictive case is overnight news → the opening gap (plain FinBERT: IC 0.15, 60% direction on strong headlines).

```bash
python src/news_labels.py && python src/news_model.py train && python src/news_model.py eval
```

### Extra intraday feature blocks
Each is a separate file in `data/intra/`, appended after the news features. Older runs keep working.

| Block | Source | What |
|---|---|---|
| `extra_price` (17) | 5-min bars | same-time-of-day seasonality (prior 1/5/20/40 sessions), overnight vs daytime returns over 1/5/21 days, daytime-reversal frequency, first-30-minute move |
| `extra_events` (14) | Benzinga headlines (regex) | upgrades/downgrades/initiations, price-target raises/cuts and gap to price, EPS & sales surprise, earnings day, days since/to earnings, guidance count & tone |
| `extra_daily` (17) | FINRA, CBOE, Wikipedia, ALFRED, Fed | short-volume ratio, short interest (by publication date), Wikipedia attention, VIX term structure / SKEW / VVIX, macro-release and FOMC days |

All of them use only information public at the time. Examples:
- short interest counts from settlement + 8 business days
- Wikipedia page views from the previous UTC day
- events from 1 minute after publication

```bash
make alt-data          # FINRA short volume + short interest, CBOE, macro calendar, Wikipedia (~1 h)
make intra-features    # rebuild news + extra blocks
make intra-train IRUN=intra_full     # new runs use every block by default
```
Not included yet:
- **SEC insider trades:** SEC requires a contact email in the User-Agent.
- **Per-stock options implied volatility:** no free source goes back to 2016; ThetaData is about $80 for a month of downloads.


## Combined forecast (`make forecast`)
One command, three models, each used only where it has a measured edge. The test covers Jan 2025 → Sep 2026: never used for training, and never used to choose between models (that was done on 2024).

| Part | Model | Test result (2025–26) |
|---|---|---|
| Next 15 min / 30 min / 1 h / 2 h / close + next-hour high/low | `intra_news2` (5-min bars + news) | rank IC 0.035 / 0.024 / 0.019 / 0.015 / 0.021 (t = 18.6 at 15m) |
| Opening move from overnight & pre-market news | `news_model` (FinBERT fine-tuned on outcomes) | IC 0.165 (plain FinBERT 0.089); direction right 64% on the strongest 20% of calls |
| Next 1 / 5 / 20 trading days | `daily_full` + `daily_full_s1` (2016–2023 training, all sources) | rank IC 0.036 / 0.070 / 0.120; 20-day direction right 68% on the strongest calls |

```bash
make forecast ARGS="NVDA AMD AAPL"     # one row per stock, all horizons
make forecast ARGS="--top 15"          # strongest 5-day calls, up and down, across ~500 stocks
python src/forecast.py --at "2026-10-02 11:00" NVDA     # replay the intraday part at a past moment
```

**What we learned getting here:**
- **Recency matters most for the daily model.** Daily models trained on 1998–2018 scored only 0.011–0.014 on 2025–26. The same architecture trained on 2016–2023 (no extra data) scored 0.030 / 0.060 / 0.093.
- **The extra sources add 15–30% on top** at the daily horizons, and nothing intraday. The extra sources are insiders, short interest/volume, analyst/earnings events, Wikipedia, VIX structure and the calendar.
- **No leak in the extra inputs.** Blanking them, or shifting them a day later, leaves performance essentially unchanged.
- **During market hours, news is priced before Benzinga publishes it.** Only overnight news → the opening gap is predictable.

**Live data:** the daily model's extra inputs for days after the archive are rebuilt from live data with the same code as the archive. On archived days they match the stored values for 99.96% of entries. Run `make alt-data` daily for fresh short-interest / Wikipedia / insider data.

**Caveats:**
- The universe is today's most liquid stocks (survivorship bias), so long/short backtest Sharpes are flattering. The relative comparisons above are fair.
- 2025–26 is one market regime. Plan to retrain on recent years periodically.

## Project

An Academic Project for the Minor in Applied Machine Learning at the School of Electronics Engineering, Kalinga Institute of Industrial Technology (Deemed to be University). It was done under the guidance of Prof. Pravin Kumar Samanta, Assistant Professor (II), School of Electronics Engineering.

**Authors:** **Aryan Vora**, **Saurabh Kumar Yadav**, **Ritika Rajak**.

The price and Google Trends datasets were built with [stock-dataset-fetcher](https://github.com/yadavsaurabh1/stock-dataset-fetcher).

## License

[GPL-3.0](https://www.gnu.org/licenses/gpl-3.0)

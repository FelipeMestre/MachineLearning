# Forecasting grocery demand in Ecuador — Favorita store sales

Forecast 16 days of daily sales for **1,782 time series** (54 stores × 33 product families) of Corporación
Favorita, one of Ecuador's largest supermarket chains, using the data of the Kaggle competition
[Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

The project follows the full workflow: cleaning, seasonality analysis, leakage-safe feature engineering and
selection, a comparison of models from naive forecasts to neural networks (following *Hands-On Machine Learning*,
Géron, ch.15), and a rolling-origin backtest to choose the final model.

![Final forecast](images/final_forecast.png)

## Results

Mean RMSLE over a **rolling-origin backtest of five 16-day windows** (August 2016 and May–July 2017) that were
never used to select features or compare models:

| Model | Backtest RMSLE | vs seasonal naive |
|---|---|---|
| Seasonal naive (repeat last week) | 0.536 | — |
| LightGBM, lags ≥ 16 days | 0.390 | -27% |
| LightGBM + XGBoost, two views (4 models) | 0.383 | -28.5% |
| + cross-series and promotion-history features | 0.382 | -28.7% |
| + recursive per-family models (7 models) | 0.3791 | -29.3% |
| **+ sequence-to-sequence GRU (final, 8 models)** | **0.3783** | **-29.4%** |

Each row beats the one above it in all five windows. On a single holdout (2017-07-31 → 08-15) the other model
families scored: SARIMA(0,1,1)(0,1,1)₇ 0.509 (150-series sample), ridge 0.512, GRU 0.446, WaveNet 0.436. On the
backtest, the sequence-to-sequence GRU alone scores 0.393, the best neural network of the project.

Lower is better; the metric is RMSLE, the competition metric. Every number comes from forecasting days the model
never saw, with models trained only on data available at the forecast origin.

**Kaggle public leaderboard (submitted 2026-12-04):** the final model scores **0.37341** with the 2017-08-16
promotions repaired, and 0.38434 with the promotions as Kaggle ships them (see point 4 below).

## What makes this project interesting

**1. The data hides missing values as zeros, twice.**
Stores are closed on Jan 1 and Dec 25 and report zero sales; those days are flagged instead of being treated as
demand. More surprisingly, **ten product families were not recorded for whole months** (all of 2013 and several
months of 2014–2015), and three more were only partly loaded. PRODUCE, 16% of sales, drops to 0.1% in exactly
those months. Detecting this raised the measured strength of the weekly seasonality from 0.59 to 0.86 and of the
yearly one from 0.34 to 0.71: the gaps were drowning the real signal.

![Recording gaps](images/recording_gaps.png)

**2. Hypotheses were tested, not assumed.**
The oil price correlates with sales at −0.71, a tempting "economic driver" for an oil-exporting country. But the
correlation only exists between the *levels* of two opposite trends; month-to-month changes show nothing. The
model agreed: adding oil features made the out-of-time error worse, so they were dropped. A final test gave oil
every advantage: added to the winning models, even the *actual* oil price of each forecast day (which Kaggle ships
and the top notebooks use) left the backtest unchanged (0.3791 without oil, 0.3798 with it), because over 16 days
oil moves a few percent while grocery demand does not react. The 2016 earthquake got the same test: masking the
month of donations from training made every model worse (0.3807), because that month also held Mother's Day 2016,
and the models then missed Mother's Day 2017. The same discipline
corrected two of my own assumptions: the payday effect is asymmetric (days 1–5 of the month sell +20%, the
mid-month payday does nothing), and school supplies peak twice a year because Ecuador has two school calendars.

![Payday effect](images/payday_effect.png)

**3. No leakage, by construction and by test.**
The forecast is made on 2017-08-15 for 16 days. Every feature built from past sales is either lagged ≥ 16 days or
computed from data up to the forecast origin; assertions in the notebooks check it. Feature selection, model
comparison and the final choice all use time-based validation, never a random split.

This is a deliberate trade-off against the leaderboard. Kaggle ships the oil price for the 16 test days, and the
best public notebooks use it: in a real forecast nobody knows next week's oil price, so this project does not.

**4. Learning from what already works.**
I read the code of the top public notebooks of the competition. The best ones with their own models score about
0.380 on the public leaderboard (the very top of the leaderboard is blends of other people's submissions tuned on
the leaderboard itself, or accounts probing it). Their key ideas, each re-tested here on the same backtest before
being adopted: one model per product family run recursively one day at a time, an ensemble of the same model
with different history lengths, specific holiday flags (Christmas, Mother's Day, football), a 21-day zero rule,
and cross-series features (what the same family does in the rest of the chain). Reading their code also turned up
something to check: the first test day (2017-08-16) has 1.9× the usual promotions in 47 of 54 stores, an isolated
one-day spike unlike any promotion campaign in the training data. Replacing that day's promotions with the median of
the same weekday one and two weeks around it improved the leaderboard score from 0.38434 to 0.37341, more than
any modeling change in the project: reading the data mattered more than another model.

**5. Debugging what the metrics said.**
Two examples documented in the notebooks:
- A single-group ablation said the lag features were useless. They were not: they are redundant with the rolling
  means, so removing either one alone barely hurts. Backward elimination fixed the selection.
- The direct neural networks first scored worse than a linear model. The error-by-horizon chart spiked on day 7:
  the training windows all started on a Friday while the forecast started on a Sunday, so the network mapped each
  output step to the wrong weekday. Aligning the weekdays took the GRU from 0.57 to 0.45.

![Model comparison](images/model_comparison.png)

## Notebooks

| Notebook | What it does |
|---|---|
| [project_summary](project_summary.ipynb) | **Start here.** The whole project in one notebook: the case, the data, features, seasonality, models and tests, mostly as charts |
| [00_data_structure](00_data_structure.ipynb) | The business problem, the raw files and how they join, and how oil relates to sales by chain, region, store and family, read against Ecuador's 2014–2017 crisis |
| [01_data_cleaning](01_data_cleaning.ipynb) | Calendar gaps, store closures and openings, recording gaps, oil imputation, holiday transfers per store |
| [02_seasonality_analysis](02_seasonality_analysis.ipynb) | MSTL decomposition (weekly + yearly), paydays, holidays, per-family calendars, the oil trap, ADF and ACF/PACF |
| [03_feature_engineering](03_feature_engineering.ipynb) | Horizon-safe features, leakage assertions, backward group elimination and permutation importance |
| [04_models](04_models.ipynb) | Naive, SARIMA, ridge, LightGBM (two views), GRU and WaveNet with direct and autoregressive multi-step strategies |
| [05_backtest_and_final_forecast](05_backtest_and_final_forecast.ipynb) | Rolling-origin backtest of hyperparameter configurations and XGBoost; first final forecast |
| [06_iteration2_and_final_forecast](06_iteration2_and_final_forecast.ipynb) | Ideas from the top Kaggle notebooks tested on the same backtest; final forecast and submission files |
| [07_oil_experiment](07_oil_experiment.ipynb) | The winning models retrained with oil, known at the origin and as an oracle of the forecast days |
| [08_seq2seq_rnn](08_seq2seq_rnn.ipynb) | Sequence-to-sequence GRU, alone and added to the ensemble; final forecast and submission files |
| [09_earthquake_experiment](09_earthquake_experiment.ipynb) | The winning models retrained with the April 2016 earthquake masked and imputed |

Shared modeling code lives in [`favorita.py`](favorita.py), so the backtest and the final forecast run exactly the
models compared in `04`.

## Reproduce

```bash
kaggle competitions download -c store-sales-time-series-forecasting -p data
unzip data/store-sales-time-series-forecasting.zip -d data
```

Then run the notebooks in order (Python 3.11, pandas 3, LightGBM 4.7, statsmodels 0.15, TensorFlow 2.21).
`03`, `05` and `06` take about 20, 70 and 90 minutes on a laptop CPU (`06` caches its backtest forecasts); `08`
and `09` take about 1 and 2 hours. From `08` on, every trained model is saved under `data/models` and reused, so a
rerun trains nothing.

On macOS, import TensorFlow before pandas (the notebooks do it by importing `favorita` first): loading pyarrow
first made the first Keras `fit` hang.

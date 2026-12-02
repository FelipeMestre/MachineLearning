# Favorita store sales forecasting

Objective: a portfolio forecasting project on Kaggle "Store Sales - Time Series Forecasting", evaluated with Géron ch.15 concepts.
Branch: claude/forecast-projects-check-f92a1a · Delivery: ask-on-risk · Runner: executed notebooks with assert-based checks (`jupyter nbconvert --execute`).

## Specs

- S1: "Quiero hacer otro proyecto de forecast, que involucre tratamiento de datos, seleccion de features, analisis de estacionalidad, limpieza de los datos y preparacion de los mismos."
- S2: "Y luego testear bien el modelo en base los conceptos del libro." (Géron, Hands-On ML, ch.15)
- S3: "Que sea lo más impresionante posible para un recruiter".
- S4: Data: Kaggle `store-sales-time-series-forecasting` ("Si, trabajemos con favorita"). Raw data stays out of git (`data/` is ignored).

## Tasks

| ID | Specs | Task | Route | Status | Commit |
|----|-------|------|-------|--------|--------|
| T1 | S1, S4 | Data cleaning notebook (`01_data_cleaning.ipynb`) | inline | done (all notebook asserts pass) | see git log |
| T2 | S1 | Seasonality analysis (decomposition, ACF/PACF, differencing) | inline | pending | |
| T3 | S1 | Feature engineering and selection | inline | pending | |
| T4 | S2 | Models: naive, SARIMA, linear, GBM, RNN, multi-step | inline | pending | |
| T5 | S2 | Time-based backtesting and evaluation (RMSLE) | inline | pending | |
| T6 | S3 | README with results and Kaggle submission | inline | pending | |

## Log

- L1 (2026-12-02): "Quiero hacer otro proyecto de forecast, que involucre tratamiento de datos, seleccion de features, analisis de estacionalidad, limpieza de los datos y preparacion de los mismos. Y luego testear bien el modelo en base los conceptos del libro. Con que dataset lo puede hacer ? Puede ser algo que tenga que ver con economía ? Y que sea lo más impresionante posible para un recruiter ? Busca en kaggle"
- L2 (2026-12-02): "Si, trabajemos con favorita". Data downloaded with the Kaggle CLI into `time-series-forecasting/favorita-store-sales/data/`.
- L3 (2026-12-02): "Pasemos a la limpieza de dato". Profiling found: Dec 25 missing every year; 7,330 store-days with zero total sales (Jan 1 closures, late openings, temporary closures); 53 never-sold series; 96 series with zero sales in the last 56 days; oil has 43 NaN and no weekends; 12 transferred holidays plus Bridge/Work Day; transactions not available for the test window.
- L4 (2026-12-02): T1 done. Notebook runs on the `tensorflow` conda kernel (TF 2.21, pandas 3.0; statsmodels and lightgbm missing). Store 36 also opens late (2013-05-09). 222,552 pre-opening rows dropped; 802 closed store-days flagged; 118 open store-days lack a transactions record. Next: T2 seasonality.

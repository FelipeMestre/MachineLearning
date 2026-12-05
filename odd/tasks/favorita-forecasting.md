# Favorita store sales forecasting

Objective: a portfolio forecasting project on Kaggle "Store Sales - Time Series Forecasting", evaluated with Géron ch.15 concepts.
Branch: claude/forecast-projects-check-f92a1a · Delivery: ask-on-risk · Runner: executed notebooks with assert-based checks (`jupyter nbconvert --execute`).

## Specs

- S1: "Quiero hacer otro proyecto de forecast, que involucre tratamiento de datos, seleccion de features, analisis de estacionalidad, limpieza de los datos y preparacion de los mismos."
- S2: "Y luego testear bien el modelo en base los conceptos del libro." (Géron, Hands-On ML, ch.15)
- S3: "Que sea lo más impresionante posible para un recruiter".
- S5: "SEgui el proceso, todas las etapas. Y despues segui iterando y probando hasta que obtengas un buen resultado". Success bar (assumption): clearly beat the T4 ensemble on a multi-window backtest. Kaggle submission only with the user's explicit OK.
- S4: Data: Kaggle `store-sales-time-series-forecasting` ("Si, trabajemos con favorita"). Raw data stays out of git (`data/` is ignored).

## Tasks

| ID | Specs | Task | Route | Status | Commit |
|----|-------|------|-------|--------|--------|
| T1 | S1, S4 | Data cleaning notebook (`01_data_cleaning.ipynb`) | inline | done (all notebook asserts pass) | see git log |
| T2 | S1 | Seasonality analysis (decomposition, ACF/PACF, differencing) | inline | done (notebook runs clean) | see git log |
| T3 | S1 | Feature engineering and selection | inline | done (leakage asserts pass) | see git log |
| T4 | S2 | Models: naive, SARIMA, linear, GBM, RNN, multi-step | inline | done | 5e4850e |
| T5 | S2 | Time-based backtesting and evaluation (RMSLE) | inline | done | 33be2e3 |
| T6 | S3 | README with results and Kaggle submission | inline | done: public LB 0.37341 (promo repaired), 0.38434 (raw) | see git log |
| T7 | S5 | Iterate on models until the backtest result is good | inline | done: 0.3834 -> 0.3791 | see git log |
| T8 | S5 | Oil experiment on the winning models (`07_oil_experiment.ipynb`) | inline | done: no gain, oil not adopted | see git log |
| T9 | S5 | Seq2seq GRU alone and in the ensemble (`08_seq2seq_rnn.ipynb`) | inline | done: 0.3791 -> 0.3783, 5/5 windows | see git log |
| T10 | S1 | Data structure and oil analysis notebook (`00_data_structure.ipynb`) | inline | done | see git log |
| T11 | S5 | Earthquake removed from training (`09_earthquake_experiment.ipynb`); save every trained model | inline | done: worse (0.3807/0.3812), not adopted | see git log |

## Log

- L1 (2026-12-02): "Quiero hacer otro proyecto de forecast, que involucre tratamiento de datos, seleccion de features, analisis de estacionalidad, limpieza de los datos y preparacion de los mismos. Y luego testear bien el modelo en base los conceptos del libro. Con que dataset lo puede hacer ? Puede ser algo que tenga que ver con economía ? Y que sea lo más impresionante posible para un recruiter ? Busca en kaggle"
- L2 (2026-12-02): "Si, trabajemos con favorita". Data downloaded with the Kaggle CLI into `time-series-forecasting/favorita-store-sales/data/`.
- L3 (2026-12-02): "Pasemos a la limpieza de dato". Profiling found: Dec 25 missing every year; 7,330 store-days with zero total sales (Jan 1 closures, late openings, temporary closures); 53 never-sold series; 96 series with zero sales in the last 56 days; oil has 43 NaN and no weekends; 12 transferred holidays plus Bridge/Work Day; transactions not available for the test window.
- L4 (2026-12-02): T1 done. Notebook runs on the `tensorflow` conda kernel (TF 2.21, pandas 3.0; statsmodels and lightgbm missing). Store 36 also opens late (2013-05-09). 222,552 pre-opening rows dropped; 802 closed store-days flagged; 118 open store-days lack a transactions record. Next: T2 seasonality.
- L5 (2026-12-02): "Sí, instalalos". statsmodels 0.15 + lightgbm 4.7 installed in the tensorflow env (lightgbm needed conda-forge llvm-openmp). T2 found recording gaps: 10 families missing and 3 partly recorded (BEVERAGES 0.53x) in 22 systemic months; fixed in T1 as is_unrecorded. After the fix, weekly strength is 0.86 (was 0.59) and yearly 0.71 (was 0.34). Month start is +20%, the 15th -1%. National holidays +23%. Oil shows no relation in changes. SARIMA starting point (0,1,1)(0,1,1)7. Next: T3 features.
- L6 (2026-12-02): "Sí, seguí". T3 done. Every past-sales feature is lagged >=16 days. Single-group ablation was misleading because lags and rolling are redundant, so selection uses backward group elimination plus a permutation trim confirmed by CV. CV RMSLE went from 0.4114 (38 features) to 0.4057 (24); the seasonal naive scores 0.643. Oil, lags and transactions were dropped (oil hurts by 0.0037). Selection used only 2 folds; T5 must re-check with more windows. Next: T4 models.
- L7 (2026-12-02): "SEgui el proceso, todas las etapas. Y despues segui iterando y probando hasta que obtengas un buen resultado". favorita.py holds the shared model code. TF must be imported before pandas (deadlock otherwise). LightGBM scores 0.4008 on the holdout (origin 2017-07-30).
- L8 (2026-12-03): "Primero hace todas las tareas que no requieran ejecuciones caras. Así no pierdo tiempo". Cheap work done while 05 runs: the test promotions show an isolated 1.9x spike on 2017-08-16 (47/54 stores), with no precedent in train. Zero rule: 7-21 day dead series rarely sell again (4-9% of days), so zero beats their 56-day mean. favorita.py gained extra origin features (cross-series, promo history, last year, named holidays) and fit_predict_recursive (per-family one-step LightGBM). 06 notebook builder written (iteration 2 plus a promo-repaired submission variant), not executed yet. README gained leakage and Kaggle-research sections.
- L9 (2026-12-03): Iteration 2 done: the 9-model ensemble (LGBM+XGB views with extra features, two training windows, recursive per-family views) scores backtest 0.3791 vs 0.3834, winning 5/5 windows. data/submission.csv and data/submission_promo_repaired.csv are written. A stray notebook built into the repo root cost one rerun; builders now use absolute paths. Next: the user decides on the Kaggle submission.
- L10 (2026-12-03): "Podes probar a los modelos ganadores, pero una iteración distinta, entrenándolos teniendo en cuenta datos del petróleo ?". T8 done: oil added to the 4 origin/recursive components of the 06 winner, in two variants: known at the origin, and oracle (target-day oil). Backtest: 0.3791 without oil, 0.3794 known, 0.3798 oracle, at most 2 of 5 windows better. Oil moves a median 5.8% over 16 days. The final model stays without oil.
- L11 (2026-12-03): "Tiene que haber un ipynb 0 que explique la estructura de datos" / "Y antes, en ese mismo notebook, explicar el problema" / "Primero investigá estudios o notificas en internet sobre como el petroleo afecta la economía de Ecuador. Que esten enmarcados en esa década." / "Documenta estos hallazgos en el 00 si". T10 done: 00 explains the problem, the files and the oil crisis (sourced), and measures oil vs year-over-year sales growth by chain, region, store and family. Best lag 11 months, r=+0.73, p=0.095 (circular-shift test); no store or family survives FDR; the slowdown starts before oil falls.
- L12 (2026-12-03): seq2seq requested earlier in the iteration. T9 done: the 3-seed seq2seq GRU scores 0.3933 alone (seq2vec 0.4011) and lifts the 06 ensemble to 0.3783, better in 5/5 windows. The final forecast blends the 06 submission files with the network in log space instead of retraining the 06 components. New files: data/submission_seq2seq.csv and data/submission_seq2seq_promo_repaired.csv.
- L13 (2026-12-03): "No es mejor recortar los periodos de tiempo afectados por un evento tan random com un terremoto ?" / "Sí, probalo" / "Guardá todos los modelos que se entrenen. Sino pierdo tiempo en re entrenamientos". favorita.stored() saves every model under data/models and reuses it; fit and predict are split. T11 done: masking the donation month (and store 53 in Manta) scores 0.3807 / 0.3812 vs 0.3791, every component worse. Cause: Mother's Day 2016 fell inside the masked month, so the imputation erased it; recursive_63 error on Mother's Day 2017 weekend rose from 0.61 to 0.97. Next: the user decides on the Kaggle submission (the seq2seq file is the best candidate).
- L14 (2026-12-04): "Yes, fix them". Model counts corrected: notebook 06 trains 9 components but its winning blend uses 7 (origin and xgb_origin without extra features are not in it); with seq2seq the final model has 8. Fixed in README, 06 (table and forecast-plot label, plot re-run), 07 text and 08 labels (08 re-run from cache). L9 above keeps the original wording.
- L15 (2026-12-04): "Subi los dos archivos a kaggle y registra el score". Submitted with the Kaggle CLI: submission_seq2seq_promo_repaired.csv (ref 59370075) public 0.37341; submission_seq2seq.csv (ref 59370073) public 0.38434. The 2017-08-16 promotion repair is worth 0.011, more than any model change. Recorded in the README.

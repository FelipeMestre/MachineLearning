"""Shared modeling code for the Favorita notebooks (04 models, 05 evaluation).

Every forecast is made from an *origin* date (the last day with known sales) for the next HORIZON days.
All functions only read data up to the origin, so the same code serves the holdout, the backtest
windows and the final Kaggle submission.
"""
import json
from pathlib import Path

import tensorflow as tf  # noqa: F401  must load before pyarrow reads a file, otherwise TF deadlocks on macOS
import numpy as np
import pandas as pd

DATA = Path("data/processed")
MODELS = Path("data/models")  # every trained model, see stored(); git-ignored with the rest of data/
HORIZON = 16
PAST = 56  # days of history the neural networks see
TRAIN_START = pd.Timestamp("2015-06-01")  # every family is recorded from here on
DAY = pd.Timedelta(days=1)
RAW = Path("data")
# National holidays with their own effect (Kaggle notebooks found these matter more than a generic flag).
NAMED_HOLIDAYS = {"navidad": "navidad", "mothers_day": "dia de la madre", "football": "mundial|futbol",
                  "earthquake": "terremoto", "new_year": "primer dia del ano"}


def stored(name, fit):
    """The model saved as `name`, or `fit()` it and save it first, so no notebook trains the same model twice.

    `name` must identify everything the model depends on (component, variant, origin, seed), for example
    "09/donations/recursive_63/2016-08-15". Keras models use their own format, everything else joblib.
    Files are written under a temporary name and renamed, so an interrupted run never leaves a broken model.
    """
    import joblib
    keras_path, path = MODELS / f"{name}.keras", MODELS / f"{name}.joblib"
    if keras_path.exists():
        return tf.keras.models.load_model(keras_path, custom_objects={"masked_mse": masked_mse})
    if path.exists():
        return joblib.load(path)
    model = fit()
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, tf.keras.Model):
        tmp = keras_path.with_name(keras_path.stem + ".partial.keras")
        model.save(tmp)
        tmp.rename(keras_path)
    else:
        tmp = path.with_suffix(".partial")
        joblib.dump(model, tmp)
        tmp.rename(path)
    return model


def group_mean(values, groups):
    """Mean of `values` (NaN ignored) within each group, broadcast back to every member."""
    ok = np.isfinite(values)
    sums = np.bincount(groups, weights=np.where(ok, values, 0.0))
    counts = np.bincount(groups, weights=ok.astype(float))
    return (sums / np.maximum(counts, 1))[groups].astype("float32")


def rmsle(y_log, pred_log):
    """RMSLE on log1p values: RMSE between log1p(prediction) and log1p(actual)."""
    y_log, pred_log = np.asarray(y_log, dtype=float), np.asarray(pred_log, dtype=float)
    return float(np.sqrt(np.mean((np.clip(pred_log, 0, None) - y_log) ** 2)))


class Panel:
    """Long features plus aligned wide matrices (date × series) for the sequence models."""

    def __init__(self):
        self.features = pd.read_parquet(DATA / "features.parquet")
        self.selected = json.loads((DATA / "selected_features.json").read_text())["selected"]
        f = self.features
        self.series = pd.MultiIndex.from_frame(
            f[["store_nbr", "family"]].drop_duplicates().astype({"store_nbr": int, "family": str})
        ).sort_values()
        self.dates = pd.DatetimeIndex(np.sort(f.date.unique()))

        def wide(col):
            w = f.pivot(index="date", columns=["store_nbr", "family"], values=col)
            w.columns = pd.MultiIndex.from_arrays([w.columns.get_level_values(0).astype(int),
                                                   w.columns.get_level_values(1).astype(str)])
            return w.reindex(index=self.dates, columns=self.series).to_numpy("float32")

        self.y = wide("y")                     # log1p(sales), NaN when closed / unrecorded / unknown
        self.promo = np.nan_to_num(wide("onpromotion_log"))
        self.holiday = np.nan_to_num(wide("holiday_national"))
        self.store_idx = pd.factorize(self.series.get_level_values(0), sort=True)[0]
        self.family_idx = pd.factorize(self.series.get_level_values(1), sort=True)[0]
        self.n_stores, self.n_families = self.store_idx.max() + 1, self.family_idx.max() + 1
        self.holiday_local = np.nan_to_num(wide("holiday_local"))
        self.workday = np.nan_to_num(wide("workday"))
        stores = pd.read_csv(RAW / "stores.csv").set_index("store_nbr")
        store_of = self.series.get_level_values(0)
        self.store_type = pd.factorize(stores.loc[store_of, "type"].to_numpy(), sort=True)[0]
        self.store_state = pd.factorize(stores.loc[store_of, "state"].to_numpy(), sort=True)[0]
        hol = pd.read_csv(RAW / "holidays_events.csv", parse_dates=["date"])
        hol = hol[hol.locale.eq("National") & ~hol.transferred]
        self.named_holidays = {name: self.dates.isin(hol.date[hol.description.str.contains(pat, case=False)])
                               .astype("float32") for name, pat in NAMED_HOLIDAYS.items()}
        oil = pd.read_parquet(DATA / "oil_daily.parquet").set_index("date").oil
        self.oil = np.log(oil.reindex(self.dates).ffill().bfill()).to_numpy("float32")  # known to 2017-08-31
        self.exclude = None  # optional (date × series) mask of days never used as training targets (see 09)

    def row_positions(self):
        """Date and series position of every row of `features` (cached)."""
        if not hasattr(self, "_row_pos"):
            f = self.features
            self._row_pos = (self.dates.get_indexer(f.date), self.series.get_indexer(
                pd.MultiIndex.from_arrays([f.store_nbr.astype(int), f.family.astype(str)])))
        return self._row_pos

    def pos(self, date):
        return self.dates.get_loc(pd.Timestamp(date))

    def window_rows(self, origin):
        """Long-table rows of the HORIZON days after `origin`."""
        f = self.features
        return f.date.between(origin + DAY, origin + HORIZON * DAY)

    def dead_series(self, origin, days=56):
        """Series with no sales in the `days` before `origin` (as known at the origin): forecast zero."""
        o = self.pos(origin)
        recent = self.y[o - days + 1:o + 1]
        return np.nansum(recent, axis=0) == 0

    def to_long(self, origin, pred_wide):
        """Map a (HORIZON × series) prediction matrix onto the long rows of the window."""
        rows = self.features.loc[self.window_rows(origin), ["date", "store_nbr", "family"]]
        h = (rows.date - origin).dt.days.to_numpy() - 1
        col = self.series.get_indexer(pd.MultiIndex.from_arrays([rows.store_nbr.astype(int), rows.family.astype(str)]))
        return pd.Series(pred_wide[h, col], index=rows.index)

    def apply_dead(self, origin, pred):
        """Force zero for series that sold nothing recently (pred is a long Series of the window)."""
        rows = self.features.loc[pred.index, ["store_nbr", "family"]]
        col = self.series.get_indexer(pd.MultiIndex.from_arrays([rows.store_nbr.astype(int), rows.family.astype(str)]))
        out = pred.copy()
        out[self.dead_series(origin)[col]] = 0.0
        return out


# ---------------------------------------------------------------- one-off events (09)

LAG_VIEW_ROLLING = ["mean_7", "mean_14", "mean_28", "mean_56", "mean_112", "std_28", "same_weekday_mean_4w",
                    "zero_share_56"]


def lag_view_rolling(y, dates):
    """The rolling features of `03` (built from sales lagged ≥ 16 days), recomputed from a wide y matrix."""
    y_w = pd.DataFrame(y, index=dates)
    base = y_w.shift(HORIZON)
    out = {f"mean_{w}": base.rolling(w, min_periods=max(2, w // 4)).mean() for w in (7, 14, 28, 56, 112)}
    out["std_28"] = base.rolling(28, min_periods=7).std()
    out["same_weekday_mean_4w"] = (pd.concat([y_w.shift(lag) for lag in (21, 28, 35, 42)])
                                   .groupby(level=0).mean().reindex(dates))
    out["zero_share_56"] = (base == 0).astype("float32").where(base.notna()).rolling(56, min_periods=14).mean()
    return {name: w.to_numpy("float32") for name, w in out.items()}


def without_event(p: Panel, windows):
    """A copy of `p` in which one-off events no longer teach the models anything; `p` is left unchanged.

    `windows` maps a (start, end) pair of dates to a boolean mask over `p.series`. Inside each window the days
    are (1) never used as training targets (`exclude`), and (2) replaced, as inputs of later days, by an estimate
    of a normal day: per series and weekday, a straight line from the mean of the 4 same-weekday days before the
    window to the mean of the 4 after it. Days that were missing (store closed) stay missing.
    """
    import copy
    q = copy.copy(p)
    q.y, q.exclude = p.y.copy(), np.zeros(p.y.shape, dtype=bool)
    for (start, end), series_mask in windows.items():
        a, b, cols = p.pos(start), p.pos(end), np.flatnonzero(series_mask)
        for t in range(a, b + 1):
            kb, ka = (t - a) // 7 + 1, (b - t) // 7 + 1  # first same weekday outside the window, each side
            before = np.nanmean(p.y[[t - 7 * (kb + m) for m in range(4)]][:, cols], axis=0)
            after = np.nanmean(p.y[[t + 7 * (ka + m) for m in range(4)]][:, cols], axis=0)
            w = (t - a + 1) / (b - a + 2)
            est = np.where(np.isnan(before), after, np.where(np.isnan(after), before, (1 - w) * before + w * after))
            q.y[t, cols] = np.where(np.isnan(p.y[t, cols]), np.nan, est)
            q.exclude[t, cols] = True
    q.features = p.features.copy(deep=False)  # copy-on-write: p.features is not touched
    date_pos, col = p.row_positions()
    for name, wide in lag_view_rolling(q.y, p.dates).items():
        q.features[name] = wide[date_pos, col]
    return q


# ---------------------------------------------------------------- naive baselines (Géron ch.15)

def naive_last_value(p: Panel, origin):
    """Repeat the last known value of each series."""
    hist = pd.DataFrame(p.y[:p.pos(origin) + 1]).ffill().to_numpy()[-1]
    return p.to_long(origin, np.tile(np.nan_to_num(hist), (HORIZON, 1)))


def naive_seasonal(p: Panel, origin):
    """Repeat the last observed week: day t gets the value of the same weekday in the last known week."""
    o = p.pos(origin)
    hist = pd.DataFrame(p.y[:o + 1]).ffill().to_numpy()
    pred = np.stack([hist[o - 7 + 1 + (h % 7)] for h in range(HORIZON)])
    return p.to_long(origin, np.nan_to_num(pred))


# ---------------------------------------------------------------- tabular models

LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  n_estimators=800, verbose=-1, n_jobs=-1, random_state=42)


XGB_PARAMS = dict(backend="xgboost", n_estimators=800, learning_rate=0.05, max_depth=8, min_child_weight=100,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                  enable_categorical=True, max_cat_to_onehot=1, n_jobs=-1, random_state=42)


def make_regressor(params=None):
    """LightGBM by default; params with backend="xgboost" build an XGBoost model with the same interface."""
    params = dict(params or LGB_PARAMS)
    if params.pop("backend", "lightgbm") == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(**params)
    import lightgbm as lgb
    return lgb.LGBMRegressor(**params)


def train_rows(p: Panel, origin, start=TRAIN_START):
    f = p.features
    rows = (f.split == "train") & f.y.notna() & f.date.between(start, origin)
    date_pos, col = p.row_positions()
    rows &= ~p.dead_series(origin)[col]
    if p.exclude is not None:
        rows &= ~p.exclude[date_pos, col]
    return rows


def fit_lgbm(p: Panel, origin, cols=None, params=None, start=TRAIN_START):
    """Gradient boosting on the ≥16-day-lag features of `03` (LightGBM, or XGBoost via params)."""
    cols = cols or p.selected
    tr = train_rows(p, origin, start=start)
    return make_regressor(params).fit(p.features.loc[tr, cols], p.features.loc[tr, "y"])


def predict_lgbm(p: Panel, model, origin, cols=None):
    cols = cols or p.selected
    rows = p.window_rows(origin)
    return pd.Series(model.predict(p.features.loc[rows, cols]), index=p.features.index[rows])


def fit_predict_lgbm(p: Panel, origin, cols=None, params=None, start=TRAIN_START):
    model = fit_lgbm(p, origin, cols, params, start)
    return predict_lgbm(p, model, origin, cols), model


def fit_predict_linear(p: Panel, origin, cols=None, start=pd.Timestamp("2016-06-01")):
    """Ridge regression on the same features (one-hot categoricals, imputed and scaled numerics)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cols = cols or p.selected
    cats = [c for c in cols if str(p.features[c].dtype) == "category"]
    nums = [c for c in cols if c not in cats]
    model = make_pipeline(
        ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                           ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums)]),
        Ridge(alpha=1.0),
    )
    tr = train_rows(p, origin, start=start)
    model.fit(p.features.loc[tr, cols], p.features.loc[tr, "y"])
    rows = p.window_rows(origin)
    return pd.Series(model.predict(p.features.loc[rows, cols]), index=p.features.index[rows])


def fit_predict_sarima(p: Panel, origin, series_cols, history_days=730):
    """SARIMAX(0,1,1)(0,1,1)_7 per series with promotions as a known exogenous input."""
    import warnings
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    o = p.pos(origin)
    pred = np.full((HORIZON, len(p.series)), np.nan, dtype="float32")
    failures = 0
    for c in series_cols:
        y = p.y[o - history_days + 1:o + 1, c].astype(float)
        exog = p.promo[o - history_days + 1:o + 1, c:c + 1].astype(float)
        exog_future = p.promo[o + 1:o + 1 + HORIZON, c:c + 1].astype(float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y, exog=exog if exog.std() > 0 else None, order=(0, 1, 1),
                              seasonal_order=(0, 1, 1, 7)).fit(disp=False)
                pred[:, c] = res.forecast(HORIZON, exog=exog_future if exog.std() > 0 else None)
        except Exception:  # non-convergence on a degenerate series: fall back to the seasonal naive
            failures += 1
            hist = pd.Series(y).ffill().fillna(0).to_numpy()
            pred[:, c] = [hist[-7 + (h % 7)] for h in range(HORIZON)]
    return pred, failures


# ---------------------------------------------------------------- origin-anchored multi-horizon LightGBM

def origin_features(p: Panel, origin, extra=False, oil=None):
    """One row per (series, horizon h=1..16): features known at `origin`, target = y at origin + h.

    Unlike the ≥16-day lags in `03`, every statistic here uses *all* data up to the origin, and the horizon
    is a feature, so day 1 can use yesterday's sales. No value after the origin is ever read, except
    planned covariates (promotions, holidays, calendar) of the target day.

    oil="known" adds the oil price as known at the origin; oil="oracle" also adds the oil price of the target
    day, which Kaggle ships for the test period but nobody knows in a real forecast (07 measures both).
    """
    o, S, H = p.pos(origin), len(p.series), HORIZON
    y = p.y[:o + 1]

    def mean(days):
        return np.nanmean(y[-days:], axis=0)

    stats = {f"mean_{d}": mean(d) for d in (3, 7, 14, 28, 56, 112)}
    stats["std_28"] = np.nanstd(y[-28:], axis=0)
    stats["zero_share_56"] = np.nanmean(np.where(np.isnan(y[-56:]), np.nan, y[-56:] == 0), axis=0)
    stats["last_value"] = pd.DataFrame(y[-28:]).ffill().to_numpy()[-1]
    stats["promo_mean_28"] = p.promo[o - 27:o + 1].mean(axis=0)
    stats["promo_sum_next_16"] = p.promo[o + 1:o + 1 + H].sum(axis=0)
    if extra:  # ideas from the top Kaggle notebooks, see 05
        fam, store = p.family_idx, p.store_idx
        groups = {"family": fam, "type_family": p.store_type * p.n_families + fam,
                  "state_family": p.store_state * p.n_families + fam, "store": store}
        for name, g in groups.items():  # cross-series levels: what similar series are doing
            stats[f"{name}_mean_28"] = group_mean(stats["mean_28"], g)
            stats[f"{name}_trend_7_28"] = group_mean(stats["mean_7"] - stats["mean_28"], g)
        yy, pp = y[-91:], p.promo[o - 90:o + 1]  # promotion history: how much this series reacts to promos
        on, off = (pp > 0) & np.isfinite(yy), (pp == 0) & np.isfinite(yy)
        mu = np.nan_to_num(np.nanmean(yy, axis=0))
        on_mean = (np.where(on, yy, 0).sum(axis=0) + 3 * mu) / (on.sum(axis=0) + 3)
        off_mean = (np.where(off, yy, 0).sum(axis=0) + 3 * mu) / (off.sum(axis=0) + 3)
        stats["promo_lift_91"] = on_mean - off_mean
        stats["promo_share_91"] = on.sum(axis=0) / np.maximum(np.isfinite(yy).sum(axis=0), 1)

    # Same weekday as the target day: the last 4 and 8 occurrences up to the origin.
    weekday_means = {}
    for weeks in (4, 8):
        per_offset = np.stack([np.nanmean(y[[o - j - 7 * m for m in range(weeks)]], axis=0) for j in range(7)])
        weekday_means[weeks] = per_offset  # row j: dates o-j, o-j-7, ...
    h = np.arange(1, H + 1)
    j = 7 * np.ceil(h / 7).astype(int) - h  # offset of the last same-weekday date before the origin

    rows = {name: np.tile(v, H) for name, v in stats.items()}  # layout: horizon-major, then series
    for weeks, per_offset in weekday_means.items():
        rows[f"weekday_mean_{weeks}w"] = per_offset[j].ravel()
    rows["weekday_effect_8w"] = rows["weekday_mean_8w"] - rows["mean_56"]
    target_days = p.dates[o + 1:o + 1 + H]
    rows["horizon"] = np.repeat(h, S)
    rows["dayofweek"] = np.repeat(target_days.dayofweek, S)
    rows["dayofmonth"] = np.repeat(target_days.day, S)
    rows["onpromotion_log"] = p.promo[o + 1:o + 1 + H].ravel()
    rows["dayofyear"] = np.repeat(target_days.dayofyear, S)
    promo_ext = np.vstack([np.zeros((1, S), "float32"), p.promo, np.zeros((1, S), "float32")])  # pad both ends
    rows["promo_prev_day"] = promo_ext[o + 1:o + 1 + H].ravel()
    rows["promo_next_day"] = promo_ext[o + 3:o + 3 + H].ravel()
    rows["holiday_national"] = p.holiday[o + 1:o + 1 + H].ravel()
    hol = np.vstack([p.holiday, np.zeros((1, S), "float32")])
    rows["day_before_national_holiday"] = hol[o + 2:o + 2 + H].ravel()
    rows["day_after_national_holiday"] = hol[o:o + H].ravel()
    if extra:
        tp = p.promo[o + 1:o + 1 + H]
        weekday_promo = np.stack([p.promo[[o - jj - 7 * m for m in range(8)]].mean(axis=0) for jj in range(7)])
        rows["promo_vs_weekday_8w"] = (tp - weekday_promo[j]).ravel()
        rows["family_promo_today"] = np.stack([group_mean(tp[k], p.family_idx) for k in range(H)]).ravel()
        rows["store_promo_today"] = np.stack([group_mean(tp[k], p.store_idx) for k in range(H)]).ravel()
        last_year = np.stack([np.nanmean(p.y[o + hh - 367:o + hh - 360], axis=0) for hh in range(1, H + 1)])
        rows["last_year_7d"] = last_year.ravel()  # same weekday ±3 days one year (364 days) earlier
        rows["last_year_vs_mean_28"] = (last_year - stats["mean_28"]).ravel()
        rows["holiday_local"] = p.holiday_local[o + 1:o + 1 + H].ravel()
        rows["workday"] = p.workday[o + 1:o + 1 + H].ravel()
        for name, flag in p.named_holidays.items():
            rows[f"holiday_{name}"] = np.repeat(flag[o + 1:o + 1 + H], S)
    if oil in ("known", "oracle"):
        rows["oil_at_origin"] = np.full(H * S, p.oil[o])
        rows["oil_change_28"] = np.full(H * S, p.oil[o] - p.oil[o - 28])
    if oil == "oracle":
        rows["oil_target"] = np.repeat(p.oil[o + 1:o + 1 + H], S)
        rows["oil_change_to_target"] = rows["oil_target"] - p.oil[o]
    df = pd.DataFrame(rows).astype("float32")
    df["store_nbr"] = pd.Categorical(np.tile(p.series.get_level_values(0), H), categories=np.unique(p.series.get_level_values(0)))
    df["family"] = pd.Categorical(np.tile(p.series.get_level_values(1), H), categories=np.unique(p.series.get_level_values(1)))
    df["col"] = np.tile(np.arange(S), H)
    df["y"] = p.y[o + 1:o + 1 + H].ravel() if o + H < len(p.dates) else np.nan
    if p.exclude is not None and o + H < len(p.dates):
        df.loc[p.exclude[o + 1:o + 1 + H].ravel(), "y"] = np.nan
    df["dead"] = np.tile(p.dead_series(origin), H)
    return df


ORIGIN_FEATURES = None  # filled on first use: every column of origin_features except bookkeeping


def fit_lgbm_origin(p: Panel, origin, n_origins=52, params=None, extra=False, oil=None):
    """Train on weekly origins before `origin` (targets fully known)."""
    global ORIGIN_FEATURES
    origins = [origin - 7 * (k + 3) * DAY for k in range(n_origins)]  # same weekday, targets end before origin
    train = pd.concat([origin_features(p, o, extra, oil) for o in origins if o - 112 * DAY >= TRAIN_START],
                      ignore_index=True)
    train = train[train.y.notna() & ~train.dead]
    ORIGIN_FEATURES = [c for c in train.columns if c not in ("col", "y", "dead")]
    return make_regressor(params).fit(train[ORIGIN_FEATURES], train.y)


def predict_lgbm_origin(p: Panel, model, origin, extra=False, oil=None):
    """Predict the 16 days after `origin` (extra and oil must match the ones the model was trained with)."""
    test = origin_features(p, origin, extra, oil)
    cols = [c for c in test.columns if c not in ("col", "y", "dead")]
    return p.to_long(origin, model.predict(test[cols]).reshape(HORIZON, len(p.series)))


def fit_predict_lgbm_origin(p: Panel, origin, n_origins=52, params=None, return_model=False, extra=False, oil=None):
    model = fit_lgbm_origin(p, origin, n_origins, params, extra, oil)
    out = predict_lgbm_origin(p, model, origin, extra, oil)
    return (out, model) if return_model else out


# ---------------------------------------------------------------- recursive per-family LightGBM (Darts-style)

RECURSIVE_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=50,
                        feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, n_estimators=300,
                        verbose=-1, n_jobs=-1, random_state=42)


def _recursive_rows(p: Panel, y, t, cols, lags, oil=None, o=None):
    """Features to predict day t from days before t: raw lags, short means, and known covariates of day t.

    oil="known": the last oil price known when forecasting (day t-1, frozen at the origin o after it);
    oil="oracle": the oil price of day t itself.
    """
    lag = np.stack([y[t - k, cols] for k in range(1, lags + 1)], axis=-1)  # (n, lags)
    promo = np.vstack([p.promo, np.zeros((1, p.promo.shape[1]), "float32")])
    day = p.dates[t] if t < len(p.dates) else p.dates[-1] + (t - len(p.dates) + 1) * DAY
    known = [promo[t, cols], promo[t - 1, cols], promo[t + 1, cols], p.holiday[t, cols],
             p.holiday_local[t, cols], np.full(len(cols), day.dayofweek), np.full(len(cols), day.day),
             np.nanmean(lag[:, :7], axis=1), y[t - 364, cols], p.store_idx[cols]]
    if oil is not None:
        d = t if oil == "oracle" else min(t - 1, o)
        known += [np.full(len(cols), p.oil[d]), np.full(len(cols), p.oil[d] - p.oil[d - 28])]
    return np.concatenate([lag, np.stack(known, axis=-1)], axis=1).astype("float32")


def fit_recursive(p: Panel, origin, lags=63, train_days=730, params=None, oil=None):
    """One model per family, trained one step ahead (rolled forward 16 times by predict_recursive).

    This is the strategy of the best public Kaggle notebooks (Darts LightGBMModel with output_chunk_length=1).
    """
    import lightgbm as lgb
    o = p.pos(origin)
    y = p.y.copy()
    y[o + 1:] = np.nan
    dead = p.dead_series(origin)
    store_feature = lags + 9  # column index of the store id in _recursive_rows
    models = {}
    for f in range(p.n_families):
        cols = np.flatnonzero((p.family_idx == f) & ~dead)
        if len(cols) == 0:
            continue
        targets = range(max(o - train_days + 1, p.pos(TRAIN_START) + lags), o + 1)
        X = np.concatenate([_recursive_rows(p, y, t, cols, lags, oil, o) for t in targets])
        target = np.concatenate([y[t, cols] for t in targets])
        keep = np.isfinite(target)
        if p.exclude is not None:
            keep &= ~np.concatenate([p.exclude[t, cols] for t in targets])
        models[f] = lgb.LGBMRegressor(**(params or RECURSIVE_PARAMS)).fit(
            X[keep], target[keep], categorical_feature=[store_feature])
    return {"lags": lags, "oil": oil, "models": models}


def predict_recursive(p: Panel, fitted, origin):
    """Roll the per-family models forward 16 days, feeding each day's prediction to the next."""
    lags, oil, o = fitted["lags"], fitted["oil"], p.pos(origin)
    y = p.y.copy()
    y[o + 1:] = np.nan
    pred = np.full((HORIZON, len(p.series)), np.nan, dtype="float32")
    dead = p.dead_series(origin)
    for f, model in fitted["models"].items():
        cols = np.flatnonzero((p.family_idx == f) & ~dead)
        for h in range(1, HORIZON + 1):
            step = np.clip(model.predict(_recursive_rows(p, y, o + h, cols, lags, oil, o)), 0, None)
            y[o + h, cols] = step
            pred[h - 1, cols] = step
    return p.to_long(origin, np.nan_to_num(pred))


def fit_predict_recursive(p: Panel, origin, lags=63, train_days=730, params=None, oil=None):
    return predict_recursive(p, fit_recursive(p, origin, lags, train_days, params, oil), origin)


# ---------------------------------------------------------------- neural networks (Géron ch.15)

def _past_inputs(p: Panel, y, o, cols):
    """(n, PAST, 3) window ending at position o: level-normalized y, missing flag, promotion."""
    win = y[o - PAST + 1:o + 1][:, cols].T
    missing = np.isnan(win)
    mu = np.nan_to_num(np.nanmean(np.where(missing, np.nan, win), axis=1))
    past = np.stack([np.where(missing, 0, win - mu[:, None]), missing.astype("float32"),
                     p.promo[o - PAST + 1:o + 1][:, cols].T], axis=-1)
    return past.astype("float32"), mu.astype("float32")


def _future_inputs(p: Panel, o, cols, horizon):
    """(n, horizon, 9) known covariates of the target days: promotion, national holiday, weekday one-hot."""
    dow = np.eye(7, dtype="float32")[p.dates[o + 1:o + 1 + horizon].dayofweek]
    promo = p.promo[o + 1:o + 1 + horizon][:, cols].T[..., None]
    hol = p.holiday[o + 1:o + 1 + horizon][:, cols].T[..., None]
    return np.concatenate([promo, hol, np.broadcast_to(dow, (len(cols), horizon, 7))], axis=-1).astype("float32")


def make_windows(p: Panel, origins, horizon=HORIZON, series_frac=1.0, seed=42):
    """Training samples: for each origin and series, past window, future covariates, ids and target."""
    rng = np.random.default_rng(seed)
    parts = []
    for origin in origins:
        o = p.pos(origin)
        alive = np.flatnonzero(~p.dead_series(origin))
        if series_frac < 1:
            alive = rng.choice(alive, int(len(alive) * series_frac), replace=False)
        past, mu = _past_inputs(p, p.y, o, alive)
        target = p.y[o + 1:o + 1 + horizon][:, alive].T - mu[:, None]
        keep = np.isfinite(target).any(axis=1)
        parts.append((past[keep], _future_inputs(p, o, alive, horizon)[keep], p.store_idx[alive][keep],
                      p.family_idx[alive][keep], target[keep]))
    return [np.concatenate(x) for x in zip(*parts)]


def masked_mse(y_true, y_pred):
    import tensorflow as tf
    mask = tf.math.is_finite(y_true)
    diff = tf.where(mask, y_pred - tf.where(mask, y_true, 0.0), 0.0)
    return tf.reduce_sum(diff ** 2) / tf.maximum(tf.reduce_sum(tf.cast(mask, tf.float32)), 1.0)


def build_network(p: Panel, kind="gru", horizon=HORIZON):
    """Sequence-to-vector network: encode the past, add known future covariates, output `horizon` days.

    kind="gru": recurrent encoder. kind="wavenet": stack of dilated causal 1D convolutions (Géron's WaveNet).
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    past_in = layers.Input((PAST, 3), name="past")
    fut_in = layers.Input((horizon, 9), name="future")
    store_in = layers.Input((), dtype="int32", name="store")
    fam_in = layers.Input((), dtype="int32", name="family")
    if kind == "gru":
        h = layers.GRU(64)(past_in)
    else:
        x = past_in
        for rate in (1, 2, 4, 8, 16, 1, 2, 4, 8, 16):
            x = layers.Conv1D(32, 2, padding="causal", dilation_rate=rate, activation="relu")(x)
        h = layers.Flatten()(x[:, -7:])
    z = layers.Concatenate()([h, layers.Flatten()(fut_in),
                              layers.Embedding(p.n_stores, 4)(store_in), layers.Embedding(p.n_families, 4)(fam_in)])
    z = layers.Dense(128, activation="relu")(z)
    out = layers.Dense(horizon)(z)
    model = tf.keras.Model([past_in, fut_in, store_in, fam_in], out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=masked_mse)
    return model


def fit_network(p: Panel, origin, kind="gru", horizon=HORIZON, epochs=8, n_origins=100, series_frac=1.0, seed=42):
    """Train on weekly origins (aligned with `origin`'s weekday) whose targets end before `origin`."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    step = 7 if horizon == HORIZON else 1
    # Weekly origins must share the forecast origin's weekday, or output step k maps to a different weekday
    # in training than at prediction time. 21 days is the smallest multiple of 7 covering the 16-day targets.
    first = origin - (7 * int(np.ceil(horizon / 7)) if step == 7 else horizon) * DAY
    origins = [first - k * step * DAY for k in range(n_origins)]
    origins = [o for o in origins if o - (PAST - 1) * DAY >= TRAIN_START]
    past, fut, st, fam, target = make_windows(p, origins, horizon, series_frac, seed)
    val = np.zeros(len(target), bool)
    n_val = len(target) // 20
    val[:n_val] = True  # windows of the most recent origins (built first) are the early-stopping set
    model = build_network(p, kind, horizon)
    model.fit([past[~val], fut[~val], st[~val], fam[~val]], target[~val], batch_size=512, epochs=epochs, verbose=0,
              validation_data=([past[val], fut[val], st[val], fam[val]], target[val]),
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)])
    return model


def predict_network(p: Panel, model, origin):
    """Direct multi-step forecast (all HORIZON days at once)."""
    o, cols = p.pos(origin), np.arange(len(p.series))
    past, mu = _past_inputs(p, p.y, o, cols)
    out = model.predict([past, _future_inputs(p, o, cols, HORIZON), p.store_idx, p.family_idx],
                        batch_size=4096, verbose=0)
    return p.to_long(origin, (out + mu[:, None]).T)


SEQ_STEPS = 56  # time steps the sequence-to-sequence network unrolls over
LEVEL_DAYS = 28  # trailing window of the per-step level used to normalize


def _seq_inputs(p: Panel, y, o, cols, steps=SEQ_STEPS):
    """Sequence-to-sequence inputs of the `steps` days ending at position o.

    Each step t carries y[t] minus its own trailing 28-day level (causal, so early steps never see later days),
    a missing flag, the promotion of day t, the weekday of t, and the planned promotions and national holidays
    of t+1..t+16. Returns inputs (n, steps, 42), levels (n, steps) with NaN where undefined, and step positions.
    """
    t = np.arange(o - steps + 1, o + 1)
    hist = y[o - steps - LEVEL_DAYS + 2:o + 1][:, cols]
    level = np.nanmean(np.lib.stride_tricks.sliding_window_view(hist, LEVEL_DAYS, axis=0), axis=-1)  # (steps, n)
    win = y[t][:, cols]
    missing = np.isnan(win)
    pad = np.zeros((HORIZON + 1, len(p.series)), "float32")
    promo, hol = np.vstack([p.promo, pad]), np.vstack([p.holiday, pad])
    fut_promo = np.stack([promo[t + k][:, cols] for k in range(1, HORIZON + 1)], axis=-1)
    fut_hol = np.stack([hol[t + k][:, cols] for k in range(1, HORIZON + 1)], axis=-1)
    dow = np.broadcast_to(np.eye(7, dtype="float32")[p.dates[t].dayofweek][:, None], (steps, len(cols), 7))
    x = np.concatenate([np.where(missing, 0, win - np.nan_to_num(level))[..., None], missing[..., None],
                        promo[t][:, cols][..., None], dow, fut_promo, fut_hol], axis=-1)
    return x.transpose(1, 0, 2).astype("float32"), level.T.astype("float32"), t


def make_seq_windows(p: Panel, origins):
    """Training sequences: for each origin and live series, inputs and the next 16 days at every step."""
    parts = []
    ypad = np.vstack([p.y, np.full((HORIZON + 1, len(p.series)), np.nan, "float32")])
    for origin in origins:
        o = p.pos(origin)
        alive = np.flatnonzero(~p.dead_series(origin))
        x, level, t = _seq_inputs(p, p.y, o, alive)
        target = np.stack([ypad[t + k][:, alive] for k in range(1, HORIZON + 1)], axis=-1).transpose(1, 0, 2)
        target = target - level[..., None]  # NaN where the level is undefined: masked in the loss
        keep = np.isfinite(target[:, -1]).any(axis=1)
        parts.append((x[keep], p.store_idx[alive][keep], p.family_idx[alive][keep], target[keep]))
    return [np.concatenate(v) for v in zip(*parts)]


def build_seq2seq(p: Panel):
    """Géron's sequence-to-sequence forecaster: at every time step, a GRU outputs the next 16 days."""
    import tensorflow as tf
    from tensorflow.keras import layers

    seq_in = layers.Input((SEQ_STEPS, 42), name="sequence")
    store_in = layers.Input((), dtype="int32", name="store")
    fam_in = layers.Input((), dtype="int32", name="family")
    ids = layers.Concatenate()([layers.Embedding(p.n_stores, 4)(store_in), layers.Embedding(p.n_families, 4)(fam_in)])
    x = layers.Concatenate()([seq_in, layers.RepeatVector(SEQ_STEPS)(ids)])
    x = layers.GRU(64, return_sequences=True)(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(HORIZON)(x)  # (batch, steps, 16)
    model = tf.keras.Model([seq_in, store_in, fam_in], out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=masked_mse)
    return model


def fit_seq2seq(p: Panel, origin, n_origins=60, every=7, epochs=20, seed=42):
    """Train on sequences whose every target (16 days after each step) ends on or before `origin`."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    origins = [origin - (HORIZON + k * every) * DAY for k in range(n_origins)]
    origins = [o for o in origins if o - (SEQ_STEPS + LEVEL_DAYS) * DAY >= TRAIN_START]
    assert max(origins) + HORIZON * DAY <= origin  # no target after the forecast origin
    x, st, fam, target = make_seq_windows(p, origins)
    val = np.zeros(len(target), bool)
    val[:len(target) // 20] = True  # sequences of the most recent origins (built first) are the early-stopping set
    model = build_seq2seq(p)
    model.fit([x[~val], st[~val], fam[~val]], target[~val], batch_size=256, epochs=epochs, verbose=0,
              validation_data=([x[val], st[val], fam[val]], target[val]),
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    return model


def predict_seq2seq(p: Panel, model, origin):
    """The forecast is the output of the last time step (the origin) plus that step's level."""
    o, cols = p.pos(origin), np.arange(len(p.series))
    x, level, _ = _seq_inputs(p, p.y, o, cols)
    out = model.predict([x, p.store_idx, p.family_idx], batch_size=1024, verbose=0)[:, -1]
    return p.to_long(origin, (out + np.nan_to_num(level[:, -1])[:, None]).T)


def predict_autoregressive(p: Panel, model, origin):
    """One step at a time, feeding each prediction back as input (Géron's autoregressive strategy)."""
    o, cols = p.pos(origin), np.arange(len(p.series))
    y = p.y.copy()
    y[o + 1:] = np.nan
    for k in range(HORIZON):
        past, mu = _past_inputs(p, y, o + k, cols)
        step = model.predict([past, _future_inputs(p, o + k, cols, 1), p.store_idx, p.family_idx],
                             batch_size=4096, verbose=0)[:, 0] + mu
        y[o + k + 1] = step
    return p.to_long(origin, y[o + 1:o + 1 + HORIZON])

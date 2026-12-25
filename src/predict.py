"""Can a country's structure today predict its productivity growth over the next 5 years?

Target      average yearly growth of output per worker from year t to t+5 (in %)
Features    what is known in year t only
Two tasks   the number itself (ridge, lasso) and fast vs slow growth (naive Bayes, decision tree)
Split       by time. Training outcomes end in 2013 at the latest and test features start in 2013, so nothing the
            models learn from happened inside the test period.
Baselines   a model is only useful if it beats a guess that needs no model.

Run after clean.py:  python src/predict.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"
H = 5
TRAIN_LAST, TEST_FIRST = 2008, 2013  # 2008 + 5 = 2013
FEATURES = ["log_productivity", "past_growth", "agr_share", "agr_share_change", "ind_share", "log_trade", "investment_pct_gdp",
            "fdi_pct_gdp", "urban_pct", "human_capital", "log_capital_per_worker"]


class Clip(BaseEstimator, TransformerMixin):
    """Pull extreme values in to the training data's 1st and 99th percentiles (FDI hubs would swamp a linear model)."""

    def fit(self, X, y=None):
        self.low_, self.high_ = np.percentile(X, [1, 99], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.low_, self.high_)


def build():
    p = pd.read_csv(OUT / "panel.csv").sort_values(["iso3", "year"])
    key = p.set_index(["iso3", "year"])

    def at(column, shift):  # value `shift` years away, matched on the calendar year and never on row position
        idx = pd.MultiIndex.from_arrays([p.iso3, p.year + shift])
        return key[column].reindex(idx).to_numpy()

    p["target"] = (at("log_productivity", H) - p.log_productivity) / H * 100
    p["past_growth"] = (p.log_productivity - at("log_productivity", -H)) / H * 100
    p["agr_share_change"] = p.agr_share - at("agr_share", -H)
    p["log_trade"], p["log_capital_per_worker"] = np.log(p.trade_pct_gdp), np.log(p.capital_per_worker)
    return p[p.usable].dropna(subset=FEATURES)


def split(d, train_last=TRAIN_LAST, test_first=TEST_FIRST, test_last=None):
    d = d.dropna(subset=["target"])
    te = d[(d.year >= test_first) & (d.year <= (test_last or d.year.max()))]
    return d[d.year <= train_last], te


def tuned(model, grid, scoring):
    pipe = Pipeline([("clip", Clip()), ("scale", StandardScaler()), ("model", model)])  # refitted inside every fold
    # whole countries are held out in each fold, because one country's years are near copies of each other
    return GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()}, cv=GroupKFold(5), scoring=scoring)


def regressors():
    s = "neg_root_mean_squared_error"
    return {"Plain regression": tuned(LinearRegression(), {}, s),
            "Ridge": tuned(Ridge(), {"alpha": np.logspace(-1, 5, 13)}, s),
            "Lasso": tuned(Lasso(max_iter=20000), {"alpha": np.logspace(-2, 0.5, 11)}, s)}


def classifiers():
    return {"Naive Bayes": tuned(GaussianNB(), {"var_smoothing": [1e-9, 1e-2, 1e-1, 1]}, "roc_auc"),
            "Decision tree": tuned(DecisionTreeClassifier(random_state=0),
                                   {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [20, 50, 100]}, "roc_auc")}


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def by_country_bootstrap(iso3, stat, runs=1000):
    """95% range for a statistic when whole countries are resampled. `stat` receives row positions."""
    codes = pd.factorize(iso3)[0]
    rng, groups = np.random.default_rng(0), [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    vals = [stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(runs)]
    return np.percentile(vals, [2.5, 97.5])


def run_numbers(tr, te):
    pred = te[["iso3", "country", "region", "income", "year", "in_etd", "target"]].copy()
    pred["Average (baseline)"] = tr.target.mean()
    pred["Same as last 5 years (baseline)"] = te.past_growth
    fitted = {}
    for name, m in regressors().items():
        fitted[name] = m.fit(tr[FEATURES], tr.target, groups=tr.iso3)
        pred[name] = m.predict(te[FEATURES])
    return pred, fitted


def score_numbers(pred):
    base = "Average (baseline)"
    rows = []
    for name in pred.columns[7:]:
        y, a, b = (pred[c].to_numpy() for c in ("target", name, base))
        low, high = by_country_bootstrap(pred.iso3, lambda i: rmse(y[i], a[i]) - rmse(y[i], b[i]))
        rows.append({"model": name, "rmse": rmse(pred.target, pred[name]), "mae": (pred.target - pred[name]).abs().mean(),
                     "bias": (pred[name] - pred.target).mean(), "r2": 1 - rmse(pred.target, pred[name]) ** 2 / pred.target.var(ddof=0),
                     "rmse_minus_average": rmse(pred.target, pred[name]) - rmse(pred.target, pred[base]), "low": low, "high": high})
    return pd.DataFrame(rows)


def run_classes(tr, te):
    cut = tr.target.median()  # "fast" is defined on the training years only
    y = tr.target > cut
    pred = te[["iso3", "country", "region", "year"]].assign(fast=te.target > cut)
    out = {"Always 'slow' (baseline)": (np.zeros(len(te)), np.zeros(len(te), bool)),
           "Fast before, fast again (baseline)": (te.past_growth.to_numpy(), (te.past_growth > cut).to_numpy())}
    fitted = {}
    for name, m in classifiers().items():
        fitted[name] = m.fit(tr[FEATURES], y, groups=tr.iso3)
        prob = m.predict_proba(te[FEATURES])[:, 1]
        out[name] = (prob, prob > 0.5)
    rows = []
    for name, (score, label) in out.items():
        pred[f"score: {name}"], pred[f"label: {name}"] = score, label
        tn, fp, fn, tp = confusion_matrix(pred.fast, label).ravel()
        truth = pred.fast.to_numpy()
        low, high = by_country_bootstrap(pred.iso3, lambda i: roc_auc_score(truth[i], score[i]), 500)
        rows.append({"model": name, "auc": roc_auc_score(pred.fast, score), "auc_low": low, "auc_high": high,
                     "balanced_accuracy": balanced_accuracy_score(pred.fast, label), "precision": precision_score(pred.fast, label, zero_division=0),
                     "recall": recall_score(pred.fast, label), "f1": f1_score(pred.fast, label), "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return pred, pd.DataFrame(rows), fitted, cut


def backtest(d):
    """Repeat the exercise from many starting years, so the verdict does not rest on one split."""
    def one(t):
        with threadpool_limits(1):
            pred, _ = run_numbers(*split(d, t - H, t, t))
        return [{"year": t, "model": m, "rmse": rmse(pred.target, pred[m]), "countries": len(pred)} for m in pred.columns[7:]]

    years = range(2005, int(d.dropna(subset=["target"]).year.max()) + 1)
    return pd.DataFrame(sum(Parallel(n_jobs=4)(delayed(one)(t) for t in years), []))


def main():
    d = build()
    tr, te = split(d)
    pred, reg = run_numbers(tr, te)
    numbers = score_numbers(pred)
    cpred, classes, clf, cut = run_classes(tr, te)
    back = backtest(d)

    coefs = pd.DataFrame({n: reg[n].best_estimator_["model"].coef_ for n in reg}, index=FEATURES).rename_axis("feature").reset_index()
    coefs["Tree importance"] = clf["Decision tree"].best_estimator_["model"].feature_importances_

    # Error analysis on the best of the four course models for numbers
    best = numbers[numbers.model.isin(["Ridge", "Lasso"])].set_index("model").rmse.idxmin()
    pred["error"] = pred[best] - pred.target
    groups = pd.concat([pred.groupby(g).error.agg(rows="size", bias="mean", rmse=lambda e: np.sqrt((e**2).mean())).reset_index()
                       .rename(columns={g: "group"}).assign(by=g) for g in ("region", "income", "year")])
    worst = pred.groupby(["iso3", "country"]).agg(actual=("target", "mean"), predicted=(best, "mean"),
                                                 rmse=("error", lambda e: np.sqrt((e**2).mean()))).nlargest(10, "rmse").reset_index()

    for name, t in {"pred_numbers_scores": numbers, "pred_numbers_test": pred, "pred_classes_scores": classes, "pred_classes_test": cpred,
                    "pred_backtest": back, "pred_coefficients": coefs, "pred_errors_by_group": groups, "pred_worst_countries": worst}.items():
        t.to_csv(OUT / f"{name}.csv", index=False)

    print(f"train {len(tr)} rows {tr.year.min()}-{tr.year.max()}, test {len(te)} rows {te.year.min()}-{te.year.max()}, "
          f"{te.iso3.nunique()} test countries; mean growth train {tr.target.mean():.2f} test {te.target.mean():.2f}")
    print("chosen settings:", {n: m.best_params_ for n, m in {**reg, **clf}.items()})
    print(numbers.round(2).to_string(index=False), f"\n\nfast = above {cut:.2f}% a year; {cpred.fast.mean():.0%} of test rows are fast")
    print(classes.round(2).to_string(index=False), "\n\nBacktest: mean RMSE, and years (of", back.year.nunique(), ") each model beats the average")
    b = back.pivot(index="year", columns="model", values="rmse")
    print(pd.DataFrame({"rmse": b.mean(), "wins": b.lt(b["Average (baseline)"], axis=0).sum()}).round(2).to_string())
    print("\n", coefs.round(2).to_string(index=False), "\n\nerrors of", best, "\n", groups.round(2).to_string(index=False), "\n", worst.round(1).to_string(index=False))
    print(pred[pred.iso3 == "KHM"].drop(columns=["country", "region", "income", "in_etd"]).round(1).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()

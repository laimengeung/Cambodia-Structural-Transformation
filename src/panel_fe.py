"""Panel fixed effects: is a smaller farm share linked to higher output per worker?

  log(productivity)_it = country_i + year_t + b * farm share_it + controls_it + e_it

country_i absorbs everything fixed about a country (geography, history); year_t absorbs shocks common to all.
Estimation: remove country and year effects from every variable, then solve the normal equation
b = (X'X)^-1 X'y. This is ordinary linear regression with dummies, done in two steps (Frisch-Waugh-Lovell).
Errors are clustered by country, because a country's years are not independent observations.

Run after clean.py:  python src/panel_fe.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from clean import read_etd

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"
CONTROLS = ["trade_pct_gdp", "investment_pct_gdp", "fdi_pct_gdp", "urban_pct"]
INPUTS = ["human_capital", "log_capital_per_worker"]


def dummies(*keys):
    return np.column_stack([pd.get_dummies(k, dtype=float).to_numpy() for k in keys])


def remove(effects):
    """Return a function that strips the given dummies out of a variable, and how many it uses up."""
    u, s, _ = np.linalg.svd(effects, full_matrices=False)
    q = u[:, s > 1e-9 * s[0]]
    return (lambda v: v - q @ (q.T @ v)), q.shape[1]


def fit(df, y, xs, effects="country+year", boot=0, seed=0):
    d = df[["iso3", "year", y, *xs]].dropna().reset_index(drop=True)
    keys = {"none": [np.ones(len(d))], "year": [d.year], "country+year": [d.iso3, d.year]}
    if effects == "country trends":
        c = dummies(d.iso3)
        fx = np.column_stack([c, c * (d.year - d.year.mean()).to_numpy()[:, None], dummies(d.year)])
    else:
        fx = dummies(*keys[effects])
    m, used = remove(fx)
    X, Y = m(d[xs].to_numpy(float)), m(d[y].to_numpy(float))
    A = np.linalg.inv(X.T @ X)
    b = A @ X.T @ Y  # the normal equation
    e = Y - X @ b
    g = pd.factorize(d.iso3)[0]
    G, N, K = g.max() + 1, len(d), used + len(xs)
    adj = G / (G - 1) * (N - 1) / (N - K)

    def clustered_se(resid):
        scores = np.zeros((G, len(xs)))
        np.add.at(scores, g, X * resid[:, None])
        return np.sqrt(np.diag(A @ (scores.T @ scores) @ A) * adj)

    se = clustered_se(e)
    t = b / se
    r = pd.DataFrame({"variable": xs, "coef": b, "se": se, "t": t, "p": 2 * stats.t.sf(abs(t), G - 1)})
    half = stats.t.ppf(0.975, G - 1) * se
    r["low"], r["high"] = b - half, b + half
    r["n"], r["countries"], r["r2_within"] = N, G, 1 - e @ e / (Y @ Y)
    if boot:  # wild cluster bootstrap for the first variable: reliable with few countries
        r["p_boot"] = np.nan
        X0 = X[:, 1:]
        fitted = X0 @ np.linalg.lstsq(X0, Y, rcond=None)[0] if len(xs) > 1 else np.zeros(N)
        u = Y - fitted
        if G <= 11:  # few enough countries to use every sign pattern
            W = np.array(np.meshgrid(*[[-1, 1]] * G)).reshape(G, -1).T
        else:
            W = np.random.default_rng(seed).choice([-1, 1], (boot, G))
        ts = []
        for w in W:
            ys = m(fitted + u * w[g])
            bs = A @ X.T @ ys
            ts.append(bs[0] / clustered_se(ys - X @ bs)[0])
        extreme = np.sum(np.abs(ts) >= abs(t[0]) - 1e-9)
        r.loc[0, "p_boot"] = extreme / len(W) if G <= 11 else (extreme + 1) / (len(W) + 1)  # never exactly 0
    return r


def etd_panel():
    """Same two variables built only from ETD: an independent check on ILOSTAT's jobs data."""
    e = read_etd()
    va, jobs = (e[e["var"] == v].set_index(["cnt", "year"]) for v in ("VA_Q15", "EMP"))
    d = pd.DataFrame({"log_productivity": np.log(va.Total / jobs.Total), "agr_share": jobs.Agriculture / jobs.Total * 100})
    return d.rename_axis(["iso3", "year"]).reset_index()


def main():
    p = pd.read_csv(OUT / "panel.csv")
    p["log_capital_per_worker"] = np.log(p.capital_per_worker)
    p = p[p.usable]
    main_, asean = p[p.in_etd], p[p.asean]
    y, x = "log_productivity", "agr_share"
    out = []

    def add(name, group, *args, **kw):
        r = fit(*args, **kw)
        out.append(r.assign(model=name, group=group))

    # The main table
    add("1 No fixed effects", "main", main_, y, [x], effects="none")
    add("2 Country + year effects", "main", main_, y, [x], boot=999)
    add("3 + controls (preferred)", "main", main_, y, [x, *CONTROLS], boot=999)
    add("4 + human and physical capital", "main", main_, y, [x, *CONTROLS, *INPUTS], boot=999)

    # Does model 3 survive other choices?
    full = [x, *CONTROLS]
    add("ASEAN only (9 countries)", "check", asean, y, full, boot=1)
    add("All countries with data", "check", p, y, full)
    add("Without Cambodia", "check", main_[main_.iso3 != "KHM"], y, full)
    cut = main_[full].quantile([0.01, 0.99])
    inside = ((main_[full] >= cut.loc[0.01]) & (main_[full] <= cut.loc[0.99])).all(axis=1)
    add("Without extreme values", "check", main_[inside], y, full)
    add("Up to 2019 (before Covid)", "check", main_[main_.year <= 2019], y, full)
    lag = main_[["iso3", "year", *full]].assign(year=lambda d: d.year + 5)
    add("Farm share 5 years earlier", "check", main_[["iso3", "year", y]].merge(lag, on=["iso3", "year"]), y, full)
    add("Country-specific trends", "check", main_, y, full, effects="country trends")
    five = main_[main_.year.isin(range(1993, 2024, 5))].sort_values(["iso3", "year"])
    step = five.groupby("iso3")[["year", y, *full]].diff()
    diff = five[["iso3", "year"]].join(step[[y, *full]])[step.year == 5]
    add("5-year changes", "check", diff, y, full, effects="year")
    add("ETD jobs and output data", "check", etd_panel(), y, [x])

    res = pd.concat(out, ignore_index=True)
    res.to_csv(OUT / "fe_results.csv", index=False)

    loo = pd.DataFrame([{"left_out": c, "coef": fit(main_[main_.iso3 != c], y, full).coef[0]} for c in sorted(main_.iso3.unique())])
    loo.to_csv(OUT / "fe_leave_one_out.csv", index=False)

    farm = res[res.variable == x]
    print(farm[["model", "coef", "low", "high", "p", "p_boot", "n", "countries", "r2_within"]].round(4).to_string(index=False))
    print("\nPreferred model and capital model, all variables")
    print(res[res.model.str.startswith(("3", "4"))][["model", "variable", "coef", "se", "p"]].round(4).to_string(index=False))
    print("\nLeave one country out: coef from", loo.loc[[loo.coef.idxmin(), loo.coef.idxmax()]].round(4).values.tolist())


if __name__ == "__main__":
    main()

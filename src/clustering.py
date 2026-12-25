"""Which countries does Cambodia resemble, and has that changed?

Each country is described by seven features, averaged over an early and a late window, then standardised so no
feature dominates because of its units. K-means is fitted on both windows together, so the groups mean the same
thing in each and a country can be seen to move between them. Ward hierarchical clustering is the cross-check.

Run after clean.py:  python src/clustering.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parents[1] / "data" / "processed"
WINDOWS = {"early": (1996, 2004), "late": (2015, 2023)}
MIN_YEARS = 5
# FDI is left out: it is negative in some years and over 50% of GDP in others, so it would drive the distances.
FEATURES = ["log_gdp_per_worker_ppp", "agr_share", "ind_share", "urban_pct", "human_capital", "investment_pct_gdp", "log_trade"]


def profiles():
    p = pd.read_csv(OUT / "panel.csv")
    p = p[p.usable & (p.in_etd | p.asean)]
    p["log_gdp_per_worker_ppp"], p["log_trade"] = np.log(p.gdp_per_worker_ppp), np.log(p.trade_pct_gdp)
    rows = []
    for w, (a, b) in WINDOWS.items():
        q = p[p.year.between(a, b)]
        g = q.groupby(["iso3", "country"])[FEATURES]
        rows.append(g.mean()[g.size() >= MIN_YEARS].reset_index().assign(window=w))
    d = pd.concat(rows, ignore_index=True)
    return d[d.groupby("iso3").window.transform("size") == 2].reset_index(drop=True)  # both windows needed


def kmeans(Z, k):
    return KMeans(k, n_init=50, random_state=0).fit(Z)


def stability(Z, k, runs=60):
    """Refit on random 80% samples; how similar are the groups? 1 = identical, 0 = no better than chance."""
    base, rng, scores = kmeans(Z, k).labels_, np.random.default_rng(0), []
    for _ in range(runs):
        i = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        scores.append(adjusted_rand_score(base[i], KMeans(k, n_init=5, random_state=0).fit_predict(Z[i])))
    return np.mean(scores)


def compare_k(Z):
    rows = []
    for k in range(2, 8):
        m = kmeans(Z, k)
        ward = AgglomerativeClustering(k).fit_predict(Z)
        rows.append({"k": k, "inertia": m.inertia_, "silhouette": silhouette_score(Z, m.labels_), "stability": stability(Z, k),
                     "agreement_with_ward": adjusted_rand_score(m.labels_, ward), "smallest_group": np.bincount(m.labels_).min()})
    return pd.DataFrame(rows)


def main(k=None):
    d = profiles()
    Z = StandardScaler().fit_transform(d[FEATURES])
    table = compare_k(Z)
    # k = 2 only separates rich from poor, so choose the best silhouette among k >= 3
    k = k or int(table[table.k >= 3].set_index("k").silhouette.idxmax())
    table["chosen"] = table.k == k

    labels = kmeans(Z, k).labels_
    order = d.assign(c=labels).groupby("c").agr_share.mean().sort_values(ascending=False).index  # 1 = most agrarian
    d["cluster"] = pd.Series(labels).map({c: i + 1 for i, c in enumerate(order)})
    d[["pc1", "pc2"]] = (pca := PCA(2).fit(Z)).transform(Z)

    raw = d.assign(gdp_per_worker_ppp=np.exp(d.log_gdp_per_worker_ppp), trade_pct_gdp=np.exp(d.log_trade))
    cols = ["gdp_per_worker_ppp", "agr_share", "ind_share", "urban_pct", "human_capital", "investment_pct_gdp", "trade_pct_gdp"]
    prof = raw.groupby("cluster")[cols].mean().assign(country_windows=d.groupby("cluster").size())

    near = []
    for w in WINDOWS:
        i = d.index[d.window == w]
        me = d.index[(d.window == w) & (d.iso3 == "KHM")][0]
        dist = pd.Series(np.linalg.norm(Z[i] - Z[me], axis=1), index=d.country[i]).drop("Cambodia").nsmallest(8)
        near.append(dist.rename("distance").reset_index().assign(window=w, rank=range(1, 9)))

    d.to_csv(OUT / "clusters.csv", index=False)
    table.to_csv(OUT / "cluster_choice_of_k.csv", index=False)
    prof.reset_index().to_csv(OUT / "cluster_profiles.csv", index=False)
    pd.concat(near).to_csv(OUT / "cambodia_neighbours.csv", index=False)

    print(f"{d.iso3.nunique()} countries, two windows; PCA keeps {pca.explained_variance_ratio_.sum():.0%} of variation")
    print(table.round(2).to_string(index=False), "\n\n", prof.round(1).to_string(), "\n")
    for w in WINDOWS:
        for c, g in d[d.window == w].groupby("cluster"):
            print(w, c, ", ".join(sorted(g.iso3)))
    print(pd.concat(near).pivot(index="rank", columns="window", values="country").to_string())
    return d, Z


if __name__ == "__main__":
    with threadpool_limits(1):  # the data is tiny; many threads only slow it down
        main()

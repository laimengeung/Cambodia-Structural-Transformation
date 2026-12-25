from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1] / "data" / "processed"


def test_every_country_has_both_windows_and_a_cluster():
    d = pd.read_csv(P / "clusters.csv")
    assert (d.groupby("iso3").window.nunique() == 2).all() and not d.duplicated(["iso3", "window"]).any()
    assert d.cluster.notna().all() and "KHM" in set(d.iso3)


def test_clusters_are_numbered_from_most_to_least_agrarian():
    assert pd.read_csv(P / "cluster_profiles.csv").sort_values("cluster").agr_share.is_monotonic_decreasing


def test_one_k_was_chosen():
    k = pd.read_csv(P / "cluster_choice_of_k.csv")
    assert k.chosen.sum() == 1 and k[k.chosen].k.item() == pd.read_csv(P / "clusters.csv").cluster.nunique()

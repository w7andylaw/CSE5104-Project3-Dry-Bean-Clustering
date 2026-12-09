"""Refit the selected models live, then trace three beans used in the presentation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from imm import assign, build_tree, leaf_rules
from run_clustering import FEATURE_SETS, ROOT, density_model, kmeans, read_beans


def main():
    features, varieties = read_beans(ROOT / "data" / "source.zip")
    columns = FEATURE_SETS["size_and_shape"]
    rows = [3352, 271, 1923]
    print("Three beans before revealing their varieties")
    print(features.loc[rows, columns].round(2).to_string())

    tuning = pd.read_csv(ROOT / "output" / "clustering" / "tuning.csv")
    chosen = tuning.loc[tuning.selected & tuning.feature_set.eq("size_and_shape")].set_index("method")
    scaler = StandardScaler().fit(features[columns])
    x = scaler.transform(features[columns])
    km = kmeans(x, int(chosen.at["k-means", "k"]))
    tree = build_tree(x, km.labels_, km.cluster_centers_)
    leaves, depth = assign(tree, x)
    rules = leaf_rules(tree, columns, scaler)
    hdb = chosen.loc["HDBSCAN"]
    hdb_groups = density_model("HDBSCAN", {"min_cluster_size": int(hdb.min_cluster_size),
                                          "min_samples": int(hdb.min_samples)}).fit_predict(x)
    db = chosen.loc["DBSCAN"]
    db_groups = density_model("DBSCAN", {"eps": db.eps, "min_samples": int(db.min_samples)}).fit_predict(x)

    summary = pd.DataFrame({"HDBSCAN": hdb_groups[rows], "DBSCAN": db_groups[rows],
                            "k-means": km.labels_[rows], "IMM": leaves[rows],
                            "rule_checks": depth[rows]}, index=rows)
    print("\nLive model assignments (-1 means unassigned)")
    print(summary.to_string())
    for row in rows:
        print(f"Bean {row}: {rules[leaves[row]]} -> IMM group {leaves[row]}.")
    print("\nVarieties revealed after fitting")
    print(varieties.iloc[rows].to_string())
    print(f"IMM and k-means disagree on {np.count_nonzero(leaves != km.labels_)} of {len(x)} beans.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

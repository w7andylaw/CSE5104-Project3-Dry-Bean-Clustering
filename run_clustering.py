"""Project 3 Part B. Run the label-free Dry Bean clustering experiment."""

import argparse
from itertools import combinations
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn import config_context
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from imm import assign, build_tree, leaf_rules


ROOT = Path(__file__).resolve().parent
SEED = 42
FEATURE_SETS = {"size_and_shape": ["area", "length_gap", "hull_gap"], "area_only": ["area"]}


# 1. Data preprocessing
def read_beans(archive):
    with ZipFile(archive) as source:
        member = next(name for name in source.namelist() if name.lower().endswith(".arff"))
        records, _ = arff.loadarff(StringIO(source.read(member).decode("utf-8-sig")))
    table = pd.DataFrame(records)
    features = pd.DataFrame({
        "area": table.Area,
        "length_gap": table.MajorAxisLength - table.MinorAxisLength,
        "hull_gap": table.ConvexArea - table.Area,
    })
    if table.shape != (13611, 17) or not np.isfinite(features).all().all():
        raise ValueError("Expected the complete UCI Dry Bean dataset with finite measurements.")
    return features, table.Class.str.decode("ascii").rename("variety")


def partition_metrics(x, labels):
    keep = labels >= 0
    count = np.unique(labels[keep]).size
    score = np.nan
    if 1 < count < keep.sum():
        score = float(silhouette_score(x[keep], labels[keep]))
    return {"clusters": count, "coverage": keep.mean(), "silhouette_assigned": score}


def kmeans(x, k):
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x)


# 2. Baseline evaluation and label-free hyperparameter selection
def choose_k(x):
    candidates = []
    best_score = -np.inf
    for k in range(2, 11):
        fit = kmeans(x, k)
        metrics = partition_metrics(x, fit.labels_)
        candidates.append({"method": "k-means", "k": k, **metrics})
        if metrics["silhouette_assigned"] > best_score:
            best = fit
            best_score = metrics["silhouette_assigned"]
    return best, candidates


def density_model(method, params):
    if method == "DBSCAN":
        return DBSCAN(**params, algorithm="kd_tree", n_jobs=1)
    return HDBSCAN(**params, algorithm="kd_tree", n_jobs=1)


def density_grid(method, x):
    if method == "HDBSCAN":
        for size in (50, 150, 400):
            for neighbors in (10, 25):
                yield {"min_cluster_size": size, "min_samples": neighbors}
    else:
        for neighbors in (10, 25):
            nearest = NearestNeighbors(n_neighbors=neighbors, algorithm="kd_tree").fit(x)
            # Query x explicitly so the point itself counts, as in DBSCAN.
            radii = nearest.kneighbors(x)[0][:, -1]
            for eps in np.unique(np.quantile(radii, [0.80, 0.90, 0.95])):
                yield {"eps": max(float(eps), np.finfo(float).eps), "min_samples": neighbors}


def choose_density(method, x):
    candidates = []
    best_key = None
    for params in density_grid(method, x):
        labels = density_model(method, params).fit_predict(x)
        metrics = partition_metrics(x, labels)
        score = metrics["silhouette_assigned"]
        coverage = metrics["coverage"]
        # Score assigned beans by silhouette and charge -1 per unassigned bean.
        objective = coverage * (score + 1) - 1
        key = (np.isfinite(score), objective if np.isfinite(score) else -np.inf, coverage)
        candidates.append({"method": method, **params, **metrics, "density_objective": objective})
        if best_key is None or key > best_key:
            best_key = key
            best_params, best_labels = params, labels
    return best_params, best_labels, candidates


# 3. Novel technique fitting/application
def fit_partitions(x, reference, density_params, density_labels=None):
    k = reference.n_clusters
    labels = {"k-means": reference.labels_,
              "Ward": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)}
    for name, params in density_params.items():
        if density_labels is None:
            labels[name] = density_model(name, params).fit_predict(x)
        else:
            labels[name] = density_labels[name]
    tree = build_tree(x, reference.labels_, reference.cluster_centers_)
    labels["IMM"], checks = assign(tree, x)
    return labels, tree, checks


def within_cluster_ss(x, labels):
    total = 0.0
    for cluster in np.unique(labels):
        group = x[labels == cluster]
        total += np.square(group - group.mean(axis=0)).sum()
    return total


def compare_partitions(a, b):
    """Disregard noise in ARI, but keep it in the denominator for coverage."""
    assigned = (a >= 0) & (b >= 0)
    groups_a = np.unique(a[assigned]).size
    groups_b = np.unique(b[assigned]).size
    ari = np.nan
    if assigned.sum() >= 2:
        ari = adjusted_rand_score(a[assigned], b[assigned])
    return {"joint_coverage": assigned.mean(), "ari_assigned": ari,
            "groups_a_on_overlap": groups_a, "groups_b_on_overlap": groups_b}


def stability(raw, subsets, k, density_params):
    fits = []
    for rows in subsets:
        x = StandardScaler().fit_transform(raw[rows])
        labels, _, _ = fit_partitions(x, kmeans(x, k), density_params)
        fits.append(labels)
    results = []
    for a, b in combinations(range(len(subsets)), 2):
        shared, ia, ib = np.intersect1d(subsets[a], subsets[b], return_indices=True)
        for method in fits[a]:
            metrics = compare_partitions(fits[a][method][ia], fits[b][method][ib])
            results.append({"method": method, "sample_a": a, "sample_b": b,
                            "shared_beans": len(shared), **metrics})
    return pd.DataFrame(results)


def experiment(features, name, columns, subsets):
    raw = features[columns].to_numpy(dtype=float)
    scaler = StandardScaler().fit(raw)
    x = scaler.transform(raw)
    reference, tuning = choose_k(x)
    k = reference.n_clusters
    density_params, density_labels = {}, {}
    for method in ("DBSCAN", "HDBSCAN"):
        params, labels, trials = choose_density(method, x)
        density_params[method] = params
        density_labels[method] = labels
        tuning.extend(trials)
    for row in tuning:
        method = row["method"]
        if method == "k-means":
            row["selected"] = row["k"] == k
        else:
            row["selected"] = all(row[key] == value for key, value in density_params[method].items())
    partitions, tree, checks = fit_partitions(x, reference, density_params, density_labels)
    print(f"{name}: selected k={k}. Refitting all five methods on {len(subsets)} subsamples.", flush=True)
    pairs = stability(raw, subsets, k, density_params)
    results = []
    for method, labels in partitions.items():
        summary = partition_metrics(x, labels)
        replicates = pairs.loc[pairs.method == method]
        summary.update(stability_ari=replicates.ari_assigned.mean(),
                       valid_stability_pairs=replicates.ari_assigned.count(),
                       pairs_with_multiple_groups_in_both=(
                           (replicates.groups_a_on_overlap > 1) &
                           (replicates.groups_b_on_overlap > 1)).sum(),
                       stability_joint_coverage=replicates.joint_coverage.mean())
        if method == "IMM":
            summary["wcss_ratio_to_kmeans"] = within_cluster_ss(x, labels) / reference.inertia_
            summary["median_rule_checks"] = np.median(checks)
        results.append({"method": method, **summary})
    rules = leaf_rules(tree, columns, scaler)
    assignments = pd.DataFrame(partitions).assign(IMM_checks=checks)
    assignments.index.name = "source_row"
    tables = {"metrics": pd.DataFrame(results), "tuning": pd.DataFrame(tuning),
              "stability": pairs, "imm_rules": pd.DataFrame(rules.items(), columns=["cluster", "rule"])}
    return assignments, tables


# 4. Error or failure-mode inspection (variety labels are joined only here)
def inspect_groups(features, varieties, assignments):
    tables = []
    for method in ("k-means", "Ward", "DBSCAN", "HDBSCAN", "IMM"):
        annotated = features.assign(cluster=assignments[method], variety=varieties)
        groups = annotated.groupby("cluster")
        profiles = groups[features.columns.tolist()].median().add_prefix("median_")
        counts = pd.crosstab(annotated.cluster, annotated.variety).add_prefix("n_")
        tables.append(profiles.join(counts).assign(beans=groups.size(), method=method).reset_index())
    # One row per inspected bean and reason. Cluster -1 denotes noise.
    masks = {"IMM and k-means disagree": assignments.IMM != assignments["k-means"],
             "HDBSCAN left unassigned": assignments.HDBSCAN == -1}
    cases = []
    for reason, mask in masks.items():
        selected = assignments.index[mask][:3]
        cases.append(features.loc[selected].join(assignments.loc[selected]).join(varieties)
                     .assign(reason=reason).rename_axis("source_row").reset_index())
    return pd.concat(tables, ignore_index=True), pd.concat(cases, ignore_index=True)


def run(source, output):
    features, varieties = read_beans(source)
    rng = np.random.default_rng(SEED)
    subsets = [np.sort(rng.choice(len(features), int(0.7 * len(features)), replace=False))
               for _ in range(5)]
    outputs, assignments = {}, {}
    for name, columns in FEATURE_SETS.items():
        print(f"{name}: tuning on {len(features):,} beans.", flush=True)
        frame, tables = experiment(features, name, columns, subsets)
        assignments[name] = frame
        for table_name, table in tables.items():
            outputs.setdefault(table_name, []).append(table.assign(feature_set=name))
    for name, frame in assignments.items():
        profiles, cases = inspect_groups(features, varieties, frame)
        outputs.setdefault("cluster_profiles", []).append(profiles.assign(feature_set=name))
        outputs.setdefault("inspection_cases", []).append(cases.assign(feature_set=name))
        outputs.setdefault("assignments", []).append(frame.join(varieties).reset_index().assign(feature_set=name))
    control = []
    for method in ("k-means", "Ward", "DBSCAN", "HDBSCAN", "IMM"):
        comparison = compare_partitions(assignments["size_and_shape"][method].to_numpy(),
                                        assignments["area_only"][method].to_numpy())
        control.append({"method": method, **comparison})
    outputs["area_comparison"] = [pd.DataFrame(control)]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        staging = Path(staging)
        for table_name, parts in outputs.items():
            pd.concat(parts, ignore_index=True).to_csv(staging / f"{table_name}.csv", index=False)
        for result in staging.iterdir():
            result.replace(output / result.name)
    print(pd.concat(outputs["metrics"])[["feature_set", "method", "clusters", "coverage",
                                         "silhouette_assigned", "stability_ari"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "source.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "clustering")
    args = parser.parse_args()
    with threadpool_limits(limits=1), config_context(working_memory=96):
        run(args.source, args.output)

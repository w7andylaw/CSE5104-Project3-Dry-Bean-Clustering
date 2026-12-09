"""Iterative Mistake Minimization for an existing k-means fit (Moshkovitz et al., 2020)."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    cluster: int | None = None
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


def best_cut(x, reference, centers, active_centers):
    """Find a center-separating cut that sends the fewest beans away from their center."""
    best = None
    for feature in range(x.shape[1]):
        sites = centers[active_centers, feature]
        if sites.min() == sites.max():
            continue
        values = x[:, feature]
        assigned_sites = centers[reference, feature]
        candidates = np.unique(np.concatenate((values, sites)))
        candidates = candidates[(candidates >= sites.min()) & (candidates < sites.max())]
        # A mistake means exactly one of the bean and its assigned center goes left.
        beans_left = np.searchsorted(np.sort(values), candidates, side="right")
        sites_left = np.searchsorted(np.sort(assigned_sites), candidates, side="right")
        both_left = np.searchsorted(np.sort(np.maximum(values, assigned_sites)), candidates, side="right")
        mistakes = beans_left + sites_left - 2 * both_left
        i = np.argmin(mistakes)
        choice = (int(mistakes[i]), feature, float(candidates[i]))
        if best is None or choice < best:
            best = choice
    if best is None:
        raise ValueError("IMM needs distinct reference centers.")
    return best[1], best[2]


def build_tree(x, reference, centers):
    """Misrouted beans stop voting on deeper cuts but are still assigned at prediction."""
    def build(points, labels, ids):
        if len(ids) == 1:
            return Node(cluster=int(ids[0]))
        feature, cut = best_cut(points, labels, centers, ids)
        goes_left = points[:, feature] <= cut
        center_left = centers[labels, feature] <= cut
        left = goes_left & center_left
        right = ~goes_left & ~center_left
        split = centers[ids, feature] <= cut
        return Node(feature=feature, threshold=cut,
                    left=build(points[left], labels[left], ids[split]),
                    right=build(points[right], labels[right], ids[~split]))

    return build(x, reference, np.arange(len(centers)))


def assign(tree, x):
    """Return the leaf cluster and actual number of decisions for every bean."""
    labels = np.empty(len(x), dtype=int)
    depths = np.empty(len(x), dtype=int)

    def visit(node, rows, depth):
        if node.cluster is not None:
            labels[rows] = node.cluster
            depths[rows] = depth
            return
        mask = x[rows, node.feature] <= node.threshold
        visit(node.left, rows[mask], depth + 1)
        visit(node.right, rows[~mask], depth + 1)

    visit(tree, np.arange(len(x)), 0)
    return labels, depths


def leaf_rules(tree, feature_names, scaler):
    """Translate the standardized splits back to the original pixel measurements."""
    def visit(node, path):
        if node.cluster is not None:
            return [(node.cluster, " AND ".join(path))]
        j = node.feature
        threshold = node.threshold * scaler.scale_[j] + scaler.mean_[j]
        name = feature_names[j]
        return (visit(node.left, path + [f"{name} <= {threshold:.12g}"])
                + visit(node.right, path + [f"{name} > {threshold:.12g}"]))

    return dict(visit(tree, []))

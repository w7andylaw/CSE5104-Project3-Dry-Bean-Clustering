# Project 3 · Grouping dry beans by appearance

Run the five clustering methods from the Part A proposal on all 13,611 beans. Each bean keeps its zero-based row number from the UCI archive. The scripts fit and tune using measurements alone. They join variety labels afterward to describe the groups and inspect individual beans.

## Run

From this folder, use Python 3.12 and the included data archive.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_clustering.py
python plot_results.py
python demo_beans.py
```

The default results directory is `output/clustering`. Use `--source PATH` for another copy of the UCI Dry Bean ZIP or `--output DIRECTORY` for a separate run. Exact silhouettes and full Ward clustering require quadratic distance computations. Run one experiment at a time on a laptop.

The second command saves the three presentation figures under `output/figures`. The third reads the selected settings from the default results directory, refits the models, prints the path for each demo bean, and then reveals its recorded variety.

## Data and preprocessing

`data/source.zip` is the same archive used in Project 2, SHA-256 `0a64eff5be87f48c3dbbfc0a12a56c5d5b5167ef8e61cd45d69b3e7c7130c06f`. Source: Murat Köklü and İlker Ali Özkan (2020), [UCI Dry Bean Dataset](https://doi.org/10.24432/C50S4B).

The primary experiment uses area in square pixels, major axis minus minor axis in pixels, and convex hull area minus bean area in square pixels. The control repeats the pipeline with area alone. Each run standardizes its own input columns. All original records are retained.

## Model selection and evaluation

- **k-means, Ward, and IMM.** Evaluate 2 through 10 k-means clusters with 10 starts each, then choose the highest mean Euclidean silhouette over all beans. Ties favor smaller k. Fit Ward at the same k. Build IMM from the selected k-means centers. Every IMM split separates centers and minimizes the number of beans sent away from their reference center. Beans separated from their center stop influencing later splits. All beans still reach a leaf. [IMM algorithm, section 5](https://proceedings.mlr.press/v119/moshkovitz20a.html)
- **DBSCAN and HDBSCAN.** Test minimum neighbor counts of 10 and 25. For DBSCAN, try radii at the 80th, 90th, and 95th percentiles of the corresponding neighbor distances. For HDBSCAN, try minimum cluster sizes of 50, 150, and 400. Use the default excess-of-mass selection. For each method, select the highest coverage-weighted silhouette, assigning a score of −1 to each unassigned bean. Report the ordinary assigned-only silhouette and coverage separately. Settings with fewer than two scorable clusters have undefined silhouette. If every setting is undefined, keep the one with the highest coverage and report the missing score. [scikit-learn HDBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.HDBSCAN.html)
- **Stability.** Draw five 70% row subsamples without replacement using seed 42. Refit the scaler and all models for each subsample with the full-data settings fixed. Compare the ten pairs on shared beans assigned in both runs. Compute the standard adjusted Rand index (ARI) whenever at least two such beans exist. Also report joint coverage and how often both partitions retain at least two groups on the overlap. If both runs place the entire overlap in one group, ARI equals 1 even though they have recovered no separation there.
- **Interpretability.** For the same standardized features and k, divide the sum of squared distances to IMM leaf means by the corresponding k-means sum. A ratio of 1.05 means 5% higher within-cluster sum of squares. Rule checks are the actual decisions traversed by each bean. Raw-unit thresholds are rounded for display.
- **Area control.** Retune all methods using area alone. Compare the resulting groups against the size-and-shape groups using ARI and joint coverage. This tests the whole grouping procedure, including any change in selected k. Cluster numbers are local to each fit.

## Inspect the results

| File in `output/clustering/` | Contents |
| --- | --- |
| `metrics.csv` | Group count, assigned fraction, silhouette, stability, IMM cost ratio and median rule checks |
| `tuning.csv` | Candidate settings, selection scores, selected flags |
| `stability.csv` | Per-pair resampling results with overlap counts |
| `area_comparison.csv` | Agreement between the primary experiment and the area-only control |
| `imm_rules.csv` | A rule in original units for each IMM leaf |
| `cluster_profiles.csv` | Group sizes, median measurements and variety counts, including noise |
| `inspection_cases.csv` | First three source rows, where available, for each inspection reason and feature set |
| `assignments.csv` | Per-bean cluster IDs, IMM rule counts, and observed variety |

For a failure case, trace a bean in `inspection_cases.csv` through its IMM rule and compare its leaf with its k-means assignment. The two methods share center IDs within a feature set. Alternatively, use a bean labeled −1 by HDBSCAN to examine what manual review would involve. A noise label records a decision to leave a bean unassigned. The dataset provides no verified defect labels.

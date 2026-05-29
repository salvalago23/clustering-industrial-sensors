# Unsupervised Clustering on Industrial Machine Sensors

Comparative study of unsupervised clustering algorithms (K-Means, DBSCAN, Agglomerative) applied to an IoT sensor dataset from industrial machines. Includes systematic hyperparameter search, preprocessing experiments, and critical analysis of when each algorithm succeeds or fails.

## Dataset

944 measurements from industrial machine sensors with 9 features:

| Feature | Description |
|---|---|
| `footfall` | Foot traffic near the machine |
| `AQ` | Air quality index |
| `USS` | Ultrasonic sensor reading |
| `CS` | Current sensor |
| `VOC` | Volatile organic compounds |
| `RP` | Rotational position |
| `IP` | Input power |
| `Temperature` | Machine temperature |
| `fail` | Ordinal failure indicator (0–3) |

## What the notebook covers

### 1. Preprocessing experiments

Four preprocessing strategies are compared, each yielding different clustering results:
- **Original scaled** (MinMaxScaler)
- **Outlier removal** (IQR method) + scaling
- **One-hot encoding** of the ordinal `fail` variable → critical analysis of why this inflates dimensionality and distorts distance metrics
- **Binary encoding** of `fail` → analysis of why naive binary-to-integer conversion produces a scaling artifact

### 2. Algorithm comparison

**K-Means**: evaluated with silhouette score across k=2…8. Consistently produces balanced, interpretable clusters.

**DBSCAN**: exhaustive grid search over:
- `eps` ∈ [0.1, 2.0] with step 0.1
- `min_samples` ∈ [3, 15]

Results shown as a heatmap with a conditional mask filtering out configurations that produce fewer than 3 clusters. Conclusion: DBSCAN consistently assigns 928+ samples to a single cluster on this dataset — demonstrating it is ill-suited for compact, evenly-distributed industrial data.

**Agglomerative Clustering**: hierarchical approach with dendrogram visualization to determine the natural number of clusters.

### 3. Cluster profiling

Polar coordinate plots (Plotly Express) for each cluster centroid, giving an intuitive visual "fingerprint" of each machine operating mode.

### 4. Critical analysis

The notebook argues (with empirical results) why:
- DBSCAN requires density discontinuities that are absent in this dataset
- One-hot encoding of ordinal variables is counterproductive
- K-Means with k=3 is the best fit, aligning with the 3 distinct machine states visible in the data

## Quick start

```bash
uv venv
uv pip install -r requirements.txt

jupyter notebook clustering_notebook.ipynb
```

`data.csv` must be in the same directory as the notebook (already included).

## Dependencies

| Package | Role |
|---|---|
| `scikit-learn` | KMeans, DBSCAN, AgglomerativeClustering, silhouette_score, scalers |
| `pandas` | Data loading and manipulation |
| `numpy` | Array operations |
| `matplotlib` / `seaborn` | Static plots, heatmaps, dendrogram |
| `plotly` | Interactive polar cluster profile plots |
| `scipy` | `dendrogram`, `linkage` for hierarchical clustering |

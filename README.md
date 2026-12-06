# k-means

k-means clustering and PCA written from scratch with numpy, tested on scikit-learn's iris and wine datasets.

## k-means

k-means splits unlabelled data into k groups. Every point belongs to the group of its nearest centroid, and the aim is to choose centroids that minimise the total squared distance from each point to its centroid.

1. Standardise the data (mean 0, standard deviation 1 for every measurement)
2. Pick k random points as the starting centroids
3. Assign every point to its closest centroid
4. Move each centroid to the mean of the points assigned to it
5. Repeat steps 3–4 until the assignments stop changing or you hit the step limit
6. Run steps 2–5 several times from different random starts and keep the run with the lowest inertia

## PCA

PCA finds the directions (principal components) that capture the most variance in the data. I compute the covariance matrix of the standardised data, take its eigenvectors, sort them by eigenvalue and project the data onto the first few. This lets me draw 13-dimensional data in 2D.

## Measuring the clusters

- **Accuracy**: the share of points clustered with their true class. Cluster numbers are arbitrary, so I try every pairing of clusters with classes and keep the best.
- **Inertia**: the sum of squared distances from each point to its centroid. Lower is tighter.
- **Silhouette**: s(i) = (b(i) − a(i)) / max(a(i), b(i)), where a(i) is the mean distance to the rest of its own cluster and b(i) is the mean distance to the nearest other cluster. Near 1 means it's in the right cluster, 0 means it's on the boundary, near −1 means it's probably in the wrong one.

## Results

| Data | Accuracy | Silhouette |
|---|---|---|
| Iris, 4 measurements | 125/150 (83.3%) | 0.460 |
| Wine, 13 measurements | 172/178 (96.6%) | 0.285 |
| Wine, first 2 principal components | 172/178 (96.6%) | 0.560 |

Silhouette is measured in whatever space the clustering ran in, so the two wine rows aren't directly comparable.

### Iris

Setosa separates cleanly. Versicolor and virginica overlap, which is where all the mistakes are.

![Iris clusters by petal length and width](figures/iris_petals.png)

### Wine

The first two principal components keep 55% of the variance.

![Explained variance per principal component](figures/wine_explained_variance.png)

Plotted against those two components, the three regions already form three groups:

![Wines on PC1 and PC2, coloured by true region](figures/wine_pc1_pc2.png)

k-means on just those two components does as well as k-means on all 13 measurements:

![k-means clusters on PC1 and PC2](figures/wine_kmeans_pca.png)

## Layout

```
kmeans/      the library: KMeans, PCA, standardise, accuracy, dataset loaders
examples/    the experiments above, plus a step-by-step PCA walkthrough on toy data
figures/     output plots
tests/       a few sanity checks
```

## Running it

```
pip install -r requirements.txt
python3 -m examples.iris_kmeans
python3 -m examples.wine_kmeans
python3 -m examples.wine_pca_kmeans
python3 -m examples.pca_toy
python3 -m pytest
```

Run these from the repo root. Plots are saved to `figures/`.

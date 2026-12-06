"""k-means on the iris dataset. Run from the repo root: python3 -m examples.iris_kmeans"""

import os

import numpy as np

from kmeans import KMeans, standardise, compare_to_truth, accuracy, load_iris_data


def main():
    np.random.seed(0)  # same random starting centroids every run, so the results are repeatable
    os.makedirs("figures", exist_ok=True)

    raw, species, feature_names, species_names = load_iris_data()
    data = standardise(raw)

    K = 3
    model = KMeans(K).fit(data)

    # clustering uses all 4 features, but 4D data can't be drawn directly, so show the same
    # clusters in two 2D views: petals (columns 2, 3), which separate the species best,
    # and sepals (columns 0, 1). PCA would be the general way to do this.
    for cols, filename in [((2, 3), "iris_petals.png"), ((0, 1), "iris_sepals.png")]:
        axis_labels = [f"{feature_names[c]} (standardised)" for c in cols]
        model.plot(cols, axis_labels, f"figures/{filename}")

    # there are 3 real species, so check how well K=3 recovers them
    compare_to_truth(model.labels, species, species_names, row_label="species")
    acc, correct = accuracy(model.labels, species)

    print(f"\nresults for K={K}")
    print(f"  accuracy:   {correct}/{len(species)} flowers clustered correctly ({acc:.1%})")
    print(f"  silhouette: {model.silhouette():.3f}  (-1 to 1, higher = better separated clusters)")
    print(f"  inertia:    {model.inertia():.1f}  (sum of squared distances to centroids, lower = tighter)")


if __name__ == "__main__":
    main()

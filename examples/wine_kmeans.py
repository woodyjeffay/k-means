"""
k-means on the wine dataset, using all 13 measurements. Run from the repo root: python3 -m examples.wine_kmeans

Wine dataset:
178 instances
13 numeric, predictive attributes and the class
Attributes: Alcohol
            Malic acid
            Ash
            Alcalinity of ash
            Magnesium
            Total phenols
            Flavanoids
            Nonflavanoid phenols
            Proanthocyanins
            Color intensity
            Hue
            OD280/OD315 of diluted wines
            Proline
Three classes:
            Class 1: Wines from the first region (denoted as "class_0")
            Class 2: Wines from the second region (denoted as "class_1")
            Class 3: Wines from the third region (denoted as "class_2")
"""

import os

import numpy as np

from kmeans import KMeans, standardise, compare_to_truth, accuracy, load_wine_data


def main():
    np.random.seed(0)
    os.makedirs("figures", exist_ok=True)

    raw, region, feature_names, region_names = load_wine_data()
    # standardising matters much more here than for iris: proline is in the hundreds/thousands,
    # hue is around 1, so without it proline would decide the clusters on its own
    data = standardise(raw)

    K = 3
    model = KMeans(K).fit(data)

    # 13D can't be drawn, so show the clusters in two 2D views of hand-picked features.
    # (examples/wine_pca_kmeans.py uses PCA to pick the 2D view instead)
    views = [
        ((6, 12), "wine_flavanoids_proline.png"),  # flavanoids vs proline
        ((0, 9), "wine_alcohol_colour.png"),       # alcohol vs color intensity
    ]
    for cols, filename in views:
        axis_labels = [f"{feature_names[c]} (standardised)" for c in cols]
        model.plot(cols, axis_labels, f"figures/{filename}")

    compare_to_truth(model.labels, region, region_names, row_label="region")
    acc, correct = accuracy(model.labels, region)

    print(f"\nresults for K={K}")
    print(f"  accuracy:   {correct}/{len(region)} wines clustered correctly ({acc:.1%})")
    print(f"  silhouette: {model.silhouette():.3f}  (-1 to 1, higher = better separated clusters)")
    print(f"  inertia:    {model.inertia():.1f}  (sum of squared distances to centroids, lower = tighter)")


if __name__ == "__main__":
    main()

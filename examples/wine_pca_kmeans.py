"""PCA on the wine dataset, then k-means on the first two components. Run from the repo root: python3 -m examples.wine_pca_kmeans"""

import os

import numpy as np
import matplotlib.pyplot as plt

from kmeans import KMeans, PCA, standardise, compare_to_truth, accuracy, load_wine_data


def plot_explained_variance(pca, filename):
    """Bars for each component's share of the variance, line for the running total."""
    ks = np.arange(1, len(pca.explained_variance) + 1)
    fig, ax = plt.subplots()
    ax.bar(ks, pca.explained_variance * 100, color="#b6d5f8", label="this component")
    ax.plot(ks, np.cumsum(pca.explained_variance) * 100, marker="o", color="#257de0",
            linewidth=2, label="cumulative")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance (%)")
    ax.set_xticks(ks)
    ax.legend()
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def plot_by_region(reduced, pca, region, region_names, filename):
    """PC1 vs PC2, coloured by the true region."""
    colours = ["#257de0", "#f47230", "#00b894"]
    markers = ["o", "s", "^"]   # shape as well as colour, so it reads in greyscale / colour-blind
    fig, ax = plt.subplots()
    for r, name in enumerate(region_names):
        pts = reduced[region == r]
        ax.scatter(pts[:, 0], pts[:, 1], c=colours[r], marker=markers[r],
                   s=30, edgecolors="white", linewidths=0.5, label=name)
    ax.set_xlabel(f"PC1 ({pca.explained_variance[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance[1]:.0%} of variance)")
    ax.legend(title="true region")
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def main():
    np.random.seed(0)
    os.makedirs("figures", exist_ok=True)

    raw, region, feature_names, region_names = load_wine_data()
    standardised_data = standardise(raw)

    # squash the 13 measurements down to 2
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(standardised_data)
    print("explained variance per component (%):", np.round(pca.explained_variance * 100, 1))
    print(f"PC1 + PC2 keep {pca.total_explained_variance():.1%} of the variance")

    plot_explained_variance(pca, "figures/wine_explained_variance.png")
    plot_by_region(reduced, pca, region, region_names, "figures/wine_pc1_pc2.png")

    # --- k-means on the 2D PCA data vs on all 13 standardised features ---
    K = 3
    pca_model = KMeans(K).fit(reduced)
    pca_model.plot((0, 1), ["PC1", "PC2"], "figures/wine_kmeans_pca.png")
    full_model = KMeans(K).fit(standardised_data)

    for label, model in [("PCA (2 components)", pca_model), ("all 13 features", full_model)]:
        print(f"\n=== k-means K={K} on {label} ===")
        compare_to_truth(model.labels, region, region_names, row_label="region")
        acc, correct = accuracy(model.labels, region)
        print(f"  accuracy:   {correct}/{len(region)} wines clustered correctly ({acc:.1%})")
        # silhouette/inertia are measured in each model's own space, so don't compare them across spaces
        print(f"  silhouette: {model.silhouette():.3f}")


if __name__ == "__main__":
    main()

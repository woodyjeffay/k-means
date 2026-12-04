from itertools import permutations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris


def load_iris_data():
    """Iris: 150 flowers x 4 measurements, plus the true species (0, 1, 2) for checking."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def standardise(data):
    """Give every feature mean 0 and standard deviation 1, so no feature dominates the distance."""
    return (data - data.mean(axis=0)) / data.std(axis=0)


class KMeans:
    def __init__(self, K, max_steps=100, n_init=10):
        self.K = K
        self.max_steps = max_steps
        self.n_init = n_init   # number of random restarts; the run with the lowest inertia is kept
        self.centroids = None  # (K, D), set by fit
        self.labels = None     # (N,), closest centroid per training point, set by fit
        self.data = None       # training data, kept for the metrics and plotting

    def _init_centroids(self, data):
        # pick K distinct data points as the starting centroids
        # works for any number of dimensions and any scale, and every centroid starts next to real data
        idx = np.random.choice(len(data), self.K, replace=False)
        return data[idx].astype(float)

    def _assign(self, data):
        # distance from each point to each centroid - one row per point, shape (n, K)
        # data shape (N, D), centroids shape (K, D) where D is dimensions (we are working in two dimension, but can be any number)
        # we need to make them compatible shapes
        # data[:, None, :] -> shape (N, 1, D)
        # centroids[None, :, :] -> shape [1, K, D]
        # subtraction gives shape (N, K, D)
        # norm computes Euclidean distance along axis 2 (D dimension)
        # final answer, dists, has shape (N, K)
        dists = np.linalg.norm(data[:, None, :] - self.centroids[None, :, :], axis=2)
        # index of the closest centroid per point
        return dists.argmin(axis=1)

    def fit(self, data):
        # k-means can get stuck in a poor solution depending on where it starts,
        # so run it n_init times from different random starts and keep the tightest result
        self.data = data
        best = None
        for _ in range(self.n_init):
            self._fit_once(data)
            score = self.inertia()
            if best is None or score < best[0]:
                best = (score, self.centroids.copy(), self.labels.copy())
        _, self.centroids, self.labels = best
        return self

    def _fit_once(self, data):
        # initialise centroids
        self.centroids = self._init_centroids(data)
        labels = None
        # loop through number of training steps
        for _ in range(self.max_steps):
            new_labels = self._assign(data)
            if labels is not None and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(self.K):
                group = data[labels == j]
                if len(group) > 0:
                    # if group exists, re-centre on the mean
                    self.centroids[j] = group.mean(axis=0)
                else:
                    # if not, reinitalise centroid at random location
                    self.centroids[j] = data[np.random.randint(len(data))]
        # once looped through n steps, store the closest centroid per point
        self.labels = labels

    def inertia(self):
        """Sum of squared distances from each point to its own centroid (lower = tighter)."""
        # inertia is basically the sum of the squared error
        # k-means aims to minimise
        # only measures how tight each cluster is, says nothing about how far apart the clusters are
        return ((self.data - self.centroids[self.labels]) ** 2).sum()

    def silhouette(self):
        """Mean silhouette score in [-1, 1] (higher = better separated). Undefined for K = 1."""
        # s(i) = (b(i) - a(i)) / max(a(i), b(i))
        # where a(i) is the mean distance to the other points in its own cluster (how well it fits where it is)
        # and b(i) s the mean distance to the points in the nearest other cluster (how close it is to its best alternative)
        if self.K < 2:
            return np.nan
        data, labels = self.data, self.labels
        D = np.linalg.norm(data[:, None] - data[None, :], axis=2)  # (n, n) pairwise distances
        s = np.zeros(len(data))
        for i in range(len(data)):
            same = labels == labels[i]
            if same.sum() <= 1:
                continue  # singleton cluster -> s = 0
            a = D[i, same].sum() / (same.sum() - 1)  # mean distance to own cluster, excluding self
            b = min(D[i, labels == j].mean() for j in range(self.K)
                    if j != labels[i] and (labels == j).any())  # nearest other cluster
            s[i] = (b - a) / max(a, b)
        return s.mean()

    def plot(self, cols=(0, 1), axis_labels=None, filename=None):
        """Scatter two of the data's columns (cols), coloured by cluster, and save to filename."""
        x, y = cols
        colours = plt.get_cmap("tab10").colors  # 10 colours, enough for K up to 10
        plt.figure()
        for j in range(self.K):
            group = self.data[self.labels == j]
            plt.scatter(group[:, x], group[:, y], color=colours[j], label=f"Cluster {j}")
            plt.scatter(self.centroids[j, x], self.centroids[j, y], color=colours[j],
                        marker="X", s=200, edgecolors="black")

        if axis_labels:
            plt.xlabel(axis_labels[0])
            plt.ylabel(axis_labels[1])
        plt.legend()
        plt.title(f"k-means, K={self.K}")
        plt.savefig(filename or f'{self.K}_figure.png')
        plt.close()


def compare_to_truth(labels, truth, class_names):
    """Print how many flowers of each true species landed in each cluster."""
    K = labels.max() + 1
    print("\n" + "species".ljust(12) + "".join(f"cluster {j}".rjust(11) for j in range(K)))
    for c, name in enumerate(class_names):
        counts = [np.sum((truth == c) & (labels == j)) for j in range(K)]
        print(name.ljust(12) + "".join(str(n).rjust(11) for n in counts))


def accuracy(labels, truth):
    """Fraction of points clustered correctly, plus how many that is.

    Cluster numbers are arbitrary (cluster 0 needn't be species 0), so try every
    one-to-one pairing of clusters with species and keep the one that gets the most right.
    Needs K <= number of species.
    """
    K = int(labels.max()) + 1
    n_classes = int(truth.max()) + 1
    best = 0
    for species_for_cluster in permutations(range(n_classes), K):
        # species_for_cluster[j] is the species cluster j stands for
        predicted = np.array(species_for_cluster)[labels]
        best = max(best, np.sum(predicted == truth))
    return best / len(truth), best


def main():
    raw, species, feature_names, species_names = load_iris_data()
    data = standardise(raw)

    K = 3
    model = KMeans(K).fit(data)

    # clustering uses all 4 features, but 4D data can't be drawn directly, so show the same
    # clusters in two 2D views: petals (columns 2, 3), which separate the species best,
    # and sepals (columns 0, 1). PCA would be the general way to do this.
    for cols, filename in [((2, 3), f"{K}_figure.png"), ((0, 1), f"{K}_figure_sepal.png")]:
        axis_labels = [f"{feature_names[c]} (standardised)" for c in cols]
        model.plot(cols, axis_labels, filename)

    # there are 3 real species, so check how well K=3 recovers them
    compare_to_truth(model.labels, species, species_names)
    acc, correct = accuracy(model.labels, species)

    print(f"\nresults for K={K}")
    print(f"  accuracy:   {correct}/{len(species)} flowers clustered correctly ({acc:.1%})")
    print(f"  silhouette: {model.silhouette():.3f}  (-1 to 1, higher = better separated clusters)")
    print(f"  inertia:    {model.inertia():.1f}  (sum of squared distances to centroids, lower = tighter)")


if __name__ == "__main__":
    main()

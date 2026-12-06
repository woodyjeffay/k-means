"""k-means clustering, written from scratch with numpy."""

import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    def __init__(self, K, max_steps=100, n_init=10):
        """Initialise the variables"""
        self.K = K # number of centroids to initialise
        self.max_steps = max_steps # how many times to recalc the centroids
        self.n_init = n_init   # number of random restarts; the run with the lowest inertia is kept
        self.centroids = None  # (K, D), set by fit
        self.labels = None     # (N,), closest centroid per training point, set by fit
        self.data = None       # training data, kept for the metrics and plotting

    def _init_centroids(self, data):
        # pick K distinct data points as the starting centroids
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
        # return the index of the closest centroid per point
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
                    # if not, reinitialise centroid at random location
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
        # and b(i) is the mean distance to the points in the nearest other cluster (how close it is to its best alternative)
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

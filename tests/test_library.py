import numpy as np
import pytest

from kmeans import KMeans, PCA, standardise, accuracy


def three_blobs(n_per_blob=30, seed=0):
    """Three tight, far-apart groups of points in 2D, with their true group numbers."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0], [10, 10], [-10, 10]])
    data = np.vstack([c + rng.normal(scale=0.5, size=(n_per_blob, 2)) for c in centres])
    truth = np.repeat(np.arange(3), n_per_blob)
    return data, truth


def test_standardise_gives_mean_0_std_1():
    data = np.random.default_rng(1).normal(loc=5, scale=3, size=(50, 4))
    s = standardise(data)
    assert np.allclose(s.mean(axis=0), 0)
    assert np.allclose(s.std(axis=0), 1)


def test_kmeans_finds_obvious_blobs():
    np.random.seed(0)
    data, truth = three_blobs()
    model = KMeans(3).fit(data)
    acc, correct = accuracy(model.labels, truth)
    assert acc == 1.0 and correct == len(truth)


def test_pca_explained_variance_sums_to_1_and_is_sorted():
    data = standardise(np.random.default_rng(2).normal(size=(40, 5)))
    pca = PCA().fit(data)
    assert np.isclose(pca.explained_variance.sum(), 1)
    assert np.all(np.diff(pca.explained_variance) <= 0)


def test_pca_transform_shape():
    data = standardise(np.random.default_rng(3).normal(size=(40, 5)))
    assert PCA(2).fit_transform(data).shape == (40, 2)
    assert PCA().fit_transform(data).shape == (40, 5)  # None keeps every component


def test_pca_fewer_samples_than_features():
    data = standardise(np.random.default_rng(4).normal(size=(6, 10)))
    assert PCA(2).fit_transform(data).shape == (6, 2)


def test_pca_transform_before_fit_raises():
    with pytest.raises(RuntimeError):
        PCA(2).transform(np.zeros((3, 3)))

"""Loaders for the scikit-learn datasets used in the examples."""

from sklearn.datasets import load_iris, load_wine


def load_iris_data():
    """Iris: 150 flowers x 4 measurements, plus the true species (0, 1, 2) for checking."""
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def load_wine_data():
    """Wine: 178 wines x 13 measurements, plus the true region (0, 1, 2) for checking."""
    wine = load_wine()  # same shape of object as load_iris(): .data, .target, .feature_names, .target_names
    return wine.data, wine.target, wine.feature_names, wine.target_names

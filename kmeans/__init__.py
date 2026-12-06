"""k-means clustering and PCA, written from scratch with numpy."""

from .clustering import KMeans
from .pca import PCA
from .preprocessing import standardise
from .evaluation import accuracy, compare_to_truth
from .datasets import load_iris_data, load_wine_data

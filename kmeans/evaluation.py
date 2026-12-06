"""Checking clusters against the true labels."""

from itertools import permutations

import numpy as np


def compare_to_truth(labels, truth, class_names, row_label="class"):
    """Print how many points of each true class landed in each cluster."""
    K = labels.max() + 1
    print("\n" + row_label.ljust(12) + "".join(f"cluster {j}".rjust(11) for j in range(K)))
    for c, name in enumerate(class_names):
        counts = [np.sum((truth == c) & (labels == j)) for j in range(K)]
        print(name.ljust(12) + "".join(str(n).rjust(11) for n in counts))


def accuracy(labels, truth):
    """Fraction of points clustered correctly, plus how many that is.

    Cluster numbers are arbitrary (cluster 0 needn't be class 0), so try every
    one-to-one pairing of clusters with classes and keep the one that gets the most right.
    Needs K <= number of classes.
    """
    K = int(labels.max()) + 1
    n_classes = int(truth.max()) + 1
    best = 0
    for class_for_cluster in permutations(range(n_classes), K):
        # class_for_cluster[j] is the class cluster j stands for
        predicted = np.array(class_for_cluster)[labels]
        best = max(best, np.sum(predicted == truth))
    return best / len(truth), best

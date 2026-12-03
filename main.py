""" 
1. select k random data points, assign centroids
2. for all points, determine which centroid is closest, group together
3. for each group, set its centroid to the mean of the points assigned to it. If a group is empty, reinitialise its centroid.
4. go back to 2 until certain step number or groups stop changing
"""

import numpy as np
import random

data = np.random.randint(0, 101, size=(500, 2))
K = 3
centroids = np.zeros((K, 2))

for i in range(K):
    centroids[i] = [random.randint(0, 100), random.randint(0, 100)]


# calc distance for each point to each centroid - stored as a row in the table
for step in range(100):
    dists = np.linalg.norm(data[:, None, :] - centroids[None, :, :], axis=2)  # (10, 3)
    # find index of the closest centroid
    new_labels = dists.argmin(axis=1)  # closest centroid per point, for step 2
    if step > 0 and np.array_equal(new_labels, labels):
        break
    labels = new_labels

    for j in range(K):
        group = data[labels == j]
        if len(group) > 0:
            centroids[j] = group.mean(axis = 0)
        else:
            centroids[j] = data[np.random.randint(len(data))]

print(centroids)

import matplotlib.pyplot as plt

colours = ["tab:blue", "tab:orange", "tab:green"]
for j in range(K):
    group = data[labels == j]
    plt.scatter(group[:, 0], group[:, 1], color=colours[j], label=f"Cluster {j}")
    plt.scatter(*centroids[j], color=colours[j], marker="X", s=200, edgecolors="black")

plt.legend()
plt.title(f"k-means, K={K}")
plt.show()
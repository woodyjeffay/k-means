"""
PCA step by step on a small made-up dataset. Run from the repo root: python3 -m examples.pca_toy

PCA Algorithm Overview

The goal of PCA is to identify the principal components which capture commonalities between the features and then use those principal components to transform the data to a lower dimensional space. The algorithm for PCA is:

1. Standardize the data along all the features
2. Calculate the covariance matrix for the features
3. Perform eigendecomposition on the covariance matrix to get eigenvectors (principal components) and eigenvalues
4. Sort the eigenvectors based on their eigenvalues from highest to lowest
5. Calculate the explained variance for each eigenvector
6. Reduce the standardized data by the desired number of principal components
7. Determine the explained variance based on the principal components used
"""
import os

import numpy as np

from kmeans import PCA, standardise

# matrix representation of the data - has shape (n, d)
data = np.array([
    [   1,   2,  -1,   4,  10],
    [   3,  -3,  -3,  12, -15],
    [   2,   1,  -2,   4,   5],
    [   5,   1,  -5,  10,   5],
    [   2,   3,  -3,   5,  12],
    [   4,   0,  -3,  16,   2],
])

# Step 1: standardise the data along the features
# taking each data point for feature, subtracting the mean of the that feature and dividing by the standard deviation

standardised_data = (data - data.mean(axis=0)) / data.std(axis=0)

# Step 2: Calculate the Covariance Matrix
# we want to relate the features using covariance

covariance_matrix = np.cov(standardised_data, ddof=1, rowvar=False) # delta degrees of freedom (=1 divides by N-1), rowvar=False - each column represents a feature or variable

# Step 3: Eigendecomposition on cov matrix
# we want to determine how they relate to each other, what the common groups are, and how important they are
# eigendecomp finds components of a matrix (eigenvectors) which translates to principal components
# called eigenvalues, which represent the important of the principal component

eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)

# Step 4: Sort the Principal Components
# more important components of the data will have higher eigenvalues
# sort eigenvalues highest to lowest

order_of_importance = np.argsort(eigenvalues)[::-1]

# use the sort order to sort eigenvalues and eigenvectors
sorted_eigenvalues = eigenvalues[order_of_importance]
sorted_eigenvectors = eigenvectors[:, order_of_importance] # sort the columns

# Step 5: Calculate the Explained Variance
# take eigenvalues and divide them by the sum of all the eigenvalues

explained_variance = sorted_eigenvalues / np.sum(sorted_eigenvalues)

# Step 6: Reduce the Data via the Principal Components
# PCs need to be related back to original data
# select how many features we want in reduced data, say k, and then transform original data

#k = 2
#reduced_data = np.matmul(standardised_data, sorted_eigenvectors[:, :k])
#print(reduced_data) # Two columns are PC1 and PC2

#import matplotlib.pyplot as plt

#plt.scatter(reduced_data[:, 0], reduced_data[:, 1])
#plt.xlabel("PC1")
#plt.ylabel("PC2")
#plt.show()

# we are beginning to see the emergence of two clusters

# Step 7: Determine the Explained Variance
# To assess how well PCA worked, we calculate the total explained variance by using k principal components. This involves summing their explained variance.

#total_explained_variance = np.sum(explained_variance[:k])
#print(total_explained_variance) # = 0.92
# i.e., roughly 92% of the total variation in the dataset was captured

# Next steps

# 1. Iterate on k

var = []

for k in range(1, data.shape[1] + 1):
    reduced_data = np.matmul(standardised_data, sorted_eigenvectors[:, :k])
    #print(reduced_data) # Two columns are PC1 and PC2
    total_explained_variance = np.sum(explained_variance[:k])
    var.append(float(total_explained_variance))


ks = range(1, len(var) + 1)
os.makedirs("figures", exist_ok=True)

import matplotlib.pyplot as plt

plt.plot(ks, [v * 100 for v in var], marker="o")
plt.xlabel("Number of principal components (k)")
plt.ylabel("Total explained variance (%)")
plt.xticks(ks)
plt.savefig("figures/pca_toy_variance.png")
plt.close()

# Check: the PCA class in kmeans/pca.py does steps 2-7 in one go and should agree
pca = PCA().fit(standardise(data))
assert np.allclose(pca.explained_variance, explained_variance)
print("explained variance (%):", np.round(explained_variance * 100, 1))
print("PCA class agrees with the step-by-step version")

"""
Principal component analysis (PCA), written from scratch with numpy.

The goal of PCA is to identify the principal components which capture commonalities between
the features and then use those principal components to transform the data to a lower
dimensional space. The algorithm for PCA is:

1. Standardize the data along all the features (done beforehand with standardise())
2. Calculate the covariance matrix for the features
3. Perform eigendecomposition on the covariance matrix to get eigenvectors (principal components) and eigenvalues
4. Sort the eigenvectors based on their eigenvalues from highest to lowest
5. Calculate the explained variance for each eigenvector
6. Reduce the standardized data by the desired number of principal components
7. Determine the explained variance based on the principal components used
"""

import numpy as np


class PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components  # how many components to keep; None keeps all of them
        self.eigenvalues = None           # (D,), sorted highest first, set by fit
        self.components = None            # (D, D), sorted eigenvectors, one per column, set by fit
        self.explained_variance = None    # (D,), share of the total variance per component, set by fit

    def fit(self, data):
        """Find the principal components of data (shape (N, D), already standardised)."""
        # Step 2: Calculate the Covariance Matrix
        # we want to relate the features using covariance
        covariance_matrix = np.cov(data, ddof=1, rowvar=False)  # delta degrees of freedom (=1 divides by N-1), rowvar=False - each column represents a feature or variable

        # Step 3: Eigendecomposition on cov matrix
        # we want to determine how they relate to each other, what the common groups are, and how important they are
        # eigendecomp finds components of a matrix (eigenvectors) which translates to principal components
        # called eigenvalues, which represent the important of the principal component
        # eigh is for symmetric matrices (a covariance matrix always is) - always returns real numbers
        eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

        # Step 4: Sort the Principal Components
        # more important components of the data will have higher eigenvalues
        # sort eigenvalues highest to lowest
        order_of_importance = np.argsort(eigenvalues)[::-1]
        # use the sort order to sort eigenvalues and eigenvectors
        self.eigenvalues = eigenvalues[order_of_importance]
        self.components = eigenvectors[:, order_of_importance]  # sort the columns

        # Step 5: Calculate the Explained Variance
        # take eigenvalues and divide them by the sum of all the eigenvalues
        self.explained_variance = self.eigenvalues / np.sum(self.eigenvalues)
        return self

    def transform(self, data):
        """Step 6: project data onto the first n_components principal components -> shape (N, n_components)."""
        if self.components is None:
            raise RuntimeError("call fit() before transform()")
        # PCs need to be related back to original data
        # the columns of the result are PC1, PC2, ...
        return data @ self.components[:, :self.n_components]

    def fit_transform(self, data):
        return self.fit(data).transform(data)

    def total_explained_variance(self):
        """Step 7: share of the total variance kept by the first n_components components."""
        return self.explained_variance[:self.n_components].sum()

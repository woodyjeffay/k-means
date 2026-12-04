# k-means clustering

k-means clustering is an unsupervised algorithm that splits unlabelled data into k groups.

Every point belongs to the group of its nearest centroid.

The aim is to choose centroids that minimise the total squared distance from each point to its centroid.

I imported scikit-learn's iris dataset.

It has four measurements (sepal length, sepal width, petal length, petal width) for 150 flowers from three species of iris: setosa, versicolor and virginica.

I cluster the flowers using the measurements, hopefully grouping the three species.

Step 1. Standardise the data (mean 0, standard deviation 1 for every measurement)
Step 2. Pick 3 random points as the starting centroids
Step 3. Assign every point to its closest centroid
Step 4. Calculate the mean of the points in each group
Step 5. Move each group's centroid to that mean
Step 6. Return to step 3 until the assignments stop changing or you hit your step count
Step 7. run steps 2–6 n times with different random starting points and keep the run with the lowest error

Once done, I see this:

![Clusters by petal length and width](3_figure.png "Petals")

![Clusters by sepal length and width](3_figure_sepal.png "Sepals")

I can measure how good the clustering is.

Firstly, the accuracy: how many flowers were clustered with their own species? Around 83.3% of them.

Secondly, the inertia: the sum of squared distances from each point to its centroid, in standardised units across all four measurements. I find the inertia to be 139.8.

Thirdly, the silhouette: s(i) = (b(i) − a(i)) / max(a(i), b(i)), where a(i) is the mean distance to the other points in its own cluster (how well it fits where it is), and b(i) is the mean distance to the points in the nearest other cluster (how close it is to its best alternative). Near 1 means its likely in the right cluster, 0 means it's on the boundary, and near -1 means it's probably in the wrong cluster. I find the mean silhoutte over all points is 0.460. Not bad.

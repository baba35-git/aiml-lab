
import pandas as pd
import matplotlib.pyplot as plt

# Import clustering libraries
import scipy.cluster.hierarchy as sch
from sklearn.cluster import AgglomerativeClustering

# Read customer dataset
data = pd.read_csv("P9Data.csv")

# Select Annual Income and Spending Score
X = data.iloc[:, [3, 4]].values

# Create dendrogram
dendrogram = sch.dendrogram(
    sch.linkage(X, method="ward")
)

plt.title("Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Euclidean distances")
plt.show()

# Apply Hierarchical Clustering
model = AgglomerativeClustering(
    n_clusters=5,
    metric="euclidean",
    linkage="ward"
)

# Assign clusters to data points
y = model.fit_predict(X)

# Visualize Cluster 1
plt.scatter(X[y == 0, 0], X[y == 0, 1],
            color="red", label="Cluster 1")

# Visualize Cluster 2
plt.scatter(X[y == 1, 0], X[y == 1, 1],
            color="blue", label="Cluster 2")

# Visualize Cluster 3
plt.scatter(X[y == 2, 0], X[y == 2, 1],
            color="green", label="Cluster 3")

# Visualize Cluster 4
plt.scatter(X[y == 3, 0], X[y == 3, 1],
            color="cyan", label="Cluster 4")

# Visualize Cluster 5
plt.scatter(X[y == 4, 0], X[y == 4, 1],
            color="magenta", label="Cluster 5")

# Add graph details
plt.title("Clusters of Customers")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.show()

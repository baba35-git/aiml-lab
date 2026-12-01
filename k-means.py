
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Given dataset
x1 = np.array([3, 1, 1, 2, 1, 6, 6, 6, 5, 6,
               7, 8, 9, 8, 9, 9, 8])

x2 = np.array([5, 4, 6, 6, 5, 8, 6, 7, 6, 7,
               1, 2, 1, 2, 3, 2, 3])

# Display original dataset
plt.xlim(0, 10)
plt.ylim(0, 10)
plt.title("Dataset")
plt.scatter(x1, x2)
plt.show()

# Combine X1 and X2 into one dataset
X = np.array(list(zip(x1, x2)))

# Number of clusters
K = 3

# Apply K-Means algorithm
model = KMeans(n_clusters=K)
model.fit(X)

# Get cluster labels
labels = model.labels_

# Display clustered data
colors = ['b', 'g', 'r']
markers = ['o', 'v', 's']

for i in range(len(X)):
    plt.plot(
        x1[i],
        x2[i],
        color=colors[labels[i]],
        marker=markers[labels[i]],
        linestyle='None'
    )

plt.xlim(0, 10)
plt.ylim(0, 10)
plt.title("K-Means Clustering")
plt.show()

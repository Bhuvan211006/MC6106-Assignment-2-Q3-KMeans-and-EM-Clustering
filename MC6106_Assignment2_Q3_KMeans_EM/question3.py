
# MC6106 - Machine Learning Assignment 2
# Question 3: K-Means Clustering and Expectation Maximization

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score


# --------------------------------------------------
# 1. IMPORT DATASET AND IDENTIFY ATTRIBUTES
# --------------------------------------------------

df = pd.read_csv("Mall_Customers.csv")

print("=" * 65)
print("QUESTION 3: K-MEANS CLUSTERING AND EM ALGORITHM")
print("=" * 65)

print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Select numerical attributes for clustering
X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

print("\nSelected Clustering Attributes:")
print(X.head())


# --------------------------------------------------
# 2. DATA PREPROCESSING
# --------------------------------------------------

# Handle missing values, if any
X = X.fillna(X.mean())

# Standardize numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nData preprocessing completed.")
print("Scaled data shape:", X_scaled.shape)


# --------------------------------------------------
# 3. K-MEANS CLUSTERING
# --------------------------------------------------

kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

kmeans_labels = kmeans.fit_predict(X_scaled)

df["KMeans_Cluster"] = kmeans_labels

kmeans_score = silhouette_score(X_scaled, kmeans_labels)

print("\nK-Means Clustering Results:")
print("Number of Clusters:", len(set(kmeans_labels)))
print("Silhouette Score:", round(kmeans_score, 4))

print("\nK-Means Cluster Counts:")
print(df["KMeans_Cluster"].value_counts().sort_index())


# --------------------------------------------------
# 4. K-MEANS CLUSTER VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(9, 6))

sns.scatterplot(
    x=X.iloc[:, 0],
    y=X.iloc[:, 1],
    hue=kmeans_labels,
    palette="viridis",
    s=80
)

# Plot cluster centers in original feature scale
centers = scaler.inverse_transform(kmeans.cluster_centers_)

plt.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=250,
    color="red",
    edgecolor="black",
    label="Centroids"
)

plt.title("K-Means Customer Segmentation")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig("KMeans_Clusters.png", dpi=300)
plt.close()

print("\nK-Means visualization saved.")


# --------------------------------------------------
# 5. EXPECTATION MAXIMIZATION USING GMM
# --------------------------------------------------

gmm = GaussianMixture(
    n_components=5,
    covariance_type="full",
    random_state=42,
    n_init=5
)

gmm_labels = gmm.fit_predict(X_scaled)

df["EM_Cluster"] = gmm_labels

em_score = silhouette_score(X_scaled, gmm_labels)

print("\nExpectation Maximization (GMM) Results:")
print("Number of Components:", len(set(gmm_labels)))
print("Silhouette Score:", round(em_score, 4))

print("\nEM Cluster Counts:")
print(df["EM_Cluster"].value_counts().sort_index())


# --------------------------------------------------
# 6. EM CLUSTER VISUALIZATION
# --------------------------------------------------

plt.figure(figsize=(9, 6))

sns.scatterplot(
    x=X.iloc[:, 0],
    y=X.iloc[:, 1],
    hue=gmm_labels,
    palette="viridis",
    s=80
)

plt.title("EM (Gaussian Mixture Model) Customer Segmentation")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(title="EM Cluster")
plt.tight_layout()
plt.savefig("EM_Clusters.png", dpi=300)
plt.close()

print("\nEM visualization saved.")


# --------------------------------------------------
# 7. SAVE CLUSTERING RESULTS AND METRICS
# --------------------------------------------------

results = df.copy()

results.to_csv(
    "Clustering_Results.csv",
    index=False
)

metrics = pd.DataFrame({
    "Algorithm": ["K-Means", "EM (Gaussian Mixture Model)"],
    "Number of Clusters": [5, 5],
    "Silhouette Score": [kmeans_score, em_score]
})

metrics.to_csv(
    "Clustering_Metrics.csv",
    index=False
)

print("\nClustering metrics:")
print(metrics.to_string(index=False))


# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n" + "=" * 65)
print("QUESTION 3 EXECUTED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated Files:")
print("1. KMeans_Clusters.png")
print("2. EM_Clusters.png")
print("3. Clustering_Results.csv")
print("4. Clustering_Metrics.csv")

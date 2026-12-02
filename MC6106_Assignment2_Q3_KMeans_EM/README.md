# MC6106 – Machine Learning Assignment 2

## Question 3: K-Means Clustering and Expectation Maximization (EM)


\


## 1. Student Details

| Field        | Details                               |
| ------------ | ------------------------------------- |
| Name         | Bhuvaneshwaran K                       |
| Course       | Master of Computer Applications (MCA) |
| College      | S.A. Engineering College, Chennai     |
| Subject Code | MC6106                                |
| Subject      | Machine Learning                      |
| Assignment   | Assignment 2 – Question 3             |

---

## 2. Objective

To implement K-Means Clustering and Expectation Maximization (EM) using Gaussian Mixture Models (GMM) to group similar customer records from an unlabeled dataset.

The project includes:

- Dataset loading and attribute selection.
- Data preprocessing and feature scaling.
- K-Means clustering implementation.
- K-Means cluster visualization.
- EM implementation using Gaussian Mixture Models.
- EM cluster visualization.
- Cluster evaluation and comparison.

## 3. Dataset Description

**Dataset:** Mall Customers Dataset
**File:** `Mall_Customers.csv`
**Domain:** Customer Segmentation / Retail
**Total Records:** 200
**Total Attributes:** 5

The dataset contains customer information such as customer ID, gender, age, annual income and spending score.

### Selected Attributes

The following two numerical attributes were selected for clustering:

| Attribute              | Description                           |
| ---------------------- | ------------------------------------- |
| Annual Income (k$)     | Customer's annual income in thousands |
| Spending Score (1-100) | Customer spending score               |

`CustomerID`, `Genre` and `Age` were excluded from the clustering input.

## 4. Data Preprocessing

The following preprocessing operations were performed:

1. Imported the dataset using Pandas.
2. Inspected the dataset structure and attributes.
3. Checked for missing values.
4. Selected Annual Income and Spending Score as clustering features.
5. Handled missing feature values using the column mean, if present.
6. Applied StandardScaler to standardize numerical features.

Feature scaling helps prevent differences in numerical ranges from disproportionately influencing distance-based clustering.

## 5. K-Means Clustering

K-Means is an unsupervised machine learning algorithm that divides data points into a predefined number of clusters based on their similarity to cluster centroids.

### Implementation Details

| Parameter          | Value            |
| ------------------ | ---------------- |
| Algorithm          | K-Means          |
| Number of Clusters | 5                |
| Random State       | 42               |
| Initializations    | 10               |
| Evaluation Metric  | Silhouette Score |

### Cluster Distribution

| Cluster   | Number of Customers |
| --------- | ------------------: |
| Cluster 0 |                  81 |
| Cluster 1 |                  39 |
| Cluster 2 |                  22 |
| Cluster 3 |                  35 |
| Cluster 4 |                  23 |
| **Total** |             **200** |

### K-Means Visualization



**K-Means Silhouette Score:** 0.5547

## 6. Expectation Maximization Using Gaussian Mixture Models

Expectation Maximization (EM) is an iterative algorithm used to estimate model parameters when data contains hidden or unobserved variables.

A Gaussian Mixture Model (GMM) uses multiple Gaussian distributions to represent the underlying data and assigns probabilistic cluster memberships.

### Implementation Details

| Parameter            | Value                  |
| -------------------- | ---------------------- |
| Algorithm            | Gaussian Mixture Model |
| Number of Components | 5                      |
| Covariance Type      | Full                   |
| Random State         | 42                     |
| Initializations      | 5                      |
| Evaluation Metric    | Silhouette Score       |

### EM Cluster Distribution

| Cluster   | Number of Customers |
| --------- | ------------------: |
| Cluster 0 |                  84 |
| Cluster 1 |                  39 |
| Cluster 2 |                  21 |
| Cluster 3 |                  33 |
| Cluster 4 |                  23 |
| **Total** |             **200** |

### EM Visualization



**EM Silhouette Score:** 0.5537

## 7. Algorithm Comparison

Both algorithms were implemented using the same dataset, selected attributes, standardized features and five-cluster configuration.

| Metric             |  K-Means | EM (GMM) |
| ------------------ | -------: | -------: |
| Number of Clusters |        5 |        5 |
| Total Records      |      200 |      200 |
| Silhouette Score   | 0.554657 | 0.553689 |

### Observation

- Both algorithms successfully grouped the 200 customer records into five clusters.
- K-Means achieved a silhouette score of approximately 0.5547.
- EM achieved a silhouette score of approximately 0.5537.
- K-Means produced a slightly higher silhouette score on this dataset.

The difference is small, and both algorithms produced similar clustering quality.

## 8. Technologies and Libraries Used

| Technology   | Purpose                              |
| ------------ | ------------------------------------ |
| Python 3.13  | Programming language                 |
| NumPy        | Numerical operations                 |
| Pandas       | Dataset loading and preprocessing    |
| Matplotlib   | Data visualization                   |
| Seaborn      | Cluster visualization                |
| Scikit-learn | Clustering algorithms and evaluation |

## 9. Project Structure

```text
MC6106_Assignment2_Q3_KMeans_EM/
│
├── Mall_Customers.csv
├── question3.py
├── KMeans_Clusters.png
├── EM_Clusters.png
├── Clustering_Results.csv
├── Clustering_Metrics.csv
├── README.md
└── requirements.txt
```

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd MC6106_Assignment2_Q3_KMeans_EM
```

### Step 3: Install Required Libraries

```bash
python -m pip install -r requirements.txt
```

### Step 4: Execute the Python Program

```bash
python question3.py
```

## 11. Generated Output Files

| File                     | Description                                    |
| ------------------------ | ---------------------------------------------- |
| `KMeans_Clusters.png`    | K-Means cluster visualization                  |
| `EM_Clusters.png`        | EM cluster visualization                       |
| `Clustering_Results.csv` | Customer records with both cluster assignments |
| `Clustering_Metrics.csv` | Algorithm performance comparison               |

## 12. Conclusion

In this assignment, K-Means Clustering and Expectation Maximization using Gaussian Mixture Models were successfully implemented using the Mall Customers dataset.

The dataset was preprocessed and standardized before applying both clustering algorithms. Five clusters were generated using each algorithm, and the resulting customer groups were visualized.

The silhouette scores were approximately 0.5547 for K-Means and 0.5537 for EM. K-Means achieved a slightly higher score in this experiment.

This assignment demonstrates the application of unsupervised machine learning algorithms for customer segmentation and the comparison of different clustering approaches.

---

**Assignment 2 – Question 3 Completed**

**Name:** Bhuvaneshwaran K
**Course:** Master of Computer Applications (MCA)
**College:** S.A. Engineering College, Chennai
**Subject:** MC6106 – Machine Learning

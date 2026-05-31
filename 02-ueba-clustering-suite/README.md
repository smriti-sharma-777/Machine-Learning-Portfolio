# User & Entity Behaviour Analytics (UEBA) Clustering Suite

## 📌 Project Overview
An unsupervised machine learning analysis suite designed to trace network connection histories, ingest highly skewed session records, and generate clear user structural segments without relying on labeled targets.

## ⚙️ Core Architecture & Features
* **Statistical Imputation Pipeline:** Processes null fields via median imputation configurations and normalizes features across heavily skewed logs using a `StandardScaler`.
* **Multi-Architecture Benchmarking:** Validates clusters across six discrete algorithms (**K-Means, GMM, DBSCAN, HDBSCAN, Birch, and Agglomerative Clustering**).
* **Isolation Verification:** Quantifies geometric separation thresholds using **Silhouette** and **Calinski-Harabasz** evaluations.
* **Dimensionality Compression:** Compresses complex spatial multi-feature landscapes down to human-interpretable planes via **PCA** and non-linear **t-SNE** topologies.

## 🛠️ Tech Stack
* **Algorithms:** K-Means, Gaussian Mixture Models, DBSCAN, HDBSCAN, Birch
* **Metrics & Math:** Silhouette Score, Calinski-Harabasz, PCA, t-SNE, Pandas, Scikit-Learn
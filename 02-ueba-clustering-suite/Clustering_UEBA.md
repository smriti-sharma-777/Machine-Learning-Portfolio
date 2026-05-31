---
jupyter:
  colab:
  kernelspec:
    display_name: Python 3
    name: python3
  language_info:
    name: python
  nbformat: 4
  nbformat_minor: 0
---

::: {.cell .markdown id="g9JOn-RPTV9j"}
\##PROJECT - A Comparative Analysis of Clustering Algorithms for User and Entity Behaviour Analytics
:::

::: {.cell .code colab="{\"base_uri\":\"https://localhost:8080/\",\"height\":1000}" id="aT4axpke2VbJ" outputId="24f66940-77d8-420f-b6e6-42b582f9a1f8"}
``` python
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN, Birch, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns

# Optional imports (if installed)
try:
    import hdbscan
    HDBSCAN_AVAILABLE = True
except Exception:
    HDBSCAN_AVAILABLE = False

# %%
# Helper functions

def try_load(path_candidates):
    for p in path_candidates:
        if os.path.exists(p):
            print(f"Loading from: {p}")
            return pd.read_csv(p)
    raise FileNotFoundError(f"None of the candidate paths exist: {path_candidates}")


def show_basic_info(df):
    print("Shape:", df.shape)
    display(df.head())
    print('\nMissing values per column:')
    print(df.isna().sum())
    print('\nDtypes:')
    print(df.dtypes)


def plot_numeric_distributions(df, numeric_cols, max_plots=12):
    n = min(len(numeric_cols), max_plots)
    cols = numeric_cols[:n]
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    plt.figure(figsize=(5*ncols, 3*nrows))
    for i, c in enumerate(cols, 1):
        plt.subplot(nrows, ncols, i)
        sns.histplot(df[c].dropna(), kde=True)
        plt.title(c)
    plt.tight_layout()
    plt.show()
paths = [
    '/mnt/data/psychometric_with_clusters.csv',
    '/content/psychometric_with_clusters.csv',
    'psychometric_with_clusters.csv'
]

df = try_load(paths)

# %%
# Basic info
show_basic_info(df)

# %%
# Identify numeric columns for clustering (drop id/label columns if present)
# Heuristics: ignore columns with >50% unique strings or object dtype by default.

candidate_cols = df.columns.tolist()
print('All columns:', candidate_cols)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print('\nNumeric columns detected:', numeric_cols)

# If there are object columns that are numeric strings, try to coerce
for c in df.select_dtypes(include=['object']).columns:
    coerced = pd.to_numeric(df[c], errors='coerce')
    non_na = coerced.notna().sum()
    if non_na / len(df) > 0.8:  # mostly numeric
        df[c] = coerced
        if c not in numeric_cols:
            numeric_cols.append(c)

print('\nFinal numeric columns:', numeric_cols)

# %%
# Quick numeric distributions (first 12)
plot_numeric_distributions(df, numeric_cols, max_plots=12)

# %%
# Missing value handling & scaling

X = df[numeric_cols].copy()

# Impute with median
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Standardize
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X.columns)

print('After imputation and scaling:')
print(X_scaled.describe().T)

# %%
# Dimensionality reduction for visualization: PCA (2 components)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print('Explained variance ratio (2 components):', pca.explained_variance_ratio_)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], s=25)
plt.title('PCA (2 components) — raw data')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# %%
# ---- Clustering functions ----

def run_kmeans(X, n_clusters=4, random_state=42):
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    return labels, km


def run_dbscan(X, eps=0.5, min_samples=5):
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    return labels, db


def run_gmm(X, n_components=4, random_state=42):
    gm = GaussianMixture(n_components=n_components, random_state=random_state)
    labels = gm.fit_predict(X)
    return labels, gm


def run_birch(X, n_clusters=4):
    br = Birch(n_clusters=n_clusters)
    labels = br.fit_predict(X)
    return labels, br


def run_agglomerative(X, n_clusters=4):
    ag = AgglomerativeClustering(n_clusters=n_clusters)
    labels = ag.fit_predict(X)
    return labels, ag


def run_hdbscan(X, min_cluster_size=10):
    if not HDBSCAN_AVAILABLE:
        raise RuntimeError('hdbscan not installed')
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(X)
    return labels, clusterer

# %%
# Try a range of cluster counts for KMeans and GMM and compute scores
results = {}
for k in [2,3,4,5,6,8]:
    labels_km, km_model = run_kmeans(X_scaled, n_clusters=k)
    sil = silhouette_score(X_scaled, labels_km)
    ch = calinski_harabasz_score(X_scaled, labels_km)
    results[f'kmeans_{k}'] = {'labels': labels_km, 'silhouette': sil, 'calinski_harabasz': ch}
    print(f'KMeans k={k}: silhouette={sil:.4f}, calinski_harabasz={ch:.2f}')

for k in [2,3,4,5,6]:
    labels_gmm, gm = run_gmm(X_scaled, n_components=k)
    sil = silhouette_score(X_scaled, labels_gmm)
    ch = calinski_harabasz_score(X_scaled, labels_gmm)
    results[f'gmm_{k}'] = {'labels': labels_gmm, 'silhouette': sil, 'calinski_harabasz': ch}
    print(f'GMM k={k}: silhouette={sil:.4f}, calinski_harabasz={ch:.2f}')

# %%
# Run DBSCAN with a couple of eps values
for eps in [0.3, 0.5, 0.7, 1.0]:
    labels_db, db = run_dbscan(X_scaled, eps=eps, min_samples=5)
    n_clusters = len(set(labels_db)) - ( -1 in labels_db)
    try:
        sil = silhouette_score(X_scaled[labels_db!=-1], labels_db[labels_db!=-1]) if len(set(labels_db))>1 else np.nan
    except Exception:
        sil = np.nan
    print(f'DBSCAN eps={eps}: clusters (including noise)={len(set(labels_db))}, clusters(noise removed)={n_clusters}, silhouette={sil}')

# %%
# If available, run HDBSCAN
if HDBSCAN_AVAILABLE:
    labels_hdb, hdb = run_hdbscan(X_scaled, min_cluster_size=10)
    print('HDBSCAN clusters (unique labels):', set(labels_hdb))
else:
    print('HDBSCAN not installed. To enable, uncomment the pip install line at the top and run.')

# %%
# Choose a clustering (by default use KMeans with k=4) — you can change this.
chosen = 'kmeans_4'
if chosen in results:
    df['cluster'] = results[chosen]['labels']
else:
    # fallback
    labels_km, km_model = run_kmeans(X_scaled, n_clusters=4)
    df['cluster'] = labels_km

print('Cluster value counts:')
print(df['cluster'].value_counts(dropna=False))

# %%
# Visualize clusters on PCA scatter
plt.figure(figsize=(8,6))
palette = sns.color_palette('tab10', n_colors=len(df['cluster'].unique()))
for lab in sorted(df['cluster'].unique()):
    mask = df['cluster'] == lab
    plt.scatter(X_pca[mask,0], X_pca[mask,1], label=str(lab), s=30)
plt.legend(title='cluster')
plt.title('Clusters (PCA projection)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# %%
# t-SNE visualization (slow for large datasets) — reduce to 2D
print('Running t-SNE (this may take a while for large datasets)')
try:
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_tsne = tsne.fit_transform(X_scaled)
    plt.figure(figsize=(8,6))
    for lab in sorted(df['cluster'].unique()):
        mask = df['cluster'] == lab
        plt.scatter(X_tsne[mask,0], X_tsne[mask,1], label=str(lab), s=25)
    plt.legend(title='cluster')
    plt.title('t-SNE plot colored by cluster')
    plt.show()
except Exception as e:
    print('t-SNE failed:', e)

# %%
# Save cluster assignments and a summary
out_csv = '/content/psychometric_with_clusters_assigned.csv'
try:
    df.to_csv(out_csv, index=False)
    print('Saved clustered file to', out_csv)
except Exception:
    df.to_csv('psychometric_with_clusters_assigned.csv', index=False)
    print('Saved clustered file to psychometric_with_clusters_assigned.csv')

# %%
# Cluster profiling: compute mean of numeric features per cluster
profile = df.groupby('cluster')[numeric_cols].mean().T
print('Cluster profile (feature means):')
display(profile)

# %%
# Optional: show top features driving cluster separation using PCA component loadings
loadings = pd.DataFrame(pca.components_.T, index=X_scaled.columns, columns=['PC1','PC2'])
print('Top contributors to PC1 and PC2:')
print(loadings.abs().sort_values('PC1', ascending=False).head(10))
print(loadings.abs().sort_values('PC2', ascending=False).head(10))

# %%
# End of notebook script
print('Done. You can change parameters (n_clusters, eps, chosen, etc.) and re-run cells.')
```
:::

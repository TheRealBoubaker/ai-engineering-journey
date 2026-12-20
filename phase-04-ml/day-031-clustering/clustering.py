from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

HERE = Path(__file__).parent

# ============ 1. DATA: penguins, but we HIDE the species ============
df = sns.load_dataset("penguins").dropna()
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = df[features]                                    # NO species here -> unsupervised!
X_scaled = StandardScaler().fit_transform(X)        # fit + transform in one step (distances need scaling)


# ============ 2. HOW MANY GROUPS? Elbow + silhouette ============
ks = range(2, 9)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    # n_init=10 = run k-means 10 times with different starts, keep the best
    inertias.append(km.inertia_)                    # total distance points -> centers
    silhouettes.append(silhouette_score(X_scaled, km.labels_))
    print(f"k = {k}   inertia = {km.inertia_:7.1f}   silhouette = {silhouettes[-1]:.3f}")


# ============ 3. FINAL MODEL with k = 3 ============
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_scaled)
df["cluster"] = kmeans.labels_                      # labels_ = the group number of each penguin (0, 1, 2)

print("\nWhat does each cluster look like? (average values)")
print(df.groupby("cluster")[features].mean().round(1))

print("\nDid k-means find the real species? (rows = cluster, columns = true species)")
print(pd.crosstab(df["cluster"], df["species"]))    # crosstab = count every (cluster, species) pair


# ============ 4. SEE THE CLUSTERS IN 2D WITH PCA (Day 11) ============
pca = PCA(n_components=2)                           # 4 features -> 2, just to draw them
X_2d = pca.fit_transform(X_scaled)
print(f"\nPCA keeps {pca.explained_variance_ratio_.sum():.0%} of the information in 2D")
centers_2d = pca.transform(kmeans.cluster_centers_) # project the 3 centers too


# ============ 5. CHARTS ============
fig, ax = plt.subplots(1, 4, figsize=(22, 4.8))

ax[0].plot(list(ks), inertias, "o-")
ax[0].axvline(3, color="green", linestyle="--", label="elbow (k = 3)")
ax[0].set_title("Elbow method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("inertia"); ax[0].legend()

ax[1].plot(list(ks), silhouettes, "o-", color="#C44E52")
ax[1].set_title("Silhouette score (higher = better)"); ax[1].set_xlabel("k")

sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=df["cluster"].astype(str), palette="Set2", ax=ax[2])
ax[2].scatter(centers_2d[:, 0], centers_2d[:, 1], c="black", marker="X", s=200, label="centers")
ax[2].set_title("k-means clusters (found WITHOUT labels)"); ax[2].set_xlabel("PC1"); ax[2].set_ylabel("PC2")

sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=df["species"], palette="Set1", ax=ax[3])
ax[3].set_title("The real species (the hidden answer)"); ax[3].set_xlabel("PC1")

for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "clustering.png", dpi=110)
print("Chart saved!")
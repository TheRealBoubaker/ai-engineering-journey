import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)       # random generator. 42 = "seed": same random numbers every run

# ---------- 1. Fake dataset: 200 people, [height cm, weight kg] ----------
height = rng.normal(170, 10, 200)               # normal(mean, spread, how many)
weight = 0.9 * height - 85 + rng.normal(0, 5, 200)   # weight follows height + some noise
X = np.column_stack([height, weight])           # glue 2 columns together -> shape (200, 2)
print("Data shape:", X.shape)

# ---------- 2. Center the data (subtract the average) ----------
mean = X.mean(axis=0)                           # axis=0 = average of each COLUMN
Xc = X - mean                                   # now the cloud is around (0, 0)

# ---------- 3. Covariance matrix ----------
cov = np.cov(Xc, rowvar=False)                  # rowvar=False: columns are the features
print("Covariance matrix:\n", np.round(cov, 1))

# ---------- 4. Eigenvectors of the covariance = principal components ----------
eigenvalues, eigenvectors = np.linalg.eigh(cov) # eigh = eig, for symmetric matrices (faster, stable)
order = np.argsort(eigenvalues)[::-1]           # argsort = sort indexes; [::-1] = biggest first
eigenvalues = eigenvalues[order]
eigenvectors = eigenvectors[:, order]

explained = eigenvalues / eigenvalues.sum() * 100   # % of the spread per direction
print(f"\nPC1 explains {explained[0]:.1f}% of the variance")
print(f"PC2 explains {explained[1]:.1f}% of the variance")

# ---------- 5. Project onto PC1: 2 numbers -> 1 number per person ----------
pc1 = eigenvectors[:, 0]                        # the main direction
X_1d = Xc @ pc1                                 # (200, 2) @ (2,) -> (200,)  = dot products!
print("Compressed shape:", X_1d.shape)

# Rebuild 2D points from the 1 number, to see what we kept
X_back = np.outer(X_1d, pc1) + mean             # outer = each number × the direction

# ---------- 6. Plot ----------
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(X[:, 0], X[:, 1], alpha=0.4, label="original data (2D)")
ax.scatter(X_back[:, 0], X_back[:, 1], s=8, color="red", label="compressed to 1D (on PC1)")
for i, color in enumerate(["green", "orange"]):      # enumerate = index + value
    direction = eigenvectors[:, i] * np.sqrt(eigenvalues[i]) * 2   # arrow length ~ spread
    ax.annotate("", xy=mean + direction, xytext=mean,
                arrowprops=dict(color=color, width=3))
    ax.text(*(mean + direction), f" PC{i+1} ({explained[i]:.0f}%)", color=color,
            fontweight="bold")
ax.set_xlabel("Height (cm)"); ax.set_ylabel("Weight (kg)")
ax.set_title("PCA: the main direction of the data")
ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("phase-02-math/day-011-eigen-pca/pca.png", dpi=120)
print("Chart saved!")
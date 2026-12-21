from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

HERE = Path(__file__).parent

# ============ 1. DATA: two interlocking moons 🌙🌙 (no straight line can split them) ============
X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "kNN, k=1 (asks 1 neighbor)": KNeighborsClassifier(n_neighbors=1),
    "kNN, k=15 (asks 15 neighbors)": KNeighborsClassifier(n_neighbors=15),
    "SVM linear (straight road)": SVC(kernel="linear"),
    "SVM rbf (curvy road)": SVC(kernel="rbf", C=1),
}

# ============ 2. DRAW THE BORDER EACH MODEL LEARNS ============
# Make a fine grid covering the whole chart, ask the model to color every grid point
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
grid = np.c_[xx.ravel(), yy.ravel()]               # all grid points as a (90000, 2) table

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
for ax, (name, model) in zip(axes, models.items()):
    model.fit(X_train, y_train)
    zone = model.predict(grid).reshape(xx.shape)   # predicted class of every grid point
    ax.contourf(xx, yy, zone, alpha=0.3, cmap="coolwarm")          # color the 2 zones
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm", s=15, edgecolors="k")
    if "SVM" in name:                              # circle the support vectors
        sv = model.support_vectors_
        ax.scatter(sv[:, 0], sv[:, 1], s=70, facecolors="none", edgecolors="black", linewidths=1)
    tr, te = model.score(X_train, y_train), model.score(X_test, y_test)  # .score = accuracy
    ax.set_title(f"{name}\ntrain {tr:.2f} | test {te:.2f}")
    print(f"{name:<32} train {tr:.2f}   test {te:.2f}")

fig.tight_layout()
fig.savefig(HERE / "knn_svm.png", dpi=110)
print("Chart saved!\n")


# ============ 3. REAL DATA: why SCALING matters for distance-based models ============
Xc, yc = load_breast_cancer(return_X_y=True)       # return_X_y = give X and y directly
print("Breast cancer, 5-fold CV accuracy:")
for name, model in [("kNN", KNeighborsClassifier(n_neighbors=5)), ("SVM rbf", SVC())]:
    raw = cross_val_score(model, Xc, yc, cv=5).mean()
    scaled = cross_val_score(make_pipeline(StandardScaler(), model), Xc, yc, cv=5).mean()
    print(f"  {name:<8} without scaling {raw:.3f}  ->  with scaling {scaled:.3f}")
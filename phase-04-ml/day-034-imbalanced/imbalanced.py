from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_score, recall_score, f1_score

HERE = Path(__file__).parent
rng = np.random.default_rng(42)

# ============ 1. DATA: 10,000 payments, only 2% fraud ============
X, y = make_classification(n_samples=10_000, n_features=8, n_informative=4,
                           weights=[0.98], class_sep=1.2, n_clusters_per_class=1, flip_y=0, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Train: {y_train.sum()} frauds out of {len(y_train)} ({y_train.mean():.1%})\n")


# ============ 2. THREE FIXES (applied to TRAIN only, never to test!) ============
def undersample(X, y):
    """Throw away normal payments until there are as many as frauds."""
    fraud = np.where(y == 1)[0]                                   # positions of frauds
    normal = rng.choice(np.where(y == 0)[0], size=len(fraud), replace=False)  # same number of normals
    keep = np.concatenate([fraud, normal])
    return X[keep], y[keep]


def smote(X, y, k=5):
    """Mini SMOTE by hand: create NEW fake frauds between real frauds and their fraud neighbors."""
    fraud = X[y == 1]
    n_new = (y == 0).sum() - len(fraud)                           # how many to create to balance
    nn = NearestNeighbors(n_neighbors=k + 1).fit(fraud)           # +1 because the 1st neighbor is itself
    _, neighbors = nn.kneighbors(fraud)
    i = rng.integers(0, len(fraud), n_new)                        # pick random frauds
    j = neighbors[i, rng.integers(1, k + 1, n_new)]               # pick one of their fraud neighbors
    gap = rng.random((n_new, 1))                                  # random point on the line between them
    new = fraud[i] + gap * (fraud[j] - fraud[i])                  # A + gap × (B − A)
    return np.vstack([X, new]), np.concatenate([y, np.ones(n_new, dtype=int)])


X_under, y_under = undersample(X_train, y_train)
X_smote, y_smote = smote(X_train, y_train)

methods = {
    "1. Do nothing": (LogisticRegression(max_iter=1000), X_train, y_train),
    "2. Class weights": (LogisticRegression(max_iter=1000, class_weight="balanced"), X_train, y_train),
    "3. Undersampling": (LogisticRegression(max_iter=1000), X_under, y_under),
    "4. SMOTE": (LogisticRegression(max_iter=1000), X_smote, y_smote),
}

# ============ 3. TRAIN + TEST each method on the SAME untouched test set ============
rows = {}
for name, (model, Xt, yt) in methods.items():
    model.fit(Xt, yt)
    pred = model.predict(X_test)
    rows[name] = {
        "train size": len(yt),
        "frauds caught": f"{((pred == 1) & (y_test == 1)).sum()}/{y_test.sum()}",
        "false alarms": int(((pred == 1) & (y_test == 0)).sum()),
        "recall": recall_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred),
    }
table = pd.DataFrame(rows).T
print(table.to_string(float_format=lambda v: f"{v:.2f}"))


# ============ 4. CHARTS ============
fig, ax = plt.subplots(1, 2, figsize=(16, 5))

# 4a. What SMOTE does: new fake frauds BETWEEN real ones (shown on 2 features)
normal = X_train[y_train == 0]
real_fraud = X_train[y_train == 1]
fake_fraud = X_smote[len(X_train):]
ax[0].scatter(normal[:, 0], normal[:, 1], s=4, c="#CCCCCC", label="normal")
ax[0].scatter(fake_fraud[:300, 0], fake_fraud[:300, 1], s=10, c="#F4A582", label="fake frauds (SMOTE)")
ax[0].scatter(real_fraud[:, 0], real_fraud[:, 1], s=25, c="#C44E52", label="real frauds")
ax[0].set_title("SMOTE creates new frauds between real ones"); ax[0].legend()

# 4b. Recall vs precision for each method
pos = np.arange(len(table))
ax[1].bar(pos - 0.2, table["recall"].astype(float), width=0.4, label="recall (frauds caught)", color="#55A868")
ax[1].bar(pos + 0.2, table["precision"].astype(float), width=0.4, label="precision (right alarms)", color="#4C72B0")
ax[1].set_xticks(pos, table.index, rotation=15)
ax[1].set_ylim(0, 1); ax[1].set_title("Each fix: more frauds caught, more false alarms"); ax[1].legend()

for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "imbalanced.png", dpi=110)
print("\nChart saved!")s
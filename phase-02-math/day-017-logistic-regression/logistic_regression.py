import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# ============ 1. LOAD THE DATA ============
data = load_breast_cancer()
X = data.data                               # (569, 30): 30 measurements per tumor
y = 1 - data.target                         # sklearn uses 0 = malignant; we flip it so 1 = malignant
print("X shape:", X.shape, f"| malignant: {y.sum()} / {len(y)}")


# ============ 2. SPLIT + SCALE (train stats only) ============
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# stratify=y = keep the same % of malignant in train AND test (fair split)
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train_s = (X_train - mean) / std
X_test_s = (X_test - mean) / std


# ============ 3. THE MODEL ============
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squash any number into (0, 1)."""
    return 1 / (1 + np.exp(-z))             # np.exp(x) = e to the power x


class LogisticRegressionGD:
    def __init__(self, lr: float = 0.1, epochs: int = 1000, threshold: float = 0.5):
        self.lr, self.epochs, self.threshold = lr, epochs, threshold
        self.losses = []

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of class 1 (malignant) for each sample."""
        return sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Final decision: 1 if probability >= threshold, else 0."""
        return (self.predict_proba(X) >= self.threshold).astype(int)
        # (... >= ...) gives True/False -> .astype(int) turns them into 1/0

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        for _ in range(self.epochs):
            p = self.predict_proba(X)
            p_safe = np.clip(p, 1e-12, 1 - 1e-12)   # avoid log(0) = -infinity 💥
            loss = -np.mean(y * np.log(p_safe) + (1 - y) * np.log(1 - p_safe))
            self.losses.append(loss)                # cross-entropy
            self.w -= self.lr * (X.T @ (p - y)) / n # dw = Xᵀ(p − y) / n
            self.b -= self.lr * np.mean(p - y)      # db = mean(p − y)
        return self


# ============ 4. TRAIN + EVALUATE ============
model = LogisticRegressionGD().fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)

print("\n=== YOUR MODEL ===")
print(f"Train accuracy: {accuracy_score(y_train, model.predict(X_train_s)):.3f}")
print(f"Test accuracy:  {accuracy_score(y_test, y_pred):.3f}")

cm = confusion_matrix(y_test, y_pred)       # [[TN, FP], [FN, TP]]
tn, fp, fn, tp = cm.ravel()                 # ravel = flatten the 2x2 table into 4 numbers
print(f"\nConfusion matrix (test, {len(y_test)} patients):")
print(f"  ✅ TN (benign, said benign):       {tn}")
print(f"  ✅ TP (malignant, said malignant): {tp}")
print(f"  ❌ FP (false alarm):               {fp}")
print(f"  🚨 FN (missed cancer):             {fn}")


# ============ 5. COMPARE WITH SCIKIT-LEARN ============
sk = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
print(f"\nscikit-learn test accuracy: {accuracy_score(y_test, sk.predict(X_test_s)):.3f}")


# ============ 6. ONE PATIENT, IN DETAIL ============
i = 0
prob = model.predict_proba(X_test_s[i:i + 1])[0]   # [i:i+1] keeps it 2D (1, 30)
print(f"\nPatient #{i}: P(malignant) = {prob:.1%} -> predicted "
      f"{'MALIGNANT' if prob >= 0.5 else 'benign'} | real: "
      f"{'MALIGNANT' if y_test[i] == 1 else 'benign'}")
# :.1% = show as a percentage with 1 decimal


# ============ 7. PLOT ============
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

z = np.linspace(-8, 8, 200)
axes[0].plot(z, sigmoid(z), "b-", linewidth=2)
axes[0].axhline(0.5, color="red", linestyle="--", label="threshold 0.5")
axes[0].set_title("Sigmoid: any score -> probability")
axes[0].set_xlabel("score z"); axes[0].set_ylabel("probability")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(model.losses, "g-")
axes[1].set_title("Loss curve (cross-entropy)")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("loss"); axes[1].grid(alpha=0.3)

probs = model.predict_proba(X_test_s)
axes[2].hist(probs[y_test == 0], bins=20, alpha=0.6, label="really benign", color="green")
axes[2].hist(probs[y_test == 1], bins=20, alpha=0.6, label="really malignant", color="red")
# probs[y_test == 0] = keep only the probabilities of benign patients (boolean filter)
axes[2].axvline(0.5, color="black", linestyle="--")
axes[2].set_title("Predicted probabilities on the test set")
axes[2].set_xlabel("P(malignant)"); axes[2].set_ylabel("patients")
axes[2].legend(); axes[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("phase-02-math/day-017-logistic-regression/result.png", dpi=120)
print("\nChart saved!")
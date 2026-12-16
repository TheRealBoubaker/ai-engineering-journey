import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# ============ 1. LOAD THE REAL DATASET ============
data = fetch_california_housing()          # downloads once (~1 MB), then cached on your PC
X, y = data.data, data.target               # X: (20640, 8) features | y: (20640,) prices
names = data.feature_names
print("X shape:", X.shape, "| y shape:", y.shape)
print("Features:", names)


# ============ 2. TRAIN / TEST SPLIT (before anything else!) ============
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42    # 20% for test; random_state = seed (same split every run)
)
print(f"Train: {len(X_train)} houses | Test: {len(X_test)} houses")


# ============ 3. SCALING — statistics from TRAIN ONLY (no data leakage) ============
mean = X_train.mean(axis=0)                 # one mean per feature (axis=0 = per column)
std = X_train.std(axis=0)
X_train_s = (X_train - mean) / std
X_test_s = (X_test - mean) / std            # test scaled with TRAIN's mean/std ✅


# ============ 4. THE MODEL (vector version of yesterday's) ============
class LinearRegressionGD:
    def __init__(self, lr: float = 0.1, epochs: int = 500):
        self.lr, self.epochs = lr, epochs
        self.losses = []

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b                       # (n, 8) @ (8,) -> (n,)

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape                                   # n houses, d features
        self.w = np.zeros(d)                             # one weight per feature, start at 0
        self.b = 0.0
        for epoch in range(self.epochs):
            error = self.predict(X) - y
            self.losses.append(np.mean(error ** 2))      # MSE
            dw = 2 / n * (X.T @ error)                   # ALL 8 gradients at once (transpose!)
            db = 2 * np.mean(error)
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ============ 5. TRAIN + EVALUATE YOUR MODEL ============
model = LinearRegressionGD(lr=0.1, epochs=500).fit(X_train_s, y_train)

print("\n=== YOUR MODEL ===")
print(f"Train RMSE: {rmse(y_train, model.predict(X_train_s)):.3f}  "
      f"| Test RMSE: {rmse(y_test, model.predict(X_test_s)):.3f}")
print(f"Test R²:    {r2_score(y_test, model.predict(X_test_s)):.3f}")


# ============ 6. COMPARE WITH SCIKIT-LEARN ============
sk = LinearRegression().fit(X_train_s, y_train)
print("\n=== SCIKIT-LEARN ===")
print(f"Test RMSE: {rmse(y_test, sk.predict(X_test_s)):.3f} | "
      f"Test R²: {r2_score(y_test, sk.predict(X_test_s)):.3f}")


# ============ 7. WHAT DID THE MODEL LEARN? ============
# Because features are scaled, weights are comparable: bigger |w| = more important
print("\nFeature importance (your weights, sorted):")
for i in np.argsort(-np.abs(model.w)):           # sort by |weight|, biggest first
    sign = "↑ raises" if model.w[i] > 0 else "↓ lowers"
    print(f"  {names[i]:<11} w = {model.w[i]:+.3f}  {sign} the price")
    # :+.3f = always show the sign (+ or -)


# ============ 8. PLOT ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

y_pred = model.predict(X_test_s)
ax1.scatter(y_test, y_pred, alpha=0.2, s=5)
ax1.plot([0, 5], [0, 5], "r--", label="perfect prediction")   # the diagonal
ax1.set_xlabel("Real price ($100k)"); ax1.set_ylabel("Predicted price ($100k)")
ax1.set_title("Test set: predicted vs real")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(model.losses, "g-")
ax2.set_xlabel("epoch"); ax2.set_ylabel("Train MSE")
ax2.set_title("Loss curve"); ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("phase-02-math/day-016-multi-regression/result.png", dpi=120)
print("\nChart saved!")
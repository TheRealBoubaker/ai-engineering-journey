import numpy as np
from sklearn.linear_model import LinearRegression   # the pro version
from sklearn.metrics import r2_score

# Same data as before (same seed = identical houses)
rng = np.random.default_rng(42)
size = rng.uniform(50, 200, 100)
price = 1.5 * size + 40 + rng.normal(0, 15, 100)


# ============ 1. YOUR gradient descent (short version) ============
mean, std = size.mean(), size.std()
x = (size - mean) / std
w, b = 0.0, 0.0
for _ in range(200):
    error = w * x + b - price
    w -= 0.1 * 2 * np.mean(error * x)
    b -= 0.1 * 2 * np.mean(error)
gd_w, gd_b = w / std, b - w * mean / std          # back to original units


# ============ 2. NORMAL EQUATION: θ = (XᵀX)⁻¹ Xᵀy ============
X = np.column_stack([size, np.ones(len(size))])   # add a column of 1s -> it handles b
# Each row = [size, 1], so X @ [w, b] = w × size + b × 1
theta = np.linalg.inv(X.T @ X) @ X.T @ price      # transpose + inverse from Day 10!
ne_w, ne_b = theta


# ============ 3. SCIKIT-LEARN ============
sk_model = LinearRegression()
sk_model.fit(size.reshape(-1, 1), price)          # sklearn wants a 2D array: (100, 1)
# reshape(-1, 1) = "make it 1 column, as many rows as needed"
sk_w, sk_b = sk_model.coef_[0], sk_model.intercept_
# coef_ = the weights, intercept_ = the bias (sklearn's names)


# ============ 4. COMPARE ============
print(f"{'Method':<22} {'w':>8} {'b':>8}")
print("-" * 40)
print(f"{'True rule':<22} {1.5:8.3f} {40:8.3f}")
print(f"{'Your gradient descent':<22} {gd_w:8.3f} {gd_b:8.3f}")
print(f"{'Normal equation':<22} {ne_w:8.3f} {ne_b:8.3f}")
print(f"{'scikit-learn':<22} {sk_w:8.3f} {sk_b:8.3f}")

r2 = r2_score(price, sk_model.predict(size.reshape(-1, 1)))
print(f"\nR² score = {r2:.3f}  (1.0 = perfect)")
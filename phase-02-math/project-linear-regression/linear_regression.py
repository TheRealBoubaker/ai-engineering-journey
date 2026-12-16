import numpy as np
import matplotlib.pyplot as plt

# ============ 1. DATA: 100 houses (size m² -> price in thousand TND) ============
rng = np.random.default_rng(42)                 # seed = same data every run
size = rng.uniform(50, 200, 100)                # 100 random sizes between 50 and 200 m²
price = 1.5 * size + 40 + rng.normal(0, 15, 100)
# ↑ the "true" rule is price = 1.5 × size + 40, plus random noise (real life is messy)
# The model does NOT know 1.5 and 40. It must discover them!


# ============ 2. FEATURE SCALING (standardization) ============
mean, std = size.mean(), size.std()
x = (size - mean) / std                         # sizes now around 0, mostly between -2 and 2
y = price


# ============ 3. THE MODEL ============
class LinearRegressionGD:
    """Linear regression trained with gradient descent, from scratch."""

    def __init__(self, lr: float = 0.1, epochs: int = 200):
        self.lr = lr                            # learning rate (step size)
        self.epochs = epochs                    # how many training steps
        self.w = 0.0                            # start with w = 0 (knows nothing)
        self.b = 0.0
        self.losses = []                        # to draw the loss curve

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.w * x + self.b              # the straight line

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        """Train: find w and b that minimize the MSE. ("fit" = the standard ML name)"""
        for epoch in range(self.epochs):
            error = self.predict(x) - y                 # prediction − real
            loss = np.mean(error ** 2)                  # MSE
            self.losses.append(loss)

            dw = 2 * np.mean(error * x)                 # ∂MSE/∂w
            db = 2 * np.mean(error)                     # ∂MSE/∂b

            self.w -= self.lr * dw                      # step downhill
            self.b -= self.lr * db

            if epoch % 40 == 0:                         # % = remainder -> print every 40 epochs
                print(f"epoch {epoch:3d}  loss = {loss:9.2f}  w = {self.w:6.2f}  b = {self.b:6.2f}")
        return self                                     # return self = allows model.fit(...).predict(...)


# ============ 4. TRAIN ============
model = LinearRegressionGD(lr=0.1, epochs=200)
model.fit(x, y)

# Convert w, b back to the ORIGINAL units (because we scaled x)
#   price = w × (size − mean)/std + b  =  (w/std) × size + (b − w×mean/std)
real_w = model.w / std
real_b = model.b - model.w * mean / std
print(f"\nLearned rule: price = {real_w:.2f} × size + {real_b:.2f}")
print("True rule:    price = 1.50 × size + 40.00")

# ============ 5. EVALUATE ============
predictions = model.predict(x)
rmse = np.sqrt(np.mean((predictions - y) ** 2))
print(f"RMSE = {rmse:.1f}  -> on average, predictions are off by ~{rmse:.0f}k TND")

# ============ 6. PREDICT a new house ============
new_size = 120
pred = model.predict((new_size - mean) / std)   # ⚠️ scale the new input the SAME way!
print(f"Predicted price for {new_size} m²: {pred:.1f}k TND")


# ============ 7. PLOT ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

ax1.scatter(size, price, alpha=0.6, label="real houses")
line_x = np.linspace(50, 200, 100)
ax1.plot(line_x, real_w * line_x + real_b, "r-", linewidth=2.5, label="learned model")
ax1.plot(new_size, pred, "g*", markersize=18, label=f"prediction {new_size} m²")
ax1.set_xlabel("Size (m²)"); ax1.set_ylabel("Price (k TND)")
ax1.set_title("Linear regression from scratch")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(model.losses, "g-")
ax2.set_yscale("log")
ax2.set_xlabel("epoch"); ax2.set_ylabel("MSE (log)")
ax2.set_title("Loss curve: the model is learning")
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("phase-02-math/project-linear-regression/result.png", dpi=120)
print("Chart saved!")
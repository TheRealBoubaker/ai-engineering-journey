from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

HERE = Path(__file__).parent

# ============ 1. DATA: a sine curve + noise ============
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 1, 40))                    # 40 random x values between 0 and 1
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 40)    # the true pattern = a sine wave + noise
X = x.reshape(-1, 1)                                  # sklearn wants 2D: (40, 1)

idx = rng.permutation(40)                             # shuffle the positions
train, test = idx[:20], idx[20:]                      # 20 points to train, 20 to test
X_plot = np.linspace(0, 1, 300).reshape(-1, 1)        # smooth x values to draw the curves


def make_model(degree: int, model=None):
    """Polynomial features -> scaling -> a regression model, in one pipeline."""
    return make_pipeline(                             # make_pipeline = Pipeline without naming steps
        PolynomialFeatures(degree, include_bias=False),   # adds x², x³, ... x^degree
        StandardScaler(),
        model or LinearRegression(),                  # "or": use the given model, else LinearRegression
    )


def rmse(model, idx) -> float:
    return float(np.sqrt(mean_squared_error(y[idx], model.predict(X[idx]))))


fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# ============ 2. UNDERFIT vs GOOD vs OVERFIT ============
for ax, degree, label in zip(axes[0], [1, 4, 15], ["Underfitting 😴", "Good fit ✅", "Overfitting 🤯"]):
    model = make_model(degree).fit(X[train], y[train])
    ax.scatter(x[train], y[train], label="train", color="#4C72B0")
    ax.scatter(x[test], y[test], label="test", color="#DD8452", marker="x")
    ax.plot(X_plot, model.predict(X_plot), "g-", linewidth=2, label=f"degree {degree}")
    ax.set_ylim(-2, 2)
    ax.set_title(f"{label}\ntrain RMSE {rmse(model, train):.2f} | test RMSE {rmse(model, test):.2f}")
    ax.legend(loc="lower left"); ax.grid(alpha=0.3)


# ============ 3. VALIDATION CURVE: train vs test error for every degree ============
degrees = range(1, 16)
train_err, test_err = [], []
for d in degrees:
    m = make_model(d).fit(X[train], y[train])
    train_err.append(rmse(m, train))
    test_err.append(rmse(m, test))

ax = axes[1, 0]
ax.plot(degrees, train_err, "o-", label="train error")
ax.plot(degrees, test_err, "o-", label="test error")
best_d = degrees[int(np.argmin(test_err))]             # the degree with the lowest TEST error
ax.axvline(best_d, color="green", linestyle="--", label=f"sweet spot (degree {best_d})")
ax.set_yscale("log")
ax.set_xlabel("polynomial degree (complexity)"); ax.set_ylabel("RMSE (log)")
ax.set_title("Bias-variance trade-off"); ax.legend(); ax.grid(alpha=0.3)


# ============ 4. RIDGE: regularization tames the degree-15 model ============
ax = axes[1, 1]
ax.scatter(x[train], y[train], color="#4C72B0", s=20)
for alpha, color in [(1e-6, "red"), (0.01, "orange"), (1, "green")]:
    m = make_model(15, Ridge(alpha=alpha)).fit(X[train], y[train])
    ax.plot(X_plot, m.predict(X_plot), color=color, linewidth=2,
            label=f"α = {alpha:g} | test RMSE {rmse(m, test):.2f}")
ax.set_ylim(-2, 2)
ax.set_title("Ridge on degree 15: bigger α → smoother"); ax.legend(fontsize=8); ax.grid(alpha=0.3)


# ============ 5. LASSO: pushes useless weights to exactly 0 ============
ax = axes[1, 2]
ridge = make_model(15, Ridge(alpha=0.01)).fit(X[train], y[train])
lasso = make_model(15, Lasso(alpha=0.01, max_iter=100_000)).fit(X[train], y[train])
ridge_w = ridge[-1].coef_                              # [-1] = the last step of the pipeline (the model)
lasso_w = lasso[-1].coef_
pos = np.arange(1, 16)
ax.bar(pos - 0.2, ridge_w, width=0.4, label="Ridge weights")
ax.bar(pos + 0.2, lasso_w, width=0.4, label="Lasso weights")
ax.set_xlabel("feature (x, x², ..., x¹⁵)"); ax.set_ylabel("weight")
ax.set_title(f"Lasso set {int(np.sum(lasso_w == 0))} of 15 weights to exactly 0")
ax.legend(); ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(HERE / "overfitting.png", dpi=110)
print(f"Sweet spot: degree {best_d} | Lasso kept {int(np.sum(lasso_w != 0))} of 15 features")
print("Chart saved!")
import numpy as np
import matplotlib.pyplot as plt


def loss(p: np.ndarray) -> float:
    x, y = p
    return x ** 2 + 2 * y ** 2


def grad(p: np.ndarray) -> np.ndarray:
    x, y = p
    return np.array([2 * x, 4 * y])       # [∂/∂x, ∂/∂y]


def gradient_descent(start, lr: float, steps: int = 30) -> np.ndarray:
    p = np.array(start, dtype=float)
    path = [p.copy()]                     # .copy() = save a snapshot, not a link
    for _ in range(steps):
        p = p - lr * grad(p)              # the SAME formula, now with vectors
        path.append(p.copy())
    return np.array(path)                 # shape (steps+1, 2)


start = [-2.5, 2.0]
learning_rates = [0.01, 0.1, 0.45, 0.55]

# Background map (contour lines)
xs = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(xs, xs)
Z = X ** 2 + 2 * Y ** 2

fig, axes = plt.subplots(2, 4, figsize=(18, 8))

for i, lr in enumerate(learning_rates):
    path = gradient_descent(start, lr)
    final_loss = loss(path[-1])

    # Top row: the path on the map
    ax = axes[0, i]
    ax.contour(X, Y, Z, levels=15, cmap="viridis", alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], "ro-", markersize=3, linewidth=1)
    ax.plot(0, 0, "k*", markersize=14)            # the minimum
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    ax.set_title(f"lr = {lr}\nfinal loss = {final_loss:.2g}")
    # :.2g = short format, switches to scientific notation for big/small numbers

    # Bottom row: the loss curve
    losses = [loss(p) for p in path]
    axes[1, i].plot(losses, "g-o", markersize=3)
    axes[1, i].set_yscale("log")                  # log scale: see tiny AND huge values
    axes[1, i].set_xlabel("step"); axes[1, i].set_ylabel("loss (log)")
    axes[1, i].grid(alpha=0.3)

    print(f"lr = {lr:<5} final position = {np.round(path[-1], 4)}  loss = {final_loss:.3g}")

fig.suptitle("Same algorithm, different learning rates", fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig("phase-02-math/day-014-gradient-descent/gd_2d.png", dpi=110)
print("Chart saved!")
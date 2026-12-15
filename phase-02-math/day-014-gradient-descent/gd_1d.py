import numpy as np
import matplotlib.pyplot as plt


def f(x: float) -> float:
    return x ** 2              # the "loss" we want to minimize


def df(x: float) -> float:
    return 2 * x               # its derivative (the slope)


def gradient_descent(start: float, lr: float, steps: int) -> list[float]:
    """Run gradient descent and return every x visited (the path)."""
    x = start
    path = [x]
    for i in range(steps):
        g = df(x)              # 1. which way is uphill?
        x = x - lr * g         # 2. step downhill
        path.append(x)
        if abs(g) < 1e-6:      # 3. flat enough? stop (convergence). abs = absolute value
            print(f"Converged after {i + 1} steps")
            break
    return path


path = gradient_descent(start=4.0, lr=0.1, steps=50)

# Print the first steps: same numbers as your table!
for i, x in enumerate(path[:5]):
    print(f"step {i}: x = {x:.4f}   loss = {f(x):.4f}")
print(f"...\nfinal: x = {path[-1]:.6f}   loss = {f(path[-1]):.8f}")
# path[-1] = the LAST element of the list


# ---------- Plot: the curve + the path of the ball ----------
xs = np.linspace(-5, 5, 200)
path = np.array(path)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(xs, f(xs), "b-", label="loss = x²")
ax1.plot(path, f(path), "ro-", markersize=4, label="gradient descent path")
ax1.set_title("The ball rolls down to the minimum")
ax1.set_xlabel("x (the weight)"); ax1.set_ylabel("loss")
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(f(path), "g-o", markersize=3)
ax2.set_title("Loss curve: loss goes down at each step")
ax2.set_xlabel("step"); ax2.set_ylabel("loss")
ax2.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("phase-02-math/day-014-gradient-descent/gd_1d.png", dpi=120)
print("Chart saved!")
import numpy as np
import matplotlib.pyplot as plt


# ---------- 1. Numerical gradient (works for any number of inputs) ----------
def gradient(f, point: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Return the vector of partial derivatives of f at point."""
    grad = np.zeros_like(point, dtype=float)     # vector of zeros, same size as point
    for i in range(len(point)):
        step = np.zeros_like(point, dtype=float)
        step[i] = h                              # move ONLY along variable i (others frozen)
        grad[i] = (f(point + step) - f(point - step)) / (2 * h)
    return grad


def f(p):
    x, y = p                                     # unpack the 2 coordinates
    return x ** 2 + 3 * y

point = np.array([2.0, 5.0])
print("Numerical gradient at (2,5):", np.round(gradient(f, point), 4))   # [4, 3]
print("Rule      gradient at (2,5): [2x, 3] =", [2 * 2, 3])


# ---------- 2. Chain rule check: y = (3x + 1)² ----------
g = lambda x: (3 * x + 1) ** 2
x0 = 1.0
numerical = (g(x0 + 1e-5) - g(x0 - 1e-5)) / 2e-5
u = 3 * x0 + 1
chain = 2 * u * 3                                # dy/du × du/dx
print(f"\nChain rule at x=1: numerical = {numerical:.4f} | chain rule = {chain}")


# ---------- 3. A landscape (a bowl) + gradient arrows ----------
def bowl(p):
    x, y = p
    return x ** 2 + 2 * y ** 2                   # minimum at (0, 0)

# Grid of points for the map
xs = np.linspace(-3, 3, 100)
ys = np.linspace(-3, 3, 100)
X, Y = np.meshgrid(xs, ys)                       # meshgrid = all (x, y) combinations
Z = X ** 2 + 2 * Y ** 2                          # altitude at each point

fig, ax = plt.subplots(figsize=(7, 6))
contours = ax.contour(X, Y, Z, levels=15, cmap="viridis")   # altitude lines
ax.clabel(contours, inline=True, fontsize=7)                # write the altitude on lines

# Arrows: -gradient at some points (the downhill direction)
for px in [-2.5, -1.2, 0.8, 2.2]:
    for py in [-2.2, -0.8, 1.0, 2.3]:
        g_vec = gradient(bowl, np.array([px, py]))
        down = -g_vec / np.linalg.norm(g_vec) * 0.5          # normalize, length 0.5
        ax.arrow(px, py, down[0], down[1], head_width=0.12, color="red")

ax.plot(0, 0, "k*", markersize=15, label="minimum (0,0)")   # black star
ax.set_title("Red arrows = −gradient = the downhill direction")
ax.set_aspect("equal"); ax.legend()
fig.tight_layout()
fig.savefig("phase-02-math/day-013-gradients/gradients.png", dpi=120)
print("\nChart saved!")
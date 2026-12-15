import numpy as np
import matplotlib.pyplot as plt


# ---------- 1. Numerical derivative: works for ANY function ----------
def derivative(f, x: float, h: float = 1e-5) -> float:
    """Approximate the slope of f at x. 1e-5 = 0.00001 (scientific notation)."""
    return (f(x + h) - f(x - h)) / (2 * h)
    # Using x-h AND x+h ("central difference") is more accurate than x and x+h


# A function can be passed as an argument, like any value!
def f(x):
    return x ** 2


print("Numerical f'(3) =", round(derivative(f, 3), 4))   # ≈ 6
print("Rule      f'(3) =", 2 * 3)                         # 2x = 6

# Check other functions against the rules
tests = [
    ("x³",       lambda x: x ** 3,          lambda x: 3 * x ** 2),
    ("5x² + 2x", lambda x: 5*x**2 + 2*x,    lambda x: 10*x + 2),
    ("7",        lambda x: 7,               lambda x: 0),
]
x0 = 2.0
print(f"\nAt x = {x0}:")
for name, func, rule in tests:
    print(f"  {name:<9} numerical = {derivative(func, x0):8.4f} | rule = {rule(x0)}")


# ---------- 2. Draw x² with tangent lines at several points ----------
xs = np.linspace(-4, 4, 200)          # 200 evenly spaced numbers from -4 to 4
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(xs, f(xs), "b-", linewidth=2, label="f(x) = x²")

for x0, color in [(-3, "red"), (0, "green"), (2, "orange")]:
    slope = derivative(f, x0)
    # Tangent line formula: y = f(x0) + slope × (x - x0)
    xt = np.linspace(x0 - 1.5, x0 + 1.5, 10)
    ax.plot(xt, f(x0) + slope * (xt - x0), "--", color=color,
            label=f"slope at x={x0}: {slope:.1f}")
    ax.plot(x0, f(x0), "o", color=color, markersize=8)   # dot on the curve

ax.set_ylim(-2, 17)
ax.axhline(0, color="black", lw=0.5); ax.axvline(0, color="black", lw=0.5)
ax.set_title("The derivative = the slope at each point")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("phase-02-math/day-012-derivatives/derivatives.png", dpi=120)
print("\nChart saved!")
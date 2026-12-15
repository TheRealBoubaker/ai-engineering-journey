import numpy as np
import matplotlib.pyplot as plt

A = np.array([[3, 1],
              [0, 2]])

# np.linalg.eig returns: eigenvalues (λ) and eigenvectors (as COLUMNS)
eigenvalues, eigenvectors = np.linalg.eig(A)
print("Eigenvalues  λ:", eigenvalues)
print("Eigenvectors (columns):\n", np.round(eigenvectors, 3))

# ---------- Check A @ v == λ * v for each pair ----------
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]          # [:, i] = all rows, column i -> the i-th eigenvector
    lam = eigenvalues[i]
    print(f"\nv{i} = {np.round(v, 3)}, λ = {lam}")
    print("  A @ v   =", np.round(A @ v, 3))
    print("  λ * v   =", np.round(lam * v, 3))
    print("  equal?  ", np.allclose(A @ v, lam * v))   # allclose = equal (with tolerance)


# ---------- Visualize: eigenvector vs normal vector ----------
def arrow(ax, v, color, label):
    # quiver draws an arrow from (0,0) to v
    ax.quiver(0, 0, v[0], v[1], angles="xy", scale_units="xy", scale=1,
              color=color, label=label, width=0.012)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# Left: an eigenvector -> same direction after A, just longer
v = eigenvectors[:, 0]
arrow(axes[0], v, "blue", "v (eigenvector)")
arrow(axes[0], A @ v, "red", f"A @ v  (= {eigenvalues[0]:.0f} × v)")
axes[0].set_title("Eigenvector: direction KEPT, only stretched")

# Right: a normal vector -> direction CHANGES
u = np.array([0, 1])
arrow(axes[1], u, "blue", "u (normal vector)")
arrow(axes[1], A @ u, "red", "A @ u")
axes[1].set_title("Normal vector: direction CHANGED")

for ax in axes:
    ax.set_xlim(-1, 4); ax.set_ylim(-1, 4)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
    ax.axhline(0, color="black", lw=0.5); ax.axvline(0, color="black", lw=0.5)

fig.tight_layout()
fig.savefig("phase-02-math/day-011-eigen-pca/eigen.png", dpi=120)
print("\nChart saved!")
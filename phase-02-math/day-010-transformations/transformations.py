import numpy as np
import matplotlib.pyplot as plt

# ============ 1. TRANSPOSE, IDENTITY, INVERSE ============
A = np.array([[1, 2, 3],
              [4, 5, 6]])
print("A shape:", A.shape, "-> A.T shape:", A.T.shape)    # (2,3) -> (3,2)

I = np.eye(2)                                              # identity 2x2
v = np.array([3, 5])
print("I @ v =", I @ v)                                    # [3. 5.] unchanged

M = np.array([[2, 1],
              [1, 1]])
M_inv = np.linalg.inv(M)                                   # the inverse
print("M @ M_inv =\n", np.round(M @ M_inv, 5))             # identity!
w = M @ v                                                  # transform v
print("v =", v, "-> M@v =", w, "-> M_inv@w =", M_inv @ w)  # back to v


# ============ 2. VISUALIZE TRANSFORMATIONS ============
# A square: its 4 corners (+ the first one again, to close the shape)
# Each COLUMN is one point (x, y)
square = np.array([[0, 1, 1, 0, 0],
                   [0, 0, 1, 1, 0]])                       # shape (2, 5)

theta = np.radians(45)                                     # 45 degrees -> radians
transformations = {
    "Scale x2":   np.array([[2, 0], [0, 2]]),
    "Stretch":    np.array([[2, 0], [0, 0.5]]),
    "Rotate 45°": np.array([[np.cos(theta), -np.sin(theta)],
                            [np.sin(theta),  np.cos(theta)]]),
    "Shear":      np.array([[1, 1], [0, 1]]),
    "Flip":       np.array([[-1, 0], [0, 1]]),
}

# 1 row of 5 small charts
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, (name, T) in zip(axes, transformations.items()):
    new_square = T @ square                                # transform ALL points at once!
    ax.plot(square[0], square[1], "b--", label="original")       # blue dashed
    ax.plot(new_square[0], new_square[1], "r-", linewidth=2,
            label="transformed")                                  # red solid
    ax.set_title(f"{name}\n{np.round(T, 2).tolist()}", fontsize=9)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1, 2.5)
    ax.set_aspect("equal")                                 # same scale on x and y
    ax.grid(alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)            # x axis
    ax.axvline(0, color="black", linewidth=0.5)            # y axis

axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("A matrix = a machine that moves space", fontweight="bold")
fig.tight_layout()
fig.savefig("phase-02-math/day-010-transformations/transformations.png", dpi=120)
print("\nChart saved!")
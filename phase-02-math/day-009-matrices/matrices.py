import numpy as np

# ============ 1. MATRIX FROM SCRATCH ============
# A matrix in pure Python = a list of rows (a list of lists)
A = [[1, 2],
     [3, 4]]
B = [[5, 6],
     [7, 8]]


def shape(M: list[list[float]]) -> tuple[int, int]:
    """(rows, columns)."""
    return len(M), len(M[0])


def matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    """Matrix multiplication from scratch: C[i][j] = row i of A · column j of B."""
    m, n = shape(A)
    n2, p = shape(B)
    if n != n2:                                     # the shape rule!
        raise ValueError(f"Shape mismatch: ({m},{n}) @ ({n2},{p})")

    C = [[0] * p for _ in range(m)]                 # empty (m, p) result filled with 0
    for i in range(m):                              # for each row of A
        for j in range(p):                          # for each column of B
            for k in range(n):                      # dot product: walk along both
                C[i][j] += A[i][k] * B[k][j]
    return C


print("From scratch A @ B =", matmul(A, B))         # [[19, 22], [43, 50]]


# ============ 2. NUMPY ============
A_np = np.array(A)
B_np = np.array(B)
print("NumPy A @ B =\n", A_np @ B_np)
print("Shape of A:", A_np.shape)                    # (2, 2)
print("A @ B == B @ A ?", np.array_equal(A_np @ B_np, B_np @ A_np))  # False! order matters


# ============ 3. A REAL MINI NEURAL LAYER ============
# 4 houses (batch), 3 features each: [surface m², rooms, age]
X = np.array([
    [120, 3, 15],
    [80,  2, 5],
    [150, 4, 30],
    [60,  1, 2],
])                                                  # shape (4, 3)

# A layer with 2 neurons. Each COLUMN = one neuron's weights for the 3 features
#   neuron 0: "price score"   neuron 1: "renovation-need score"
W = np.array([
    [2.0,  0.0],     # weight of surface
    [10.0, 0.5],     # weight of rooms
    [-1.0, 1.0],     # weight of age
])                                                  # shape (3, 2)

b = np.array([5.0, -3.0])                           # bias: one extra number per neuron

output = X @ W + b                                  # (4,3) @ (3,2) -> (4,2), then + bias
print("\nX shape:", X.shape, "| W shape:", W.shape, "| output shape:", output.shape)
print("Layer output (one row per house, one column per neuron):\n", output)
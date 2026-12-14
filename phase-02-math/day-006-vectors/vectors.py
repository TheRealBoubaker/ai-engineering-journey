import math
import numpy as np                     # "np" is the standard nickname for numpy

# ============ 1. PURE PYTHON (to understand the logic) ============
a = [1, 2]
b = [3, 4]

# Addition: add component by component
# zip(a, b) pairs the elements: (1,3), (2,4)
add = [x + y for x, y in zip(a, b)]
print("Python  a + b =", add)              # [4, 6]

# Scalar multiplication: multiply each component
scaled = [2 * x for x in a]
print("Python  2 * a =", scaled)           # [2, 4]

# Norm: square root of the sum of squares (Pythagoras)
norm = math.sqrt(sum(x ** 2 for x in b))
print("Python  |b|   =", norm)             # 5.0


# ============ 2. NUMPY (how pros do it) ============
a = np.array([1, 2])                   # np.array = a NumPy vector
b = np.array([3, 4])

print("NumPy   a + b =", a + b)            # same result, no loop needed!
print("NumPy   2 * a =", 2 * a)
print("NumPy   |b|   =", np.linalg.norm(b))   # linalg = linear algebra tools


# ============ 3. AI EXAMPLE: average house ============
# 3 houses: [surface m², rooms, age]
house1 = np.array([120, 3, 15])
house2 = np.array([80, 2, 5])
house3 = np.array([150, 4, 30])

average = (house1 + house2 + house3) / 3   # add vectors, then divide (scalar)
print("Average house =", average)          # [116.67, 3., 16.67]
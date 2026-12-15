import math


class Vector:
    """A mathematical vector, built from scratch (a mini NumPy)."""

    def __init__(self, *components: float):
        # *components = accept ANY number of arguments: Vector(1, 2) or Vector(1, 2, 3)
        if not components:
            raise ValueError("A vector needs at least one component")
        self.components = tuple(float(c) for c in components)
        # tuple = like a list but can't be changed (immutable) -> safer

    # ---------- Display ----------
    def __repr__(self) -> str:
        # __repr__ = the "developer" view, used by print() and in lists
        return f"Vector{self.components}"

    # ---------- Size and access ----------
    def __len__(self) -> int:              # len(v) -> the dimension
        return len(self.components)

    def __getitem__(self, i: int) -> float:  # v[0] -> first component
        return self.components[i]

    # ---------- Safety check ----------
    def _check_same_dim(self, other: "Vector") -> None:
        if len(self) != len(other):
            raise ValueError(f"Dimension mismatch: {len(self)} vs {len(other)}")

    # ---------- Comparison ----------
    def __eq__(self, other: object) -> bool:   # v1 == v2
        if not isinstance(other, Vector) or len(self) != len(other):
            return False                       # isinstance = "is it a Vector?"
        # math.isclose: compare decimals safely (0.1 + 0.2 isn't exactly 0.3!)
        return all(math.isclose(a, b) for a, b in zip(self, other))
        # all(...) = True only if EVERY pair is close

    # ---------- Operations ----------
    def __add__(self, other: "Vector") -> "Vector":   # v1 + v2
        self._check_same_dim(other)
        return Vector(*(a + b for a, b in zip(self, other)))
        # *(...) unpacks the results into separate arguments for Vector()

    def __sub__(self, other: "Vector") -> "Vector":   # v1 - v2
        self._check_same_dim(other)
        return Vector(*(a - b for a, b in zip(self, other)))

    def __mul__(self, scalar: float) -> "Vector":     # v * 3
        return Vector(*(a * scalar for a in self))

    def __rmul__(self, scalar: float) -> "Vector":    # 3 * v  (r = "reversed")
        return self * scalar

    def dot(self, other: "Vector") -> float:          # v1.dot(v2)
        self._check_same_dim(other)
        return sum(a * b for a, b in zip(self, other))

    def __matmul__(self, other: "Vector") -> float:   # v1 @ v2 (like NumPy!)
        return self.dot(other)

    # ---------- Geometry ----------
    def norm(self) -> float:
        """Length of the vector (Pythagoras)."""
        return math.sqrt(self.dot(self))       # v·v = sum of squares!

    def normalize(self) -> "Vector":
        """Same direction, but length 1 (a 'unit vector')."""
        n = self.norm()
        if n == 0:
            raise ValueError("Cannot normalize a zero vector")
        return self * (1 / n)

    def cosine_similarity(self, other: "Vector") -> float:
        """Score from -1 (opposite) to 1 (same direction)."""
        return self.dot(other) / (self.norm() * other.norm())


if __name__ == "__main__":
    a = Vector(1, 2, 3)
    b = Vector(4, 5, 6)
    print("a      =", a)
    print("a + b  =", a + b)
    print("a - b  =", a - b)
    print("3 * a  =", 3 * a)
    print("a @ b  =", a @ b)
    print("|a|    =", round(a.norm(), 3))
    print("unit a =", a.normalize())
    print("cos    =", round(a.cosine_similarity(b), 3))
    print("len(a) =", len(a), "| a[0] =", a[0])
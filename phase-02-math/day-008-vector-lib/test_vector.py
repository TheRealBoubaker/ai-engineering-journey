import numpy as np
import pytest
from vector import Vector


# ---------- Basic behavior ----------
def test_create_and_access():
    v = Vector(1, 2, 3)
    assert len(v) == 3
    assert v[0] == 1.0


def test_empty_vector_raises():
    with pytest.raises(ValueError):
        Vector()


def test_add_and_sub():
    assert Vector(1, 2) + Vector(3, 4) == Vector(4, 6)
    assert Vector(5, 5) - Vector(1, 2) == Vector(4, 3)


def test_scalar_multiplication_both_sides():
    assert Vector(1, 2) * 3 == Vector(3, 6)      # __mul__
    assert 3 * Vector(1, 2) == Vector(3, 6)      # __rmul__


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        Vector(1, 2) + Vector(1, 2, 3)


def test_norm_pythagoras():
    assert Vector(3, 4).norm() == 5.0


def test_normalize_gives_length_one():
    assert Vector(3, 4).normalize().norm() == pytest.approx(1.0)


def test_normalize_zero_raises():
    with pytest.raises(ValueError):
        Vector(0, 0).normalize()


def test_cosine_special_cases():
    assert Vector(1, 1).cosine_similarity(Vector(10, 10)) == pytest.approx(1.0)   # same
    assert Vector(1, 0).cosine_similarity(Vector(0, 1)) == pytest.approx(0.0)     # perpendicular
    assert Vector(1, 0).cosine_similarity(Vector(-1, 0)) == pytest.approx(-1.0)   # opposite


# ---------- Compare with NumPy (the reference) ----------
# parametrize = run this test once for EACH pair of vectors below
@pytest.mark.parametrize("a, b", [
    ([1, 2, 3], [4, 5, 6]),
    ([0.5, -1.2], [3.3, 2.1]),
    ([10, 0, -3, 7], [-2, 4, 1, 9]),
])
def test_matches_numpy(a, b):
    va, vb = Vector(*a), Vector(*b)
    na, nb = np.array(a), np.array(b)

    assert va @ vb == pytest.approx(na @ nb)                  # dot product
    assert va.norm() == pytest.approx(np.linalg.norm(na))     # norm
    assert list(va + vb) == pytest.approx(list(na + nb))      # addition
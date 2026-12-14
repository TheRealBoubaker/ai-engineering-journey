import pytest                                  # the testing library
from grades import average, best_grade, has_passed   # import YOUR functions


def test_average():
    assert average([10, 20]) == 15             # (10+20)/2 = 15 -> must be True


def test_best_grade():
    assert best_grade([8, 17, 12]) == 17


def test_has_passed_true():
    assert has_passed([12, 14]) is True        # average 13 >= 10


def test_has_passed_false():
    assert has_passed([5, 8]) is False         # average 6.5 < 10


def test_custom_threshold():
    assert has_passed([12, 13], threshold=15) is False   # 12.5 < 15


def test_average_empty_raises_error():
    # pytest.raises = "I EXPECT this code to raise ValueError"
    with pytest.raises(ValueError):
        average([])
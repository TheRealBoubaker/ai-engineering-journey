# A student's grades: we'll compute the average, the best grade, and pass/fail

def average(grades: list[float]) -> float:
    """Compute the average of a list of grades.

    Args:
        grades: list of grades (e.g. [12.5, 9.0, 15.0]).

    Returns:
        The average as a float.

    Raises:
        ValueError: if the list is empty.
    """
    if not grades:
        raise ValueError("No grades")
    return sum(grades) / len(grades)

def best_grade(grades: list[float]) -> float:
    """Return the highest grade in the list."""
    return max(grades)


def has_passed(grades: list[float], threshold: float = 10.0) -> bool:
    """Return True if the average is at least the threshold (default 10)."""
    return average(grades) >= threshold
# Runs only when you launch this file directly (not when another file imports it)
if __name__ == "__main__":
    my_grades = [12.5, 9.0, 15.0, 11.5]
    print(f"Average: {average(my_grades):.2f}")    # :.2f = show 2 decimals
    print(f"Best: {best_grade(my_grades)}")
    print(f"Passed: {has_passed(my_grades)}")
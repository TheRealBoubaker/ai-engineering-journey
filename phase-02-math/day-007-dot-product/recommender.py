import numpy as np

# ============ 1. DOT PRODUCT: by hand vs NumPy ============
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

manual = sum(x * y for x, y in zip(a, b))   # multiply pairs, then add
print("Dot (manual):", manual)              # 32
print("Dot (numpy): ", np.dot(a, b))        # 32
print("Dot (@):     ", a @ b)               # 32  <- @ = dot product shortcut


# ============ 2. COSINE SIMILARITY function ============
def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Return a score from -1 (opposite) to 1 (same direction)."""
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))

print("\nSame direction:", cosine_similarity(np.array([1, 1]), np.array([10, 10])))  # 1.0
print("Perpendicular: ", cosine_similarity(np.array([1, 0]), np.array([0, 1])))     # 0.0
print("Opposite:      ", cosine_similarity(np.array([1, 0]), np.array([-1, 0])))    # -1.0


# ============ 3. MOVIE RECOMMENDER ============
# Each movie = [action, comedy, romance, sci-fi] scores from 0 to 5
movies = {
    "Inception":         np.array([4, 0, 1, 5]),
    "The Matrix":        np.array([5, 0, 0, 5]),
    "Interstellar":      np.array([2, 0, 2, 5]),
    "The Notebook":      np.array([0, 1, 5, 0]),
    "Titanic":           np.array([1, 0, 5, 0]),
    "Superbad":          np.array([0, 5, 1, 0]),
    "John Wick":         np.array([5, 0, 0, 0]),
    "Guardians Galaxy":  np.array([4, 4, 0, 4]),
}

def recommend(liked: str, top_k: int = 3) -> list[tuple[str, float]]:
    """Return the top_k movies most similar to the one the user liked."""
    target = movies[liked]
    scores = []
    for title, vector in movies.items():
        if title != liked:                         # don't recommend the same movie
            scores.append((title, cosine_similarity(target, vector)))
    scores.sort(key=lambda x: x[1], reverse=True)  # highest score first
    return scores[:top_k]                          # [:top_k] = first k items

for liked in ["Inception", "Titanic", "Superbad"]:
    print(f"\n🎬 You liked {liked}. We recommend:")
    for title, score in recommend(liked):
        print(f"   {title:<18} similarity = {score:.2f}")
        # :<18 = left-align the title in 18 characters (makes a clean column)
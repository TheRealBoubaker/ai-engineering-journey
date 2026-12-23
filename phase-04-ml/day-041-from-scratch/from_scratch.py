from collections import Counter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

# ============ DATA: Iris flowers 🌸 (150 flowers, 4 measurements, 3 species) ============
iris = load_iris()
X, y, names = iris.data, iris.target, iris.feature_names
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


# =====================================================================
# 1. kNN FROM SCRATCH — "do like your closest neighbors"
# =====================================================================
class MyKNN:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y                       # kNN just REMEMBERS the data, no real training
        return self

    def predict_one(self, x):
        distances = np.sqrt(((self.X - x) ** 2).sum(axis=1))   # distance to EVERY training flower
        nearest = np.argsort(distances)[: self.k]              # positions of the k closest
        votes = Counter(self.y[nearest])                       # count the classes among them
        return votes.most_common(1)[0][0]                      # the class with the most votes

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])


mine = MyKNN(k=5).fit(X_train, y_train)
skl = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
print("=== kNN ===")
print(f"  My kNN accuracy:      {(mine.predict(X_test) == y_test).mean():.3f}")
print(f"  sklearn kNN accuracy: {skl.score(X_test, y_test):.3f}")


# =====================================================================
# 2. DECISION TREE FROM SCRATCH — "a game of yes/no questions"
# =====================================================================
def gini(y) -> float:
    """How MIXED a group is. 0 = pure (one class only), higher = more mixed."""
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)                     # share of each class
    return 1 - np.sum(p ** 2)


def best_question(X, y):
    """Try EVERY feature and EVERY threshold. Keep the question that makes the purest groups."""
    best = (None, None, gini(y))                    # (feature, threshold, impurity) — start = no split
    for f in range(X.shape[1]):
        values = np.unique(X[:, f])                 # every distinct value, sorted
        for t in (values[:-1] + values[1:]) / 2:    # try the MIDDLE between 2 neighbors (like sklearn)
            left, right = y[X[:, f] <= t], y[X[:, f] > t]
            if len(left) == 0 or len(right) == 0:
                continue
            # weighted impurity of the 2 new groups (bigger group counts more)
            score = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
            if score < best[2]:
                best = (f, t, score)
    return best


class MyTree:
    def __init__(self, max_depth: int = 3):
        self.max_depth = max_depth

    def build(self, X, y, depth):
        f, t, _ = best_question(X, y)
        if depth == self.max_depth or f is None:    # stop: too deep or no useful question
            return {"leaf": Counter(y).most_common(1)[0][0]}   # answer = majority class
        go_left = X[:, f] <= t
        return {                                    # a node = a question + 2 sub-trees
            "feature": f, "threshold": t,
            "left": self.build(X[go_left], y[go_left], depth + 1),     # recursion: the function
            "right": self.build(X[~go_left], y[~go_left], depth + 1),  # calls itself 🔁
        }

    def fit(self, X, y):
        self.root = self.build(X, y, depth=0)
        return self

    def predict_one(self, x, node=None):
        node = node or self.root
        if "leaf" in node:
            return node["leaf"]
        side = "left" if x[node["feature"]] <= node["threshold"] else "right"
        return self.predict_one(x, node[side])      # follow the answers down the tree

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])

    def show(self, node=None, indent=""):
        """Print the tree as readable questions."""
        node = node or self.root
        if "leaf" in node:
            print(f"{indent}→ {iris.target_names[node['leaf']]}")
            return
        print(f"{indent}Is {names[node['feature']]} <= {node['threshold']:.2f}?")
        print(f"{indent}  YES:"); self.show(node["left"], indent + "     ")
        print(f"{indent}  NO:");  self.show(node["right"], indent + "     ")


my_tree = MyTree(max_depth=3).fit(X_train, y_train)
skl_tree = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)
print("\n=== Decision tree ===")
print(f"  My tree accuracy:      {(my_tree.predict(X_test) == y_test).mean():.3f}")
print(f"  sklearn tree accuracy: {skl_tree.score(X_test, y_test):.3f}")
print("\nThe questions MY tree learned:")
my_tree.show()
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

HERE = Path(__file__).parent

# ============ 1. DATA: tumors (benign or malignant), 30 measurements each ============
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)   # DataFrame = keeps the column names
y = data.target                                           # 1 = benign, 0 = malignant
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


# ============ 2. ONE TREE: how deep should it grow? ============
print("=== One decision tree, different depths ===")
print(f"{'depth':>6} {'train acc':>10} {'test acc':>9}")
depths = [1, 2, 3, 5, 10, None]                       # None = no limit (grows until perfect)
tree_test = []
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_train, y_train)
    tr = accuracy_score(y_train, tree.predict(X_train))
    te = accuracy_score(y_test, tree.predict(X_test))
    tree_test.append(te)
    print(f"{str(d):>6} {tr:>10.3f} {te:>9.3f}")
# No limit -> train = 1.000 (memorized) but test lower -> overfitting (Day 25!)


# ============ 3. A RANDOM FOREST: many trees that vote ============
print("\n=== Random forest vs one tree (5-fold cross-validation) ===")
one_tree = DecisionTreeClassifier(random_state=42)
forest = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
# n_estimators = number of trees; n_jobs=-1 = use all CPU cores (faster)
for name, model in [("One tree", one_tree), ("Random forest (200 trees)", forest)]:
    scores = cross_val_score(model, X_train, y_train, cv=5)
    print(f"  {name:<26} {scores.mean():.3f} ± {scores.std():.3f}")

forest.fit(X_train, y_train)
print(f"\nForest TEST accuracy: {accuracy_score(y_test, forest.predict(X_test)):.3f}")


# ============ 4. WHICH FEATURES MATTER? ============
importance = pd.Series(forest.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 5 most important features:")
print(importance.head(5).round(3))


# ============ 5. CHARTS ============
fig = plt.figure(figsize=(20, 11))

# 5a. Draw a small tree (depth 2) to SEE the yes/no questions
ax1 = fig.add_subplot(2, 1, 1)                        # grid of 2 rows x 1 col, position 1 (top)
small = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X_train, y_train)
plot_tree(small, feature_names=X.columns, class_names=["malignant", "benign"],
          filled=True, rounded=True, fontsize=11, ax=ax1)
ax1.set_title("A decision tree = a series of yes/no questions", fontsize=14, fontweight="bold")

# 5b. Test accuracy vs depth
ax2 = fig.add_subplot(2, 2, 3)                        # 2 rows x 2 cols, position 3 (bottom left)
ax2.plot([str(d) for d in depths], tree_test, "o-")
ax2.set_xlabel("max_depth (None = no limit)"); ax2.set_ylabel("test accuracy")
ax2.set_title("One tree: deeper is not always better"); ax2.grid(alpha=0.3)

# 5c. Feature importance (top 10)
ax3 = fig.add_subplot(2, 2, 4)                        # bottom right
top = importance.head(10)[::-1]
ax3.barh(top.index, top.values, color="#55A868")
ax3.set_title("Random forest: top 10 important features"); ax3.set_xlabel("importance")

fig.tight_layout()
fig.savefig(HERE / "trees.png", dpi=100)
print("\nChart saved!")
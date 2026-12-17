from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

HERE = Path(__file__).parent          # the folder of THIS script -> images always saved next to it ✅

# ============ 1. PROBLEM + DATA ============
df = sns.load_dataset("penguins").dropna(subset=["species"])   # the target must exist
X = df.drop(columns="species")        # features = everything except the answer
y = df["species"]                     # target = Adelie / Chinstrap / Gentoo

num_cols = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
cat_cols = ["island", "sex"]
print("Data:", X.shape, "| classes:", y.value_counts().to_dict())


# ============ 2. SPLIT FIRST ============
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ============ 3. PREPROCESSING (different steps for different columns) ============
numeric_steps = Pipeline([
    ("impute", SimpleImputer(strategy="median")),        # fill missing numbers with the median
    ("scale", StandardScaler()),                          # mean 0, std 1
])
categorical_steps = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")), # fill missing text with the mode
    ("onehot", OneHotEncoder(handle_unknown="ignore")),  # text -> 0/1 columns
])
preprocess = ColumnTransformer([
    ("num", numeric_steps, num_cols),                     # (name, steps, which columns)
    ("cat", categorical_steps, cat_cols),
])


# ============ 4. COMPARE 3 MODELS WITH 5-FOLD CROSS-VALIDATION ============
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "k-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

print("\n5-fold cross-validation on the TRAIN set:")
results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])   # preprocessing + model = 1 object
    scores = cross_val_score(pipe, X_train, y_train, cv=5)       # 5 trainings, 5 scores
    results[name] = scores.mean()
    print(f"  {name:<20} accuracy = {scores.mean():.3f} ± {scores.std():.3f}")
    # ± std = how much the score changes between folds (small = stable model)

best_name = max(results, key=results.get)                        # the name with the highest score
print(f"\n🏆 Best model: {best_name}")


# ============ 5. FINAL TEST (only once, at the very end) ============
best = Pipeline([("prep", preprocess), ("model", models[best_name])])
best.fit(X_train, y_train)                                       # fit = impute + encode + scale + train
y_pred = best.predict(X_test)                                    # the SAME steps applied automatically

print(f"Test accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
print(classification_report(y_test, y_pred))                     # detailed scores per class

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
plt.title(f"{best_name} — test set")
plt.savefig(HERE / "confusion_matrix.png", dpi=120, bbox_inches="tight")
print("Confusion matrix saved!")


# ============ 6. PREDICT A NEW PENGUIN ============
new_penguin = pd.DataFrame([{
    "island": "Biscoe", "bill_length_mm": 47.5, "bill_depth_mm": 15.0,
    "flipper_length_mm": 217, "body_mass_g": 5200, "sex": "Male",
}])
proba = best.predict_proba(new_penguin)[0]
print("\n🐧 New penguin prediction:", best.predict(new_penguin)[0])
for cls, p in zip(best.classes_, proba):                         # classes_ = the class names, in order
    print(f"   {cls:<10} {p:.1%}")
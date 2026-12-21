"""STEP 1 — Train the model ONCE and save it to a file."""
from pathlib import Path
from datetime import datetime
import json
import joblib
import sklearn
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

HERE = Path(__file__).parent
MODELS = HERE / "models"
MODELS.mkdir(exist_ok=True)                           # create the models/ folder if needed

NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CAT = ["island", "sex"]

# 1. Data
df = sns.load_dataset("penguins").dropna(subset=["species"])
X, y = df[NUM + CAT], df["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. The full pipeline (Day 24): cleaning + encoding + model in ONE object
pipe = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])),
    ("model", LogisticRegression(max_iter=1000)),
])
pipe.fit(X_train, y_train)
acc = accuracy_score(y_test, pipe.predict(X_test))
print(f"Test accuracy: {acc:.3f}")

# 3. SAVE the trained pipeline to a file 💾
joblib.dump(pipe, MODELS / "penguin_model.joblib")    # dump = write the object to disk

# 4. Save a small "ID card" next to it (what, when, how good)
info = {
    "model": "LogisticRegression pipeline",
    "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "test_accuracy": round(acc, 4),
    "features": NUM + CAT,
    "classes": list(pipe.classes_),
    "sklearn_version": sklearn.__version__,           # the same version is needed to load it later
}
(MODELS / "penguin_model.json").write_text(json.dumps(info, indent=2))
print(f"✅ Saved: {MODELS / 'penguin_model.joblib'}")
print(f"✅ Saved: {MODELS / 'penguin_model.json'}")
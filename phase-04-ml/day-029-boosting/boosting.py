from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor

HERE = Path(__file__).parent

# ============ 1. DATA: California houses (Day 16) ============
data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target                          # price in $100k
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Small validation set taken from TRAIN, to watch the boosting learn (the test set stays hidden)
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.15, random_state=42)


# ============ 2. THREE MODELS ============
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(
        n_estimators=600,        # max number of trees (built one AFTER another)
        learning_rate=0.05,      # how much each new tree corrects (small = careful)
        max_depth=6,             # each tree stays small
        subsample=0.8,           # each tree sees 80% of the rows (randomness, less overfitting)
        colsample_bytree=0.8,    # each tree sees 80% of the features
        eval_metric="rmse",      # error to track while training
        random_state=42, n_jobs=-1,
    ),
}

results = {}
for name, model in models.items():
    start = time.perf_counter()                       # start a stopwatch
    if name == "XGBoost":
        # eval_set = check the error after EVERY tree, on train and on validation
        model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)
    else:
        model.fit(X_tr, y_tr)
    seconds = time.perf_counter() - start            # time spent training
    pred = model.predict(X_test)
    results[name] = {
        "R²": r2_score(y_test, pred),
        "RMSE ($k)": np.sqrt(mean_squared_error(y_test, pred)) * 100,   # x100 -> thousands of $
        "time (s)": seconds,
    }

table = pd.DataFrame(results).T.round(3)              # .T = transpose: one row per model
print(table)


# ============ 3. WATCH BOOSTING LEARN, TREE AFTER TREE ============
history = models["XGBoost"].evals_result()           # errors recorded after each tree
train_curve = history["validation_0"]["rmse"]         # validation_0 = the 1st eval_set (train)
val_curve = history["validation_1"]["rmse"]           # validation_1 = the 2nd one (validation)
best_n = int(np.argmin(val_curve)) + 1                # +1 because counting starts at 0
print(f"\nBest number of trees on validation: {best_n} (val RMSE {min(val_curve):.3f})")


# ============ 4. CHARTS ============
fig, ax = plt.subplots(1, 3, figsize=(19, 5))

colors = ["#BBBBBB", "#8DA0CB", "#4C72B0"]
bars = ax[0].bar(table.index, table["R²"], color=colors)
ax[0].bar_label(bars, fmt="%.3f", padding=3)
ax[0].set_ylim(0, 1); ax[0].set_ylabel("test R²")
ax[0].set_title("Test R²: boosting wins")

ax[1].plot(train_curve, label="train error")
ax[1].plot(val_curve, label="validation error")
ax[1].axvline(best_n, color="green", linestyle="--", label=f"best: {best_n} trees")
ax[1].set_xlabel("number of trees"); ax[1].set_ylabel("RMSE")
ax[1].set_title("Each new tree fixes the previous errors"); ax[1].legend(); ax[1].grid(alpha=0.3)

imp = pd.Series(models["XGBoost"].feature_importances_, index=X.columns).sort_values()
ax[2].barh(imp.index, imp.values, color="#55A868")
ax[2].set_title("XGBoost feature importance")

fig.tight_layout()
fig.savefig(HERE / "boosting.png", dpi=110)
print("Chart saved!")
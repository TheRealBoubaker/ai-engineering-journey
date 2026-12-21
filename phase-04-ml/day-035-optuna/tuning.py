from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
import optuna
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

HERE = Path(__file__).parent
optuna.logging.set_verbosity(optuna.logging.WARNING)       # don't print a line for every trial

# ============ 1. DATA: California houses (Day 16 & 29) ============
X, y = fetch_california_housing(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# ============ 2. BASELINE: XGBoost with default settings ============
default = XGBRegressor(random_state=42, n_jobs=-1)
base_cv = cross_val_score(default, X_train, y_train, cv=3, scoring="r2").mean()
print(f"Default settings      CV R² = {base_cv:.4f}")


# ============ 3. GRID SEARCH: try EVERY combination (Day 26) ============
start = time.perf_counter()
grid = GridSearchCV(
    XGBRegressor(random_state=42, n_jobs=-1),
    {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1], "n_estimators": [200, 400]},   # 3 x 2 x 2 = 12
    cv=3, scoring="r2",
).fit(X_train, y_train)
grid_time = time.perf_counter() - start
print(f"GridSearch (12 combos) CV R² = {grid.best_score_:.4f}   ({grid_time:.0f}s)")


# ============ 4. OPTUNA: a SMART search that learns from previous tries ============
def objective(trial):
    """Optuna calls this many times. Each time it proposes new settings, we return the score."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800),              # a whole number
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),  # log = test small values more
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
    model = XGBRegressor(**params, random_state=42, n_jobs=-1)   # **params = unpack the dict as settings
    return cross_val_score(model, X_train, y_train, cv=3, scoring="r2").mean()


start = time.perf_counter()
study = optuna.create_study(direction="maximize",                          # maximize = higher R² is better
                            sampler=optuna.samplers.TPESampler(seed=42))  # TPE = the "smart" strategy
study.optimize(objective, n_trials=40)                                     # 40 tries
optuna_time = time.perf_counter() - start
print(f"Optuna (40 trials)     CV R² = {study.best_value:.4f}   ({optuna_time:.0f}s)")
print("\nBest settings found by Optuna:")
for k, v in study.best_params.items():
    print(f"   {k:<17} {v:.3f}" if isinstance(v, float) else f"   {k:<17} {v}")


# ============ 5. FINAL TEST with the best settings ============
best = XGBRegressor(**study.best_params, random_state=42, n_jobs=-1).fit(X_train, y_train)
print(f"\nTest R² — default: {r2_score(y_test, default.fit(X_train, y_train).predict(X_test)):.4f}"
      f"  |  Optuna: {r2_score(y_test, best.predict(X_test)):.4f}")


# ============ 6. CHART: how Optuna improves over time ============
scores = [t.value for t in study.trials]                   # score of each trial
best_so_far = np.maximum.accumulate(scores)                # running best: never goes down

fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(range(1, len(scores) + 1), scores, alpha=0.6, label="each trial")
ax.plot(range(1, len(scores) + 1), best_so_far, "r-", linewidth=2, label="best so far")
ax.axhline(base_cv, color="gray", linestyle="--", label="default settings")
ax.axhline(grid.best_score_, color="green", linestyle=":", label="GridSearch best")
ax.set_xlabel("trial number"); ax.set_ylabel("CV R²")
ax.set_title("Optuna learns where the good settings are"); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "tuning.png", dpi=110)
print("Chart saved!")
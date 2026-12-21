from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).parent

# ============ 1. DATA: the Telco churn customers (Day 30) ============
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(URL).drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
y = (df.pop("Churn") == "Yes").astype(int)          # pop = take the column out AND remove it from df
X = pd.get_dummies(df, drop_first=True, dtype=float)  # text -> 0/1 columns (Day 22)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ============ 2. TRAIN XGBOOST ============
model = xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                          subsample=0.8, colsample_bytree=0.8, random_state=42)
model.fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]
print(f"Test ROC-AUC: {roc_auc_score(y_test, proba):.3f}")


# ============ 3. SHAP VALUES (built into XGBoost, no extra library) ============
# For EVERY customer and EVERY feature: how much did this feature push the prediction?
#   positive  -> pushes toward "will LEAVE"   (red)
#   negative  -> pushes toward "will STAY"    (green)
contrib = model.get_booster().predict(xgb.DMatrix(X_test), pred_contribs=True)
shap = pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X_test.index)  # last column = base value
base = contrib[0, -1]                                # the starting point before any feature pushes
print(f"SHAP table: {shap.shape[0]} customers x {shap.shape[1]} features")


# ============ 4. CHARTS ============
fig, ax = plt.subplots(1, 3, figsize=(22, 6.5))

# 4a. GLOBAL: which features matter most overall? (average size of the push)
importance = shap.abs().mean().sort_values().tail(12)
ax[0].barh(importance.index, importance.values, color="#4C72B0")
ax[0].set_title("Most important features overall\n(average push, all customers)")

# 4b. DIRECTION: for the top 6 features, does a HIGH value push toward leaving or staying?
top6 = shap.abs().mean().sort_values(ascending=False).head(6).index
for row, feature in enumerate(top6[::-1]):
    values = X_test[feature]
    color = (values - values.min()) / (values.max() - values.min() + 1e-9)   # 0 = low value, 1 = high
    jitter = np.random.default_rng(0).uniform(-0.25, 0.25, len(values))    # spread dots vertically
    ax[1].scatter(shap[feature], row + jitter, c=color, cmap="coolwarm", s=6)
ax[1].set_yticks(range(len(top6)), top6[::-1])
ax[1].axvline(0, color="black", linewidth=0.8)
ax[1].set_xlabel("← pushes to STAY        push        pushes to LEAVE →")
ax[1].set_title("Direction of the push\n(red dot = high value, blue dot = low value)")

# 4c. ONE CUSTOMER: why does the model think THIS person will leave?
who = int(np.argmax(proba))                          # the customer with the highest churn risk
one = shap.iloc[who]
top = one.reindex(one.abs().sort_values(ascending=False).index).head(8)[::-1]
ax[2].barh(top.index, top.values, color=["#C44E52" if v > 0 else "#55A868" for v in top.values])
ax[2].axvline(0, color="black", linewidth=0.8)
ax[2].set_title(f"Why THIS customer? (churn risk {proba[who]:.0%})\nred = pushes to leave, green = to stay")

fig.tight_layout()
fig.savefig(HERE / "shap.png", dpi=110)

print(f"\nCustomer with the highest risk ({proba[who]:.0%}):")
print(X_test.iloc[who][["tenure", "MonthlyCharges", "TotalCharges"]].to_string())
print("\nTop reasons (positive = pushes to leave):")
print(top[::-1].round(3).to_string())
print("\nChart saved!")
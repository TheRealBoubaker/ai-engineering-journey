from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score)

HERE = Path(__file__).parent

# ============ 1. IMBALANCED DATA: 5,000 "transactions", only ~3% fraud ============
X, y = make_classification(          # make_classification = sklearn's fake-data generator
    n_samples=5000, n_features=10, n_informative=5,
    weights=[0.97],                  # 97% class 0 (normal), 3% class 1 (fraud)
    class_sep=1.5, random_state=42,  # class_sep = how easy the classes are to separate
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"Fraud in test set: {y_test.sum()} of {len(y_test)} ({y_test.mean():.1%})")


def report(name: str, y_true, y_pred) -> None:
    """Print the 4 main metrics + the confusion matrix numbers."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"\n=== {name} ===")
    print(f"  accuracy  = {accuracy_score(y_true, y_pred):.3f}")
    print(f"  precision = {precision_score(y_true, y_pred, zero_division=0):.3f}   (of the YES, how many right)")
    print(f"  recall    = {recall_score(y_true, y_pred):.3f}   (of the real frauds, how many caught)")
    print(f"  F1        = {f1_score(y_true, y_pred):.3f}")
    print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    # zero_division=0: if the model never says YES, precision = 0 instead of an error


# ============ 2. THE ACCURACY TRAP ============
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)   # ALWAYS says "not fraud"
report("Dummy model (always 'not fraud')", y_test, dummy.predict(X_test))


# ============ 3. A REAL MODEL ============
model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
proba = model.predict_proba(X_test)[:, 1]          # [:, 1] = probability of class 1 (fraud)
report("Logistic regression (threshold 0.5)", y_test, (proba >= 0.5).astype(int))


# ============ 4. CHANGING THE THRESHOLD ============
print("\n=== Effect of the threshold ===")
print(f"{'threshold':>9} {'precision':>10} {'recall':>8} {'F1':>6} {'frauds caught':>14} {'false alarms':>13}")
for t in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    pred = (proba >= t).astype(int)                # YES if probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(f"{t:>9} {precision_score(y_test, pred, zero_division=0):>10.2f} "
          f"{recall_score(y_test, pred):>8.2f} {f1_score(y_test, pred):>6.2f} "
          f"{tp:>8}/{tp + fn:<5} {fp:>13}")


# ============ 5. CHARTS ============
fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# 5a. ROC curve: every threshold at once
fpr, tpr, _ = roc_curve(y_test, proba)             # _ = we don't need the thresholds here
auc = roc_auc_score(y_test, proba)
ax[0].plot(fpr, tpr, linewidth=2, label=f"Logistic regression (AUC = {auc:.2f})")
ax[0].plot([0, 1], [0, 1], "k--", label="random guessing (AUC = 0.5)")
ax[0].set_xlabel("False positive rate (false alarms)")
ax[0].set_ylabel("True positive rate (recall)")
ax[0].set_title("ROC curve"); ax[0].legend(); ax[0].grid(alpha=0.3)

# 5b. Precision-recall curve: better for very imbalanced data
prec, rec, thresholds = precision_recall_curve(y_test, proba)
ap = average_precision_score(y_test, proba)        # AP = area under the precision-recall curve
ax[1].plot(rec, prec, linewidth=2, color="#C44E52", label=f"Logistic regression (AP = {ap:.2f})")
ax[1].axhline(y_test.mean(), color="black", linestyle="--", label=f"random guessing ({y_test.mean():.2f})")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[1].set_title("Precision-recall curve"); ax[1].legend(); ax[1].grid(alpha=0.3)

# 5c. Precision and recall vs threshold: the trade-off
ax[2].plot(thresholds, prec[:-1], label="precision")      # [:-1]: prec has one value more than thresholds
ax[2].plot(thresholds, rec[:-1], label="recall")
ax[2].axvline(0.5, color="gray", linestyle=":", label="default threshold 0.5")
ax[2].set_xlabel("Threshold"); ax[2].set_ylabel("Score")
ax[2].set_title("Lower threshold → recall ↑ precision ↓"); ax[2].legend(); ax[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(HERE / "metrics.png", dpi=110)
print(f"\nROC AUC = {auc:.3f} | Average precision = {ap:.3f}")
print("Chart saved!")
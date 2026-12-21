from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.decomposition import PCA

HERE = Path(__file__).parent
rng = np.random.default_rng(42)

# ============ 1. FAKE SERVER TRAFFIC: one row = one minute ============
def traffic(n, req, ips, fails, kind):
    """Generate n minutes of traffic with given averages."""
    r = rng.normal(req, req * 0.12, n).clip(1)               # requests per minute (clip = never below 1)
    return pd.DataFrame({
        "requests": r,
        "data_kb": r * rng.normal(5, 0.5, n),                 # data sent ~ 5 KB per request
        "failed_logins": rng.poisson(fails, n),               # poisson = random counts around 'fails'
        "unique_ips": rng.normal(ips, ips * 0.15, n).clip(1), # how many different visitors
        "kind": kind,                                         # the hidden truth (models won't see it)
    })

df = pd.concat([
    traffic(2000, req=200, ips=50, fails=2, kind="normal"),
    traffic(15, req=210, ips=4, fails=45, kind="brute force"),    # 🔑 few IPs, tons of failed logins
    traffic(15, req=950, ips=420, fails=2, kind="DDoS"),          # 🌊 huge flood from many IPs
    traffic(15, req=275, ips=30, fails=6, kind="sneaky bot"),     # 🤖 each value only a BIT unusual
], ignore_index=True)
df["is_attack"] = (df["kind"] != "normal").astype(int)            # 1 = attack (for checking only)
features = ["requests", "data_kb", "failed_logins", "unique_ips"]
print(df["kind"].value_counts(), "\n")


def check(name: str, flagged: np.ndarray) -> None:
    """Compare the flagged minutes with the hidden truth."""
    p = precision_score(df["is_attack"], flagged)
    r = recall_score(df["is_attack"], flagged)
    caught = df[flagged == 1]["kind"].value_counts()
    print(f"=== {name} ===  flagged {flagged.sum()} minutes | precision {p:.2f} | recall {r:.2f}")
    for kind in ["brute force", "DDoS", "sneaky bot"]:
        print(f"   {kind:<12} caught {caught.get(kind, 0)}/15")   # .get(key, 0) = 0 if missing
    print()


# ============ 2. METHOD 1: Z-SCORE, one feature at a time ============
z = (df[features] - df[features].mean()) / df[features].std()     # how many std from the average
z_flag = (z.abs() > 3).any(axis=1).astype(int).to_numpy()         # anomaly if ANY feature has |z| > 3
check("Z-score (|z| > 3)", z_flag)


# ============ 3. METHOD 2: ISOLATION FOREST, all features together ============
X = StandardScaler().fit_transform(df[features])
iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=42).fit(X)
# contamination=0.03 = we expect about 3% anomalies
iso_flag = (iso.predict(X) == -1).astype(int)                     # predict: -1 = anomaly, 1 = normal
df["anomaly_score"] = -iso.score_samples(X)                       # higher = more weird
check("Isolation Forest", iso_flag)

print("Top 5 weirdest minutes:")
print(df.sort_values("anomaly_score", ascending=False)[features + ["kind"]].head(5).round(0))


# ============ 4. CHARTS ============
X_2d = PCA(n_components=2).fit_transform(X)                       # 4 features -> 2D to draw
fig, ax = plt.subplots(1, 3, figsize=(20, 5))

colors = {"normal": "#BBBBBB", "brute force": "#C44E52", "DDoS": "#4C72B0", "sneaky bot": "#DD8452"}
for kind, c in colors.items():
    m = df["kind"] == kind
    ax[0].scatter(X_2d[m, 0], X_2d[m, 1], s=12 if kind == "normal" else 45, c=c, label=kind)
ax[0].set_title("The truth (hidden from the models)"); ax[0].legend()

sc = ax[1].scatter(X_2d[:, 0], X_2d[:, 1], c=df["anomaly_score"], cmap="Reds", s=12)
fig.colorbar(sc, ax=ax[1], label="anomaly score")                 # colorbar = the color legend
ax[1].set_title("Isolation Forest: anomaly score")

ax[2].hist(df.loc[df["is_attack"] == 0, "anomaly_score"], bins=50, alpha=0.6, label="normal minutes")
ax[2].hist(df.loc[df["is_attack"] == 1, "anomaly_score"], bins=20, alpha=0.7, label="attacks", color="#C44E52")
ax[2].set_title("Attacks get higher scores"); ax[2].set_xlabel("anomaly score"); ax[2].legend()

for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "anomaly.png", dpi=110)
print("\nChart saved!")
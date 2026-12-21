from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

HERE = Path(__file__).parent
rng = np.random.default_rng(42)

# ============ 1. DATA: 3 years of daily sales for a shop ============
dates = pd.date_range("2024-01-01", "2026-12-31", freq="D")      # one row per day
t = np.arange(len(dates))
sales = (
    200 + 0.15 * t                                               # TREND: the shop slowly grows
    + 40 * np.sin(2 * np.pi * t / 365.25)                        # YEARLY season: more in summer
    + np.where(dates.dayofweek >= 5, 60, 0)                      # WEEKLY season: weekends are busier
    + rng.normal(0, 15, len(dates))                              # NOISE: random daily ups and downs
)
df = pd.DataFrame({"sales": sales}, index=dates)                 # the DATE is the index
print(df.head(), "\n")


# ============ 2. FEATURES: what can we know BEFORE the day starts? ============
df["day_of_week"] = df.index.dayofweek                           # 0 = Monday ... 6 = Sunday
df["month"] = df.index.month
df["lag_1"] = df["sales"].shift(1)                               # yesterday's sales
df["lag_7"] = df["sales"].shift(7)                               # same day last week
df["rolling_7"] = df["sales"].shift(1).rolling(7).mean()         # average of the last 7 days
# shift(1) BEFORE rolling = only use the past (never today's own sales = no leakage)
df = df.dropna()                                                 # the first 7 days have no history


# ============ 3. TIME SPLIT: train on the past, test on the future (NO shuffle!) ============
test_days = 90
train, test = df.iloc[:-test_days], df.iloc[-test_days:]         # last 90 days = the "future"
features = ["day_of_week", "month", "lag_1", "lag_7", "rolling_7"]
print(f"Train: {train.index[0].date()} -> {train.index[-1].date()}")
print(f"Test:  {test.index[0].date()} -> {test.index[-1].date()}\n")


# ============ 4. BASELINES: simple rules to beat ============
naive = test["lag_1"]                                            # "tomorrow = today"
seasonal_naive = test["lag_7"]                                   # "same as last week"

# ============ 5. ML MODEL ============
model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, random_state=42)
model.fit(train[features], train["sales"])
pred = model.predict(test[features])

results = {
    "Naive (= yesterday)": mean_absolute_error(test["sales"], naive),
    "Seasonal naive (= last week)": mean_absolute_error(test["sales"], seasonal_naive),
    "XGBoost": mean_absolute_error(test["sales"], pred),
}
print("Average error per day (MAE, in sales):")
for name, mae in results.items():
    print(f"   {name:<30} {mae:6.1f}")


# ============ 6. CHARTS ============
fig, ax = plt.subplots(2, 1, figsize=(16, 9))

ax[0].plot(df.index, df["sales"], linewidth=0.6, alpha=0.6, label="daily sales")
ax[0].plot(df.index, df["sales"].rolling(30).mean(), "r-", linewidth=2, label="30-day average (trend + season)")
ax[0].axvspan(test.index[0], test.index[-1], color="orange", alpha=0.15, label="test period (the future)")
ax[0].set_title("3 years of sales: trend ↗, summer peaks, weekend spikes"); ax[0].legend()

ax[1].plot(test.index, test["sales"], "k-", linewidth=1.5, label="real sales")
ax[1].plot(test.index, seasonal_naive, "--", color="gray", label=f"last week (MAE {results['Seasonal naive (= last week)']:.0f})")
ax[1].plot(test.index, pred, "-", color="#C44E52", linewidth=1.5, label=f"XGBoost (MAE {results['XGBoost']:.0f})")
ax[1].set_title("Last 90 days: prediction vs reality"); ax[1].legend()

for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(HERE / "forecast.png", dpi=110)
print("\nChart saved!")
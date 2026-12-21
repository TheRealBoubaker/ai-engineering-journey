"""STEP 2 — Load the saved model and use it. NO training here!"""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd

HERE = Path(__file__).parent
MODEL_PATH = HERE / "models" / "penguin_model.joblib"

# 1. Read the penguin's measurements from the terminal (argparse, Day 4)
parser = argparse.ArgumentParser(description="Predict a penguin's species")
parser.add_argument("--island", default="Biscoe", choices=["Biscoe", "Dream", "Torgersen"])
parser.add_argument("--bill_length", type=float, default=45.0)
parser.add_argument("--bill_depth", type=float, default=15.0)
parser.add_argument("--flipper", type=float, default=215)
parser.add_argument("--mass", type=float, default=5000)
parser.add_argument("--sex", default="Male", choices=["Male", "Female"])
args = parser.parse_args()

# 2. LOAD the model from the file (takes milliseconds, no training)
model = joblib.load(MODEL_PATH)
info = json.loads((HERE / "models" / "penguin_model.json").read_text())
print(f"Loaded model trained on {info['trained_on']} (test accuracy {info['test_accuracy']:.0%})\n")

# 3. Build a one-row table with the SAME column names as in training
penguin = pd.DataFrame([{
    "bill_length_mm": args.bill_length, "bill_depth_mm": args.bill_depth,
    "flipper_length_mm": args.flipper, "body_mass_g": args.mass,
    "island": args.island, "sex": args.sex,
}])

# 4. Predict
species = model.predict(penguin)[0]
print(f"🐧 Prediction: {species}")
for cls, p in zip(model.classes_, model.predict_proba(penguin)[0]):
    print(f"   {cls:<10} {p:6.1%}  {'█' * int(p * 30)}")
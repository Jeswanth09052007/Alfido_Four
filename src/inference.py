from pathlib import Path
import sys, joblib, numpy as np, pandas as pd
from preprocessing import add_features

ROOT = Path(__file__).resolve().parents[1]
input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sample_house_input.csv"
model = joblib.load(ROOT / "models" / "best_capstone_model.joblib")
raw = pd.read_csv(input_path)
X = add_features(raw)
preds = np.expm1(model.predict(X))
for i, price in enumerate(preds, 1):
    print(f"House {i}: predicted price = ${price:,.2f}")

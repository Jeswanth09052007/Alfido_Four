from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from preprocessing import add_features

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "house_prices.csv")
df = df[df["price"] > 0].copy()
y = np.log1p(df["price"])
X = add_features(df)
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)]), cat_cols),
])
models = {
    "Ridge Regression": Ridge(alpha=2.0),
    "Random Forest": RandomForestRegressor(n_estimators=80, random_state=42, min_samples_leaf=2, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=42, learning_rate=0.055, max_depth=3),
}
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
rows=[]; best_pipe=None; best_rmse=float("inf")
for name, model in models.items():
    pipe=Pipeline([("preprocessor", pre), ("model", model)])
    pipe.fit(X_train, y_train)
    pred=np.expm1(pipe.predict(X_test)); actual=np.expm1(y_test)
    rmse=np.sqrt(mean_squared_error(actual, pred))
    rows.append({"model":name, "RMSE":rmse, "MAE":mean_absolute_error(actual,pred), "R2":r2_score(actual,pred)})
    if rmse < best_rmse: best_rmse, best_pipe = rmse, pipe
pd.DataFrame(rows).sort_values("RMSE").to_csv(ROOT / "reports" / "model_comparison.csv", index=False)
joblib.dump(best_pipe, ROOT / "models" / "best_capstone_model.joblib")
print(pd.DataFrame(rows).sort_values("RMSE"))

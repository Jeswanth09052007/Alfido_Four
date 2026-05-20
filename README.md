# Capstone - House Price Intelligence ML Pipeline

## Goal
Build an end-to-end machine learning pipeline that predicts house prices and translates the model output into business insights for pricing strategy.

## Dataset
The project uses the uploaded house sales dataset with 4,600 rows and 20 original columns. The target column is `price`.

## Approach
1. Cleaned invalid target rows and handled missing values with median/mode imputation.
2. Created features: log square-footage features, house age, renovation flag, room score, sqft per bedroom, and sale date parts.
3. Encoded categorical variables and scaled numeric variables using a reusable sklearn pipeline.
4. Compared Ridge Regression, Random Forest, and Gradient Boosting.
5. Selected the model with the lowest RMSE and generated residual/business insight plots.

## Best Model
Best selected model: **Ridge Regression**

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| Ridge Regression | 189,125.22 | 88,281.87 | 0.7596 |
| Random Forest | 224,980.52 | 112,582.41 | 0.6598 |
| Gradient Boosting | 235,539.55 | 122,780.94 | 0.6271 |

## How to Run
```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
python src/train_model.py
python src/inference.py data/sample_house_input.csv
```

## Prediction Example
```python
import joblib, numpy as np, pandas as pd
from src.preprocessing import add_features

model = joblib.load("models/best_capstone_model.joblib")
raw = pd.read_csv("data/sample_house_input.csv")
X = add_features(raw)
predicted_price = np.expm1(model.predict(X))
print(predicted_price)
```

## Business Action Items
- Use predicted price as a pricing reference before listing.
- Review high-residual properties manually because they may be luxury/outlier homes.
- Prioritize square-footage, location, renovation, and age-related features during valuation.
- Retrain regularly when new sales data is added.

## Submission Links to Add
- GitHub repository link: `<paste link>`
- Notebook link: `<paste link>`
- PPT/PDF summary link: `<paste link>`

# house_price_model.py
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

RANDOM_STATE = 42

# --- Configuration: chosen features ---
FEATURES = [
    "LotArea", "OverallQual", "OverallCond", "YearBuilt",
    "TotalBsmtSF", "GrLivArea", "FullBath", "BedroomAbvGr", "KitchenAbvGr",
    "TotRmsAbvGrd", "GarageCars", "GarageArea"
]
TARGET = "SalePrice"

# --- Load data ---
df = pd.read_csv("train.csv")
print("Loaded train.csv, shape:", df.shape)

# Keep only chosen features + target (drop rows where target missing)
data = df[FEATURES + [TARGET]].copy()

# Quick info about missing values in chosen features
print("\nMissing values in chosen features:")
print(data.isnull().sum())

# Split X and y
X = data[FEATURES]
y = data[TARGET]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)

# Build pipeline: median imputation + random forest
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
])

print("\nTraining model (this may take a little while)...")
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nEvaluation on test set:")
print(f"R² score: {r2:.4f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# Cross-validated score (quick)
cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="r2", n_jobs=-1)
print(f"\nCross-validated R² (5-fold): mean={cv_scores.mean():.4f}, std={cv_scores.std():.4f}")

# Save pipeline and metadata
joblib.dump(pipeline, "house_price_pipeline.pkl")
joblib.dump(FEATURES, "model_features.pkl")

# Save median values from train (useful for default UI values)
# compute medians after fit? we'll compute from X_train (raw)
medians = X_train.median().to_dict()
joblib.dump(medians, "model_medians.pkl")

# Feature importances (from the fitted RandomForest)
importances = pipeline.named_steps['model'].feature_importances_
feat_imp = sorted(list(zip(FEATURES, importances)), key=lambda x: x[1], reverse=True)
print("\nFeature importances (sorted):")
for f, imp in feat_imp:
    print(f"{f}: {imp:.4f}")

# Save feature importances to a text file
with open("feature_importances.txt", "w") as fh:
    fh.write("feature,importance\n")
    for f, imp in feat_imp:
        fh.write(f"{f},{imp}\n")

print("\nSaved: house_price_pipeline.pkl, model_features.pkl, model_medians.pkl, feature_importances.txt")
print("✅ Training & saving complete.")

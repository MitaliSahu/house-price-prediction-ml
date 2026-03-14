# eda.py
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams.update({"figure.max_open_warning": 0})

# Load data
df = pd.read_csv("train.csv")

# Make output folder for plots
os.makedirs("plots", exist_ok=True)

print("Dataset shape:", df.shape)
print("\nColumns:\n", df.columns.tolist()[:40])
print("\nFirst 5 rows:")
print(df.head())

# Missing values summary
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nMissing values (top 20):")
print(missing.head(20))

# Basic stats for numeric columns
print("\nNumeric summary:")
print(df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']])

# Price distribution
plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'], kde=True)
plt.title("SalePrice distribution")
plt.xlabel("SalePrice")
plt.savefig("plots/price_distribution.png", bbox_inches='tight')
plt.close()

# Log Price distribution (often useful)
plt.figure(figsize=(8,5))
sns.histplot(df['SalePrice'].apply(lambda x: np.log1p(x)), kde=True)
plt.title("Log(SalePrice + 1) distribution")
plt.savefig("plots/log_price_distribution.png", bbox_inches='tight')
plt.close()

# Select a few numeric features to inspect correlation
selected = ["SalePrice", "LotArea", "OverallQual", "YearBuilt",
            "TotalBsmtSF", "GrLivArea", "FullBath", "BedroomAbvGr", "GarageCars", "GarageArea"]
numeric = df[selected].copy()

# Correlation heatmap for these features
plt.figure(figsize=(10,8))
corr = numeric.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation (selected features)")
plt.savefig("plots/correlation_selected.png", bbox_inches='tight')
plt.close()

print("\nTop correlations with SalePrice:")
print(corr['SalePrice'].sort_values(ascending=False).head(10))

print("\nEDA done. Plots saved in the 'plots/' folder.")

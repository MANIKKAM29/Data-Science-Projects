import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


# ==============================
# 1. Load Dataset
# ==============================
print("Loading dataset...")
df = pd.read_csv("data/housing.csv")

print("\nFirst 5 rows:")
print(df.head())


# ==============================
# 2. Data Info
# ==============================
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


# ==============================
# 3. Handle Missing Values
# ==============================
print("\nMissing Values Before:")
print(df.isnull().sum())

df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].mean())

print("\nMissing Values After:")
print(df.isnull().sum())


# ==============================
# 4. Feature Engineering
# ==============================
print("\nEncoding categorical column...")
df = pd.get_dummies(df, columns=["ocean_proximity"])


# ==============================
# 5. Correlation Analysis
# ==============================
corr_matrix = df.corr(numeric_only=True)

print("\nCorrelation with target:")
print(corr_matrix["median_house_value"].sort_values(ascending=False))


# ==============================
# 6. Prepare Data
# ==============================
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nData split completed.")


# ==============================
# 7. Train Models
# ==============================

# Linear Regression
print("\nTraining Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
print("Linear Regression RMSE:", lr_rmse)


# Decision Tree
print("\nTraining Decision Tree...")
dt_model = DecisionTreeRegressor()
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
dt_rmse = np.sqrt(mean_squared_error(y_test, dt_pred))
print("Decision Tree RMSE:", dt_rmse)


# Random Forest
print("\nTraining Random Forest...")
rf_model = RandomForestRegressor()
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
print("Random Forest RMSE:", rf_rmse)


# ==============================
# 8. Save Best Model
# ==============================
print("\nSaving best model (Random Forest)...")
joblib.dump(rf_model, "models/house_price_model.pkl")

print("Model saved successfully!")


# ==============================
# 9. Final Output
# ==============================
print("\n===== FINAL RESULTS =====")
print(f"Linear Regression RMSE: {lr_rmse}")
print(f"Decision Tree RMSE: {dt_rmse}")
print(f"Random Forest RMSE: {rf_rmse}")
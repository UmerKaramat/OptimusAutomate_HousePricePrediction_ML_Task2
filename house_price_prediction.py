# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("kc_house_data.csv")

# =====================================================
# Exploratory Data Analysis (EDA)
# =====================================================

print("=" * 50)
print("HOUSE PRICE DATASET")
print("=" * 50)

print("\nFirst Five Records:")
print(df.head())

print(f"\nDataset Shape: {df.shape}")

print("\nDataset Columns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

# =====================================================
# Handle Missing Values
# =====================================================

df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].median())
df["bathrooms"] = df["bathrooms"].fillna(df["bathrooms"].median())
df["floors"] = df["floors"].fillna(df["floors"].mode()[0])

# =====================================================
# Handle Outliers using IQR Method
# =====================================================

Q1 = df["price"].quantile(0.25)
Q3 = df["price"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

# Remove outliers
df = df[(df["price"] >= lower_bound) &(df["price"] <= upper_bound)]

print(f"\nDataset Shape After Removing Outliers: {df.shape}")

# =====================================================
# Encode Categorical Features
# =====================================================

encoder = LabelEncoder()

df["zipcode"] = encoder.fit_transform(df["zipcode"])

# =====================================================
# Feature Selection
# =====================================================

X = df.drop(columns=["id","date","price"])

y = df["price"]

# =====================================================
# Split Dataset
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# Feature Scaling
# =====================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================================================
# Train Linear Regression Model
# =====================================================

model = LinearRegression()

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# =====================================================
# Evaluate Model
# =====================================================

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"Mean Absolute Error (MAE)      : {mae:.2f}")
print(f"Mean Squared Error (MSE)       : {mse:.2f}")
print(f"Root Mean Squared Error (RMSE) : {rmse:.2f}")
print(f"R² Score                       : {r2:.4f}")

# =====================================================
# Visualization 1
# Actual vs Predicted House Prices
# =====================================================

plt.figure(figsize=(6, 5))

plt.scatter(
    y_test,
    predictions,
    alpha=0.6
)

# Ideal prediction line
minimum = min(y_test.min(), predictions.min())
maximum = max(y_test.max(), predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.tight_layout()
plt.show()

# =====================================================
# Visualization 2
# House Price Distribution
# =====================================================

plt.figure(figsize=(6, 5))

plt.hist(df["price"],bins=30)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")

plt.tight_layout()
plt.show()
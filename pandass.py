import pandas as pd
import numpy as np

# 1. Load data
df = pd.read_csv("housing.csv")

# 2. Fill 207 missing values in total_bedrooms with the median (not mean, to avoid outlier skew)
median_bedrooms = df["total_bedrooms"].median()
df["total_bedrooms"] = df["total_bedrooms"].fillna(median_bedrooms)

# 3. Feature engineering (create smarter ratios than raw totals)
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

# 4. One-Hot Encode the text column (ocean_proximity) into 0/1 columns
df = pd.get_dummies(df, columns=["ocean_proximity"], dtype=float)

# 5. Split into features (X) and target (y)
y_df = df["median_house_value"]
X_df = df.drop(columns=["median_house_value"])

# 6. Verify ZERO missing values and all numeric columns
print("Remaining NaNs:", df.isna().sum().sum())
print("Final X columns:", list(X_df.columns))

# 7. Convert Pandas DataFrames to pure NumPy arrays
X = X_df.to_numpy(dtype=float)
y = y_df.to_numpy(dtype=float).reshape(-1, 1)

print("X shape:", X.shape)
print("y shape:", y.shape)

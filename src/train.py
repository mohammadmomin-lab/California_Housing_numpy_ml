import numpy as np
import pandas as pd

# 1. Load & preprocess with Pandas (exact pipeline from pandass.py)
df = pd.read_csv("housing.csv")
df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

df = pd.get_dummies(df, columns=["ocean_proximity"], dtype=float)

X = df.drop(columns=["median_house_value"]).to_numpy(dtype=float)
y = df["median_house_value"].to_numpy(dtype=float).reshape(-1, 1)

# 2. Shuffle & Train/Test Split (80% train, 20% test) in pure NumPy
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(0.8 * len(X))

train_idx, test_idx = indices[:split], indices[split:]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

# 3. Standardize features (Z-score scaling): (X - mean) / std
# IMPORTANT: Compute mean & std ONLY on training data to prevent data leakage
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1.0  # safety guard against dividing by zero

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# 4. Reusable Linear Regression Engine from Scratch
class LinearRegressionNumPy:
    def __init__(self, learning_rate=0.05, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.w = None
        self.b = 0.0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros((n_features, 1))
        self.b = 0.0

        for epoch in range(self.epochs):
            y_pred = X @ self.w + self.b
            error = y_pred - y
            loss = np.mean(error ** 2)

            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if epoch % 200 == 0:
                print(f"Epoch {epoch:4d} | Train MSE: {loss:,.2f} | Train RMSE: ${np.sqrt(loss):,.2f}")

    def predict(self, X):
        return X @ self.w + self.b

# 5. Train the model
model = LinearRegressionNumPy(learning_rate=0.05, epochs=1000)
model.fit(X_train, y_train)

# 6. Evaluate on unseen Test Data
y_pred_test = model.predict(X_test)
test_mse = np.mean((y_pred_test - y_test) ** 2)
test_rmse = np.sqrt(test_mse)

# R² score: 1 - (sum of squared errors / total variance)
ss_res = np.sum((y_test - y_pred_test) ** 2)
ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - (ss_res / ss_tot)

print("\n--- Test Set Evaluation ---")
print(f"Test RMSE : ${test_rmse:,.2f}")
print(f"Test R²   : {r2:.4f}")

print("\n--- Sample Predictions vs Actual ---")
for i in range(5):
    print(f"Predicted: ${y_pred_test[i, 0]:,.0f}  |  Actual: ${y_test[i, 0]:,.0f}")

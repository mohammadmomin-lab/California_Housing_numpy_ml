# California Housing Price Prediction (From Scratch in NumPy & Pandas)

An end-to-end machine learning project that predicts California housing prices using a **pure NumPy Linear Regression engine** (vectorized matrix multiplication, MSE loss, and gradient descent) paired with a **Pandas data preprocessing pipeline**. No scikit-learn or high-level ML frameworks are used.

## Features
- **Data Cleaning (Pandas):** Handles 207 missing values in `total_bedrooms` via median imputation.
- **Feature Engineering:** Creates domain-specific ratios (`rooms_per_household`, `bedrooms_per_room`, `population_per_household`) and one-hot encodes `ocean_proximity`.
- **Leak-Free Preprocessing (NumPy):** Random 80/20 train/test split with Z-score standardization fitted strictly on the training set.
- **From-Scratch ML Engine:** Reusable `LinearRegressionNumPy` class implementing forward propagation (`X @ w + b`), MSE loss, and vectorized gradients (`X.T @ error`).

## Results (Unseen Test Set)
- **Test RMSE:** `$70,864.59`
- **Test R² Score:** `0.6269`

## How to Run
```bash
git clone [https://github.com/mohammadmomin-lab/California_Housing_numpy_ml.git](https://github.com/mohammadmomin-lab/California_Housing_numpy_ml.git)
cd California_Housing_numpy_ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 train.py

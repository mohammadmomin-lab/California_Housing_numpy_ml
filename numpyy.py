import numpy as np

X = np.array([
    [3, 10],
    [4, 5],
    [2, 20],
    [5, 2],
    [3, 15]
], dtype=float)

y = np.array([[240.], [280.], [175.], [350.], [210.]])

n_samples = X.shape[0]
w = np.zeros((2, 1))
b = 0.0
learning_rate = 0.005

for epoch in range(2000):
    # 1. Predict
    y_pred = X @ w + b
    
    # 2. Measure error & loss
    error = y_pred - y
    loss = np.mean(error ** 2)
    
    # 3. Calculate gradients (which way to nudge w and b)
    dw = (2 / n_samples) * (X.T @ error)
    db = (2 / n_samples) * np.sum(error)
    
    # 4. Update weights and bias
    w -= learning_rate * dw
    b -= learning_rate * db
    
    if epoch % 400 == 0:
        print(f"Epoch {epoch:4d} | Loss: {loss:.4f}")

print("\nFinal w:\n", w)
print("Final b:", b)
print("Final predictions:\n", X @ w + b)

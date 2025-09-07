import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Data
data = load_breast_cancer()
x, y = data.data, data.target
scaler = StandardScaler()
x = scaler.fit_transform(x)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.4)
print(f"Full dataset shape: {x.shape}\n"
      f"x_train shape: {x_train.shape}\n"
      f"y_train shape: {y_train.shape}\n"
      f"x_test shape: {x_test.shape}\n"
      f"y_test shape: {y_test.shape}")

def lossf(m, y_t, y_pred):
    J = -(1 / m) * (y_t.T @ np.log(y_pred) + (1 - y_t).T @ np.log(1 - y_pred))
    return J

def sigmoid(w, theta):
    z = theta @ w
    z = np.clip(z, -500, 500)
    sig = 1 / (1 + np.exp(-z))
    return np.clip(sig, 1e-15, 1 - 1e-15)

def train(x_t, y_t, max_itr, l_r):
    m = x_t.shape[0]
    b = np.ones((m, 1))
    theta = np.hstack((b, x_t))
    y_t = y_t.reshape(-1, 1)
    w = np.ones((x_t.shape[1] + 1, 1))
    J = float('inf')
    for itr in range(max_itr):
        y_pred = sigmoid(w, theta)
        J_new = lossf(m, y_t, y_pred).item()
        if abs(J - J_new) < 1e-6:
            break
        J = J_new
        gradient = (1 / m) * theta.T @ (y_pred - y_t)
        w -= l_r * gradient
    return w

def test(x_t, y_t, w, l_r=0.01):
    m = x_t.shape[0]
    b = np.ones((m, 1))
    theta = np.hstack((b, x_t))
    y_t = y_t.reshape(-1, 1)
    y_t_pred = sigmoid(w, theta)
    j = lossf(m, y_t, y_t_pred)
    print(f'J = {j}')

    y_pred_label = (y_t_pred >= 0.5).astype(int)

    correct = (y_pred_label == y_t).sum()
    acc = correct / m
    print(f'acc = {acc:.4f}')

def plot_results(x_t, y_t, w):
    m = x_t.shape[0]
    b = np.ones((m, 1))
    theta = np.hstack((b, x_t))
    y_t = y_t.reshape(-1, 1)
    y_pred_prob = sigmoid(w, theta)
    y_pred_label = (y_pred_prob >= 0.5).astype(int)
    plt.figure(figsize=(8, 5))
    plt.scatter(range(m), y_t, label='True Label', marker='o', alpha=0.6)
    plt.scatter(range(m), y_pred_prob, label='Predicted Probability', marker='x', alpha=0.6)
    plt.scatter(range(m), y_pred_label, label='Predicted Label (threshold=0.5)', marker='s', alpha=0.6)
    plt.xlabel('Sample index')
    plt.ylabel('Label / Probability')
    plt.title('True Labels vs Predicted Probabilities & Labels')
    plt.legend()
    plt.show()

# Main
w = train(x_train, y_train, 1000, l_r=0.01)
test(x_test, y_test, w)
plot_results(x_test, y_test, w)
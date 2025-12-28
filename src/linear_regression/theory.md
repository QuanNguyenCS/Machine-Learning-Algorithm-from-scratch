# Linear Regression

## 1. Theoretical Foundation

### 1.1. Hypothesis Function

The goal of Linear Regression is to find a linear relationship between input features ($X$) and the target variable ($y$). The prediction equation is:

$$\hat{y} = Xw + b$$

Where:

$X$: Feature matrix of shape $(m, n)$ ($m$ samples, $n$ features).

$w$: Weight vector of shape $(n, 1)$.

$b$: Bias (intercept).

$\hat{y}$: Predicted values of shape $(m, 1)$.

### 1.2. Loss Function

To measure the discrepancy between predicted values ($\hat{y}$) and actual values ($y$), we use the Mean Squared Error (MSE):

$$J(w, b) = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})^2$$


### 1.3. Optimization via Gradient Descent

We update the parameters $w$ and $b$ by moving in the opposite direction of the gradient of the loss function.

Update Rules:

$w = w - \alpha \cdot dw$

$b = b - \alpha \cdot db$

Where $\alpha$ is the Learning Rate.

Gradient Calculation:
Using the chain rule, we calculate the gradients for $w$ and $b$ as follows:

$$dw = \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})x_{i}$$

$$db = \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})$$

## 2. LinearRegression Class Introduction

The LinearRegression class is designed to handle training and prediction automatically.

Key Attributes:

learning_rate: The step size for weight updates (default: 0.01).

n_iterations: Number of optimization iterations (default: 1000).

weights & bias: Parameters learned by the model after calling the fit method.

cost_history: A list storing the loss function values after each iteration for tracking and visualization.

Key Methods:

fit(X, y): Executes the training process using Gradient Descent.

predict(X): Returns predicted values based on current weights.

## 3. Usage Guide

To use this model, follow these steps:

from src.linear_regression import LinearRegression
import numpy as np

### 3.1. Prepare data
X = np.array([[1], [2], [3], [4]])
y = np.array([3, 5, 7, 9]) # Pattern: y = 2x + 1

### 3.2. Initialize the model
model = LinearRegression(learning_rate=0.01, n_iterations=2000)

### 3.3. Train the model
model.fit(X, y)

### 3.4. Predict
X_new = np.array([[5], [6]])
predictions = model.predict(X_new)

print(f"Learned Weights: {model.weights}")
print(f"Learned Bias: {model.bias}")
print(f"Predictions for [5, 6]: {predictions.flatten()}")


## 4. Key Features

Vectorized Operations: The entire gradient calculation and prediction process utilizes NumPy matrix multiplication, significantly improving performance over standard for loops.

Robustness: Automatically handles and converts input data (lists, 1D arrays) into standard 2D matrices via BaseModel.
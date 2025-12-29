# Linear Regression

## 1. Theoretical Foundation

### 1.1. Hypothesis Function
The goal of Linear Regression is to find a linear relationship between input features ($X$) and the target variable ($y$). The prediction equation is:

$$\hat{y} = Xw + b$$

**Where:**
* $X$: Feature matrix of shape $(m, n)$ ($m$ samples, $n$ features).
* $w$: Weight vector of shape $(n, 1)$.
* $b$: Bias (intercept).
* $\hat{y}$: Predicted values of shape $(m, 1)$.

### 1.2. Loss Function
To measure the discrepancy between predicted values ($\hat{y}$) and actual values ($y$), we use the **Mean Squared Error (MSE)**:

$$J(w, b) = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})^2$$

---

### 1.3. Optimization via Gradient Descent
We update the parameters $w$ and $b$ by moving in the opposite direction of the gradient of the loss function.

**Update Rules:**
* $w = w - \alpha \cdot dw$
* $b = b - \alpha \cdot db$
*(Where $\alpha$ is the Learning Rate)*

**Gradient Calculation:**
Using the chain rule, we calculate the gradients as follows:
* $dw = \frac{2}{m} X^{T}(\hat{y} - y)$
* $db = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})$



---

### 1.4. Optimization via Ordinary Least Squares (OLS)
OLS is a non-iterative method that uses calculus to find the values of $w$ and $b$ that minimize the loss function.

#### 1.4.1. The Simple Scalar Approach
When dealing with only one feature ($x$), we use the following formulas:
* **Slope ($w$):** $$w = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}$$
* **Intercept ($b$):** $$b = \bar{y} - w\bar{x}$$

#### 1.4.2. The Vectorized Approach
For multiple features, we augment $X$ with a column of 1s to include the bias in a single weight vector $\theta$. The **Normal Equation** provides the exact analytical solution:

$$\hat{\theta} = (X^T X)^{-1} X^T y$$



---

## 2. LinearRegression Class Introduction

The `LinearRegression` class inherits from `BaseModel` and features an intelligent solver selection mechanism.

### Key Attributes:
* `method`: Supports `'ols'`, `'mse'`, or `'auto'`.
    * If `'auto'`: Automatically chooses `ols` for small data (rows $\leq$ 1000, features $\leq$ 10) and `mse` (Gradient Descent) for larger datasets.
* `learning_rate` ($\alpha$): Step size for Gradient Descent (default: `0.01`).
* `n_iterations`: Total training epochs for the iterative solver (default: `1000`).
* `loss_history`: Stores the MSE value at each iteration (only for `method='mse'`).
* `weights` & `bias`: The learned parameters of the model.

### Key Methods:
* `fit(X, y)`: Handles data conversion, solver selection, and parameter optimization.
* `predict(X)`: Applies the learned linear equation to new data.

---

## 3. Usage Guide

### 3.1. Prepare Data
```python
import numpy as np
from src.linear_regression import LinearRegression

X = np.array([[1], [2], [3], [4]])
y = np.array([[3], [5], [7], [9]]) # Pattern: y = 2x + 1
```
### 3.2. Initialize and Train
```Python

# Automatic selection (Best practice)
model = LinearRegression(method='auto')

# Or force Gradient Descent for specific tuning
# model = LinearRegression(method='mse', learning_rate=0.05, n_iterations=500)

model.fit(X, y)
3.3. Prediction and Results
Python

X_new = np.array([[5], [6]])
predictions = model.predict(X_new)

print(f"Learned Weights:\n {model.weights}")
print(f"Learned Bias: {model.bias}")
print(f"Predictions: {predictions.flatten()}")
```
## 4. Key Features
* Intelligent Switching: Optimizes performance by using the exact OLS solution for small-scale problems and memory-efficient Gradient Descent for large datasets.

* Vectorized Operations: Utilizes np.dot() for all matrix calculations, significantly improving performance compared to standard loops.

* Encapsulated Robustness: Leveraging BaseModel ensures input data is validated and converted into consistent NumPy dimensions automatically.

* Progress Monitoring: In 'mse' mode, provides real-time loss feedback every 100 iterations to monitor convergence.
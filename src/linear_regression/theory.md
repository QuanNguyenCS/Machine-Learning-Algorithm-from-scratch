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

$$w = w - \alpha \cdot dw$$

$$b = b - \alpha \cdot db$$

Where $\alpha$ is the Learning Rate.

Gradient Calculation:
Using the chain rule, we calculate the gradients for $w$ and $b$ as follows:

$$dw = \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})x_{i} = \frac{2}{m}X^{T}(\hat{y}_{i} - y_{i}) $$

$$db = \frac{\partial J}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}_{i} - y_{i})$$

### 1.4. Optimazation via Ordinary Least Squares

OLS is a non-iterative method that uses calculus to find the values of $w$ and $b$ that minimize the loss function.

#### 1.4.1. The Simple Scalar Approach (Simple Linear Regression)

When dealing with only one feature ($x$), we can find the optimal parameters by taking partial derivatives of the loss function and setting them to zero. This leads to the following formulas:

Slope ($w$):$$w = \frac{\sum_{i=1}^{m} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{m} (x_i - \bar{x})^2}$$

Intercept ($b$):$$b = \bar{y} - w\bar{x}$$

Where $\bar{x}$ and $\bar{y}$ are the mean values of the input and target respectively.

#### 1.4.2. The Vectorized Approach (Multiple Linear Regression)

In real-world projects with multiple features, calculating summations for every variable is inefficient. Instead, we use Linear Algebra to represent the system.We simplify the equation by augmenting the feature matrix $X$ with a column of 1s (to account for the bias $b$). This allows us to treat $w$ and $b$ as a single weight vector $\theta$.The Normal Equation:By setting the gradient of the MSE with respect to $\theta$ to zero, we derive the exact analytical solution:$$\hat{\theta} = (X^T X)^{-1} X^T y$$

## 2. LinearRegression Class Introduction

The LinearRegression class inherits from BaseModel and features an intelligent solver selection mechanism.

Key Attributes:

+ method: Supports 'ols', 'mse', or 'auto'.

* If 'auto': The model automatically chooses OLS for small data (rows $\leq$ 1000 and features $\leq$ 10) and MSE (Gradient Descent) for larger datasets.

* 'learning_rate' ($\alpha$): Step size for Gradient Descent (default: 0.01).

* n_iterations: Total training epochs for the iterative solver (default: 1000).

* loss_history: Stores the MSE value at each iteration (only for method='mse').

* weights & bias: The learned parameters of the model.

Key Methods:

* fit(X, y): Handles data conversion, solver selection, and parameter optimization.

* predict(X): Applies the learned linear equation to new data.

## 3. Usage Guide
### 3.1. Prepare Data
The model utilizes convert_to_numpy() to handle various input types (lists, arrays).

Python

import numpy as np
from src.linear_regression import LinearRegression

X = np.array([[1], [2], [3], [4]])
y = np.array([[3], [5], [7], [9]]) # y = 2x + 1
### 3.2. Initialize and Train
You can let the model decide the best method or force a specific one.

Python
'''
# Automatic selection (Best practice)
model = LinearRegression(method='auto')

# Or force Gradient Descent for specific tuning
# model = LinearRegression(method='mse', learning_rate=0.05, n_iterations=500)

model.fit(X, y)
'''
### 3.3. Prediction and Results
Python
'''
X_new = np.array([[5], [6]])
predictions = model.predict(X_new)

print(f"Weights:\n {model.weights}")

print(f"Bias: {model.bias}")

print(f"Predictions: {predictions.flatten()}")
'''
## 4. Key Features
Intelligent Switching: It optimizes performance by using the exact OLS solution for small-scale problems and the memory-efficient Gradient Descent for large-scale features.

Vectorized Gradient Calculation: The Gradient Descent implementation uses np.dot(X.T, error) to calculate gradients for all features simultaneously, maximizing NumPy's computational efficiency.

Encapsulated Robustness: By leveraging BaseModel, the class ensures that all input data is validated and transformed into consistent NumPy dimensions before computation begins.

Progress Monitoring: In 'mse' mode, the model provides real-time loss feedback every 100 iterations, allowing you to monitor convergence.
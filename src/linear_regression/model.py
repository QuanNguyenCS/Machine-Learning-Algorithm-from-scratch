from src.base_model import BaseModel
import numpy as np
class LinearRegression(BaseModel):
    def __init__(self, learning_rate=0.01, n_iterations=1000, method='auto'):
        super().__init__()
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.loss_history = []
        self.method = method

    def fit(self, X, y):
        X = self.convert_to_numpy(X)
        y = self.convert_to_numpy(y)
        if self.method == 'auto':
            if X.shape[0] > 1000 or X.shape[1] > 10:
                self.method = 'mse'
            else:
                self.method = 'ols'
        if self.method == 'mse':
            n_samples, n_features = X.shape
            self.weights = np.zeros((n_features, 1))
            self.bias = 0
    
            for i in range(self.n_iterations):
                y_predicted = np.dot(X, self.weights) + self.bias
                error = y_predicted - y
                loss = (1 / n_samples) * np.sum(error ** 2)
                self.loss_history.append(loss)
                dw = (2 / n_samples) * np.dot(X.T, error)
                db = (2 / n_samples) * np.sum(error)
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db
                if i % 100 == 0:
                    print(f"Iteration {i}, Loss: {loss}")
        elif self.method == 'ols':
            X_b = np.c_[np.ones((X.shape[0], 1)), X]
            theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
            self.bias = theta_best[0].reshape(-1, 1)
            self.weights = theta_best[1:].reshape(-1, 1)

    def predict(self, X):
        X = self.convert_to_numpy(X)
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted
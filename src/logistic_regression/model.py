import numpy as np
from src.base_model import BaseModel

class LogisticRegression(BaseModel):
    def __init__(self, learning_rate=0.001, n_iterations=1000):
        super().__init__()
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.loss_history = []

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, X, y):
        X = self.convert_to_numpy(X)
        y = self.convert_to_numpy(y)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        n_samples, n_features = X.shape
        self.weights = np.zeros((n_features, 1))
        self.bias = 0
        for i in range(self.n_iterations):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self.sigmoid(linear_model)
            epsilon = 1e-15
            y_predicted = np.clip(y_predicted, epsilon, 1 - epsilon)
            loss = -(1 / n_samples) * np.sum(y * np.log(y_predicted) + (1 - y) * np.log(1 - y_predicted))
            self.loss_history.append(loss)
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            if i % 100 == 0:
                print(f"Iteration {i}, Loss: {loss}")

    def proba(self, X):
        X = self.convert_to_numpy(X)
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self.sigmoid(linear_model)
        return y_predicted
    
    def predict(self, X):
        y_predicted_proba = self.proba(X)
        y_predicted_classes = [1 if prob >= 0.5 else 0 for prob in y_predicted_proba]
        return np.array(y_predicted_classes).reshape(-1, 1)
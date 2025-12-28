from src.base_model import BaseModel
import numpy as np
class LinearRegression(BaseModel):
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        super().__init__()
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.loss_history = []

    def fit(self, X, y):
        # convert X and y to numpy arrays
        X = self.convert_to_numpy(X)
        y = self.convert_to_numpy(y)
        # X: shape (n_samples, n_features)
        n_samples, n_features = X.shape
        # initializing weights and bias
        self.weights = np.zeros((n_features, 1))
        self.bias = 0
        # implement gradient descent
        for i in range(self.n_iterations):
            # predict y values
            y_predicted = np.dot(X, self.weights) + self.bias
            # calculate loss (MSE)
            error = y_predicted - y
            loss = (1 / n_samples) * np.sum(error ** 2)
            self.loss_history.append(loss)
            # update weights and bias
            dw = (2 / n_samples) * np.dot(X.T, error)
            db = (2 / n_samples) * np.sum(error)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            # print loss every 100 iterations
            if i % 100 == 0:
                print(f"Iteration {i}, Loss: {loss}")

    def predict(self, X):
        X = self.convert_to_numpy(X)
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted
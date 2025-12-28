import numpy as np

class BaseModel:
    def __init__(self):
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        raise NotImplementedError("You need to implement the fit method.")
    
    def predict(self, X):
        raise NotImplementedError("You need to implement the predict method.")
    
    def convert_to_numpy(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X
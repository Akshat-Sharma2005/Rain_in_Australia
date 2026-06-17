from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class DateTransformer(BaseEstimator, TransformerMixin):
    
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X['Date'] = pd.to_datetime(X['Date'])
        X['Year'] = X['Date'].dt.year
        X['Month'] = X['Date'].dt.month
        X["season"] = X["Month"] % 12 // 3 + 1

        X = X.drop(columns=['Date'])
        return X
    
class DiffTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        X["TempDiff"] = X["MaxTemp"] - X["MinTemp"]
        X["PressureDiff"] = X["Pressure9am"] - X["Pressure3pm"]
        X["HumidityDiff"] = X["Humidity3pm"] - X["Humidity9am"]

        return X
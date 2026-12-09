import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def load_data():
    X_train = pd.read_csv("outputs/X_train.csv")
    X_test = pd.read_csv("outputs/X_test.csv")
    y_train = pd.read_csv("outputs/y_train.csv")["price"]
    y_test = pd.read_csv("outputs/y_test.csv")["price"]
    return X_train, X_test, y_train, y_test


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42),
    }


def train_models(X_train, y_train):
    return {name: model.fit(X_train, y_train) for name, model in get_models().items()}

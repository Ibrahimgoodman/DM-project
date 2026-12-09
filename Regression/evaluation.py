import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, KFold
from models import load_data, train_models


def evaluate_model(model, X_test, y_test):
    mse = mean_squared_error(y_test, model.predict(X_test))
    return {"MSE": mse, "RMSE": mse ** 0.5, "R2": r2_score(y_test, model.predict(X_test))}


def compare_models(models, X_train, y_train, X_test, y_test):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = {}
    for name, model in models.items():
        rows[name] = evaluate_model(model, X_test, y_test)
        rows[name]["Train R2"] = r2_score(y_train, model.predict(X_train))
        rows[name]["CV R2"] = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2").mean()
    # best model is chosen by cross-validation, not by the test set
    return pd.DataFrame(rows).T.sort_values("CV R2", ascending=False)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    results = compare_models(train_models(X_train, y_train), X_train, y_train, X_test, y_test)
    print(results.round(3))
    print("Best model:", results.index[0])
    results.to_csv("outputs/model_results.csv")

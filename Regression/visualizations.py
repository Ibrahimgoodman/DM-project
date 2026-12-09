import os
import pandas as pd
import matplotlib.pyplot as plt
from models import load_data, train_models
from evaluation import compare_models

OUT = "outputs/model_plots/"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT + name + ".png", dpi=150)
    plt.close()


def plot_actual_vs_predicted(y_test, y_pred, name):
    plt.scatter(y_test, y_pred, s=10, alpha=0.5)
    limits = [y_test.min(), y_test.max()]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Actual Price ($)")
    plt.ylabel("Predicted Price ($)")
    plt.title("Actual vs Predicted - " + name)
    save("actual_vs_predicted")


def plot_residuals(y_test, y_pred, name):
    plt.scatter(y_pred, y_test - y_pred, s=10, alpha=0.5)
    plt.axhline(0, color="r", linestyle="--")
    plt.xlabel("Predicted Price ($)")
    plt.ylabel("Residual ($)")
    plt.title("Residual Plot - " + name)
    save("residuals")


def plot_feature_importance(model, features):
    pd.Series(model.feature_importances_, index=features).sort_values().plot(kind="barh")
    plt.title("Feature Importance - Random Forest")
    save("feature_importance")


def plot_model_comparison(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    results["R2"].plot(kind="bar", ax=axes[0], title="Test R2", rot=20)
    results["RMSE"].plot(kind="bar", ax=axes[1], title="Test RMSE ($)", rot=20)
    save("model_comparison")


def plot_price_distribution():
    pd.read_csv("dataset/cleaned_cars.csv")["price"].plot(kind="hist", bins=40)
    plt.xlabel("Price ($)")
    plt.title("Price Distribution (after outlier capping)")
    save("price_distribution")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    X_train, X_test, y_train, y_test = load_data()
    models = train_models(X_train, y_train)
    results = compare_models(models, X_train, y_train, X_test, y_test)
    best = results.index[0]
    y_pred = models[best].predict(X_test)
    plot_actual_vs_predicted(y_test, y_pred, best)
    plot_residuals(y_test, y_pred, best)
    plot_feature_importance(models["Random Forest"], X_train.columns)
    plot_model_comparison(results)
    plot_price_distribution()
    print("Plots saved in", OUT)

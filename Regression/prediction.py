import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from models import load_data, train_models
from evaluation import compare_models


def build_preprocessor():
    # rebuild member 3's encoders and scaler (they were not saved)
    df = pd.read_csv("dataset/cleaned_cars.csv")
    encoders = {c: LabelEncoder().fit(df[c]) for c in ["engine", "int_col"]}
    features = list(pd.read_csv("outputs/X_train.csv", nrows=0).columns)
    train, _ = train_test_split(df, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(encode(train, encoders, features))
    return encoders, scaler, features


def encode(df, encoders, features):
    X = pd.DataFrame(index=df.index)
    for col in features:
        if col in encoders:
            X[col] = encoders[col].transform(df[col])
        elif col.startswith("fuel_type_"):
            X[col] = (df["fuel_type"] == col[len("fuel_type_"):]).astype(int)
        elif col == "accident_None reported":
            X[col] = (df["accident"] == "None reported").astype(int)
        else:
            X[col] = df[col]
    return X


def predict_car_price(car, model, preprocessor):
    encoders, scaler, features = preprocessor
    X = encode(pd.DataFrame([car]), encoders, features)
    X = pd.DataFrame(scaler.transform(X), columns=features)
    return model.predict(X)[0]


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    models = train_models(X_train, y_train)
    best = compare_models(models, X_train, y_train, X_test, y_test).index[0]
    prep = build_preprocessor()

    # check: rebuilt preprocessing must match member 3's test file
    df = pd.read_csv("dataset/cleaned_cars.csv")
    _, test = train_test_split(df, test_size=0.2, random_state=42)
    assert abs(prep[1].transform(encode(test, prep[0], prep[2])) - X_test.values).max() < 1e-6

    new_car = {
        "model_year": 2022, "milage": 30000, "fuel_type": "Gasoline",
        "engine": "3.5 Liter DOHC", "int_col": "Black", "accident": "None reported",
    }
    price = predict_car_price(new_car, models[best], prep)
    print(new_car)
    print(f"Predicted Car Price ({best}): ${price:,.0f}")

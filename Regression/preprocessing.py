import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.model_selection import train_test_split

# 1. Load the dataset
df = pd.read_csv("dataset/used_cars.csv")
print("Shape:", df.shape)

# price and milage are text (like "$10,300" and "51,000 mi."), so we make them numbers
df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
df["milage"] = df["milage"].str.replace(" mi.", "", regex=False).str.replace(",", "", regex=False).astype(float)

# 2. Remove duplicates
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# 3. Missing values
print(df.isnull().sum())
df["fuel_type"] = df["fuel_type"].fillna(df["fuel_type"].mode()[0])
df["accident"] = df["accident"].fillna(df["accident"].mode()[0])
df["clean_title"] = df["clean_title"].fillna(df["clean_title"].mode()[0])

# 4. Outliers (IQR method): values outside the limits are replaced by the limits
for col in ["model_year", "milage", "price"]:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    print(col, "outliers:", ((df[col] < lower) | (df[col] > upper)).sum())
    df[col] = df[col].clip(lower, upper)

# clean_title has only one value ("Yes") so it does not help the model
df = df.drop(columns=["clean_title"])

# save the cleaned data
df.to_csv("dataset/cleaned_cars.csv", index=False)

# 5. Encoding (text -> numbers)
# columns with few values: One-Hot Encoding
df = pd.get_dummies(df, columns=["fuel_type", "accident"], drop_first=True, dtype=int)

# columns with many values: Label Encoding
le = LabelEncoder()
for col in ["brand", "model", "engine", "transmission", "ext_col", "int_col"]:
    df[col] = le.fit_transform(df[col])

# 6. Feature selection: keep the 8 best features for price
X = df.drop(columns=["price"])
y = df["price"]
selector = SelectKBest(score_func=f_regression, k=8)
selector.fit(X, y)
selected = X.columns[selector.get_support()]
print("Selected features:", list(selected))
X = X[selected]

# 7. Split 80% train / 20% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 8. Feature scaling (fit on train only, then apply to test)
scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=selected)
X_test = pd.DataFrame(scaler.transform(X_test), columns=selected)

# save
X_train.to_csv("outputs/X_train.csv", index=False)
X_test.to_csv("outputs/X_test.csv", index=False)
y_train.to_csv("outputs/y_train.csv", index=False)
y_test.to_csv("outputs/y_test.csv", index=False)
print("Train:", X_train.shape, "Test:", X_test.shape)

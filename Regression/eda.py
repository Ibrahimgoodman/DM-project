import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/used_cars.csv")

# make price and milage numbers
df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)
df["milage"] = df["milage"].str.replace(" mi.", "", regex=False).str.replace(",", "", regex=False).astype(float)

# basic information
print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())
print("Missing values:")
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# histograms
for col in ["model_year", "milage", "price"]:
    sns.histplot(df[col], kde=True)
    plt.title("Distribution of " + col)
    plt.savefig("outputs/eda_plots/hist_" + col + ".png")
    plt.close()

# boxplots (to see outliers)
for col in ["model_year", "milage", "price"]:
    sns.boxplot(x=df[col])
    plt.title("Boxplot of " + col)
    plt.savefig("outputs/eda_plots/box_" + col + ".png")
    plt.close()

# correlation heatmap
sns.heatmap(df[["model_year", "milage", "price"]].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation matrix")
plt.savefig("outputs/eda_plots/correlation.png")
plt.close()

# counts of some categorical columns
for col in ["fuel_type", "accident"]:
    df[col].value_counts().plot(kind="bar")
    plt.title("Count of " + col)
    plt.tight_layout()
    plt.savefig("outputs/eda_plots/count_" + col + ".png")
    plt.close()

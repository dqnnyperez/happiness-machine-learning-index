from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor
import data

features = [
    "ilo_mean_monthly_earnings_ppp",
    "ilo_mean_monthly_earnings_usd",
]
target = "gni_per_capita_ppp"

df = data.df_wage2.copy()

# keep rows where wage and GNI data come from roughly the same year
df = df[(df["ilo_year"] - df["gni_year"]).abs() <= 2]

df = df[features + [target]].dropna()
print("rows:", len(df))

X, y = df[features], df[target]

model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42)

# small dataset, so cross-validation gives a more reliable score than one split
scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print("R² per fold:", scores.round(3), "mean:", scores.mean().round(3))
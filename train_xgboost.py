import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.model_selection import train_test_split

df = pd.read_csv("cleaned_dataset_for_ml.csv")

df = df[df["monitored_capacity"] != 0]

df["planned_utilization"] = df["todays_gen_prgm"] / df["monitored_capacity"]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

df = df.sample(n=100000, random_state=42)

features = [
    "monitored_capacity",
    "todays_gen_prgm",
    "planned_utilization",
    "year",
    "month",
    "day"
]

X = df[features]
y = df["todays_gen_act"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1,
    tree_method="hist"   # GPU: use "gpu_hist"
)

model.fit(X_train, y_train)

model.save_model("model_xgb.json")

print("XGBoost model saved.")
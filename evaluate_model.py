import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

print("Loading dataset...")

df = pd.read_csv("cleaned_dataset_for_ml.csv")

# Remove invalid rows
df = df[df["monitored_capacity"] != 0]

# Feature engineering (same as training)
df["planned_utilization"] = df["todays_gen_prgm"] / df["monitored_capacity"]

# Remove infinity and NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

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

print("Loading trained model...")

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Use same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Running predictions...")

y_pred = model.predict(X_test)

print("\nModel Evaluation Results\n")

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R2 Score:", r2)
print("MAE:", mae)
print("RMSE:", rmse)
print("Model Accuracy:", round(r2*100,2), "%")
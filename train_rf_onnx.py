import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

print("Loading dataset...")

df = pd.read_csv("cleaned_dataset_for_ml.csv")

# Reduce memory usage
df = df.astype({
    "monitored_capacity": "float32",
    "todays_gen_prgm": "float32",
    "year": "int16",
    "month": "int8",
    "day": "int8",
    "todays_gen_act": "float32"
})

# Remove invalid rows
df = df[df["monitored_capacity"] != 0]

# Feature engineering
df["planned_utilization"] = df["todays_gen_prgm"] / df["monitored_capacity"]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# Sample dataset to reduce RAM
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

print("Training Random Forest...")

model = RandomForestRegressor(
    n_estimators=40,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Exporting ONNX model...")

initial_type = [('float_input', FloatTensorType([None, 6]))]

onnx_model = convert_sklearn(model, initial_types=initial_type)

with open("model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("Model saved: model.onnx")
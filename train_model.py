import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

print("Loading dataset...")

df = pd.read_csv("cleaned_dataset_for_ml.csv")

print("Original dataset shape:", df.shape)

# Remove bad rows
df = df[df["monitored_capacity"] != 0]

# Feature engineering
df["planned_utilization"] = df["todays_gen_prgm"] / df["monitored_capacity"]

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

# Sample dataset to reduce memory
df = df.sample(n=150000, random_state=42)

print("Dataset used for training:", df.shape)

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

print("Training model...")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

print("Saving sklearn model...")

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# -------------------------
# Convert to ONNX
# -------------------------

print("Converting model to ONNX...")

initial_type = [('float_input', FloatTensorType([None, 6]))]

onnx_model = convert_sklearn(model, initial_types=initial_type)

with open("model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("ONNX model saved as model.onnx")
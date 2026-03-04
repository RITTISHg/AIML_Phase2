import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

X = df[features].values
y = df["todays_gen_act"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mse'
)

model.fit(X_train, y_train, epochs=30)

model.save("model_tf.keras")

print("TensorFlow model saved.")
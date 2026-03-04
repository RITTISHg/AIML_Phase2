import torch
import torch.nn as nn
import pandas as pd
import numpy as np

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

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

model = nn.Sequential(
    nn.Linear(6,64),
    nn.ReLU(),
    nn.Linear(64,32),
    nn.ReLU(),
    nn.Linear(32,1)
)

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(50):

    pred = model(X_train).squeeze()

    loss = loss_fn(pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 10 == 0:
        print("Epoch", epoch, "Loss:", loss.item())

torch.save(model.state_dict(),"model_pytorch.pth")

print("PyTorch model saved.")
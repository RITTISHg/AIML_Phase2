import onnxruntime as rt
import numpy as np

# Load ONNX model
session = rt.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

input_name = session.get_inputs()[0].name

print("\nPower Generation Prediction\n")

monitored_capacity = float(input("Enter monitored_capacity: "))
todays_gen_prgm = float(input("Enter todays_gen_prgm: "))
year = float(input("Enter year: "))
month = float(input("Enter month: "))
day = float(input("Enter day: "))

# Feature engineering (same as training)
planned_utilization = min(todays_gen_prgm / monitored_capacity, 1)

# Prepare input
input_data = np.array([[
    monitored_capacity,
    todays_gen_prgm,
    planned_utilization,
    year,
    month,
    day
]], dtype=np.float32)

# Run model
prediction = session.run(None, {input_name: input_data})

# Extract scalar value
value = prediction[0].item()

print("\nPredicted Power Generation:", round(value,3), "GWh (≈ Million Units)")
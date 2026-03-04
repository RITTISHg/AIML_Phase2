import pickle
import pandas as pd


def predict_generation(monitored_capacity,
                       todays_gen_prgm,
                       year,
                       month,
                       day):

    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    planned_utilization = todays_gen_prgm / monitored_capacity

    input_data = pd.DataFrame({
        "monitored_capacity":[monitored_capacity],
        "todays_gen_prgm":[todays_gen_prgm],
        "planned_utilization":[planned_utilization],
        "year":[year],
        "month":[month],
        "day":[day]
    })

    prediction = model.predict(input_data)

    return prediction[0]
from predict import predict_generation

print("\nPower Generation Prediction System\n")

monitored_capacity = float(input("Enter monitored_capacity: "))
todays_gen_prgm = float(input("Enter todays_gen_prgm: "))
year = int(input("Enter year: "))
month = int(input("Enter month: "))
day = int(input("Enter day: "))

prediction = predict_generation(
    monitored_capacity,
    todays_gen_prgm,
    year,
    month,
    day
)

print("\nPredicted Power Generation:", prediction)
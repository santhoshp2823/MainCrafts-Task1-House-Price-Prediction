
import pandas as pd
import joblib

model = joblib.load("models/house_price_model.pkl")

print("HOUSE PRICE PREDICTION")
print("----------------------")

MedInc = float(input("Enter median income: "))
HouseAge = float(input("Enter house age: "))
AveRooms = float(input("Enter average rooms: "))
AveBedrms = float(input("Enter average bedrooms: "))
Population = float(input("Enter population: "))
AveOccup = float(input("Enter average occupancy: "))
Latitude = float(input("Enter latitude: "))
Longitude = float(input("Enter longitude: "))

house = pd.DataFrame([[
    MedInc, HouseAge, AveRooms, AveBedrms,
    Population, AveOccup, Latitude, Longitude
]], columns=[
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
])

prediction = model.predict(house)

price = prediction[0] * 100000

print("\nPREDICTED HOUSE PRICE:")
print("$", round(price, 2))

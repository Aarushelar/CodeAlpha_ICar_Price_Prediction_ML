
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
df = pd.read_csv("car data.csv")

print("✅ Dataset Loaded!\n")

# Drop useless column
df = df.drop(columns=["Car_Name"])

df["Car_Age"] = 2025 - df["Year"]
df = df.drop(columns=["Year"])

le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

X = df.drop(columns=["Selling_Price"])
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("📊 Model Accuracy (R2 Score):", r2_score(y_test, y_pred))


print("\n🚗 Enter Car Details:")

present_price = float(input("Enter Present Price: "))
kms_driven = int(input("Enter Driven KMs: "))
fuel_type = input("Fuel Type (Petrol/Diesel/CNG): ")
selling_type = input("Selling Type (Dealer/Individual): ")
transmission = input("Transmission (Manual/Automatic): ")
owner = int(input("Number of Owners: "))
car_age = int(input("Car Age (years): "))
# Create a temporary dataframe
input_data = pd.DataFrame({
    "Present_Price": [present_price],
    "Driven_kms": [kms_driven],
    "Fuel_Type": [fuel_type],
    "Selling_type": [selling_type],
    "Transmission": [transmission],
    "Owner": [owner],
    "Car_Age": [car_age]
})

# Encode input same as training
for col in input_data.columns:
    if input_data[col].dtype == 'object':
        input_data[col] = le.fit_transform(input_data[col])
prediction = model.predict(input_data)

print("\n💰 Predicted Selling Price: ₹", round(prediction[0], 2), "lakhs")

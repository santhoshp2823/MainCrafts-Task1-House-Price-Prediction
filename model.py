
import pandas as pd
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Separate features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Display results
print("LINEAR REGRESSION MODEL TRAINED SUCCESSFULLY!")

print("\nMODEL COEFFICIENTS:")
for feature, coefficient in zip(X.columns, model.coef_):
    print(feature, ":", coefficient)

print("\nINTERCEPT:")
print(model.intercept_)

print("\nFIRST 10 PREDICTIONS:")
print(predictions[:10])

# Save trained model
joblib.dump(model, "models/house_price_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")

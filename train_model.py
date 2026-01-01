# Import libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("house_prices.csv")

# Separate features and target
X = data[['Size', 'Bedrooms', 'Age']]  # Features
y = data['Price']                      # Target

# Split data into train and test (80%-20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Print evaluation results
print("Coefficients (Weights):", model.coef_)
print("Intercept (Bias):", model.intercept_)
print("MSE:", mse)
print("RMSE:", rmse)
print("R² Score:", r2)
print("\n--- Model is ready for custom predictions ---\n")

# -------------------------------
# Predicting for new input
# -------------------------------

print("Enter house details to predict price:")
size = float(input("Size (sq.ft): "))
bedrooms = int(input("Number of Bedrooms: "))
age = float(input("Age of House (years): "))

# Prepare input in correct format (2D array)
new_input = np.array([[size, bedrooms, age]])

# Make prediction
predicted_price = model.predict(new_input)

print(f"\nPredicted House Price: ${predicted_price[0]:,.2f}")

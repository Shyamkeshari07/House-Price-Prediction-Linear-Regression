import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("train.csv")

#Remove unnecessary ID column
df.drop("Id", axis=1 , inplace=True)

# Seperate target and features
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

#Identify numerical and categorical columns 

numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include="object").columns

#Preprocessing for numerical data 
numerical_transformer = SimpleImputer(strategy="median")

#Preprocessing for categorical data 
categorical_transformer = Pipeline(steps=[("imputer",SimpleImputer(strategy="most_frequent")),("encoder",OneHotEncoder(handle_unknown="ignore"))])

# Combine preprocessing 
preprocessor = ColumnTransformer(transformers=[("num",numerical_transformer,numerical_cols),
                                               ("cat", categorical_transformer,categorical_cols)])

# Split dataset 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Training Data Shape:",X_train_processed.shape)
print("Testing Data Shape:",X_test_processed.shape)
print("Preprocessing Completed Successfully!")

from sklearn.linear_model import LinearRegression

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train_processed, y_train)

print("\nModel Training Completed Successfully!")

# Predict house prices

y_pred = model.predict(X_test_processed)

print("\nFirst 5 Predicted Prices:")
print(y_pred[:5])

print("\nFirst 5 Actual Prices:")
print(y_test.head().values)

from sklearn.metrics import mean_absolute_error , mean_squared_error, r2_score

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("Mean Absolute Error:", mae)
print("Mean Squarred Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()

# Predict price for a new house

new_house = X.iloc[[0]]
predicted_price = model.predict(preprocessor.transform(new_house))

print("\nNew House Price Prediction:")
print("Predicted House Price:", predicted_price[0])
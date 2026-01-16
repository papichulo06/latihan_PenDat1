import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

df = pd.read_csv("02_MY2021_Fuel_Consumption_Ratings.csv")

X = df[['Engine_Size']]
y = df['CO2_Emissions']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print(f"R2 Score: {model.score(X_test, y_test):.4f}")

plt.scatter(X_test, y_test, color='blue', label='Actual')
plt.plot(X_test, model.predict(X_test), color='red', label='Predicted')
plt.xlabel("Engine Size (L)")
plt.ylabel("CO2 Emissions")
plt.legend()
plt.show()
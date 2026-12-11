import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pandas as pd

df=pd.read_csv(r"C:\Users\Javad\Desktop\for vs code\Data analys\Machine learning\Salary_dataset.csv")
print(df.head())
x=df[["YearsExperience"]]
y=df[["Salary"]]

model=LinearRegression()
model.fit(x,y)
xett = model.predict(x)

plt.figure(figsize=(8,6))
plt.title("Salary-YearsExperience")
plt.xlabel("YearsExperience")
plt.ylabel("Salary")

plt.scatter(x,y,color="blue",label="Tecrube")
plt.plot(x,xett,color="red",label="Linear Regression Xetti")

plt.legend()
plt.grid(True)
plt.show()

print(f"Dəqiqlik (R²): {model.score(x, y):.4f}")
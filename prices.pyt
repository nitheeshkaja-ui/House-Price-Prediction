import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
df = pd.read_csv(r"C:\Users\Nitheesh\OneDrive\Documents\data Science\houses.csv")
print(df)
x=df[["Area"]]
y=df["Price"]
model=LinearRegression()
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("MAE",mean_absolute_error(y_test,y_pred))
print("MSE",mean_squared_error(y_test,y_pred))
print("RMSE",np.sqrt(mean_squared_error(y_test,y_pred)))
print(model.score(x_test,y_test))
plt.scatter(x,y,label="Actual data" ,color="blue")
plt.plot(x,model.predict(x),color="Red", label="Regression Line")
plt.xlabel("Area in Sqft")
plt.ylabel("Prices")
plt.title("House Price Prediction")
plt.legend()
plt.show()
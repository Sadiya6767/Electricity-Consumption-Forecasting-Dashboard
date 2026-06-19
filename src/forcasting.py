import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.vector_ar.var_model import forecast

# ==========================
# Load Data
# ==========================

daily_data = pd.read_csv(
    "data/daily_consumption.csv",
    index_col=0,
    parse_dates=True
)

print(daily_data.head())

# Sirf target column lo
daily_data = daily_data["Global_active_power"]

# NaN remove karo
daily_data = daily_data.dropna()

print("\nTotal Records:", len(daily_data))

# ==========================
# Train Test Split
# ==========================

train_size = int(len(daily_data) * 0.8)

train = daily_data[:train_size]
test = daily_data[train_size:]

print("Train:", len(train))
print("Test:", len(test))

# ==========================
# ARIMA Model
# ==========================

model = ARIMA(train, order=(5, 1, 0))
model_fit = model.fit()

print(model_fit.summary())

# ==========================
# Forecast
# ==========================

predictions = model_fit.forecast(steps=len(test))

# Same index assign karo
predictions.index = test.index

print("\nPredictions:")
print(predictions.head())

# ==========================
# NaN Check
# ==========================

result = pd.DataFrame({
    "Actual": test,
    "Predicted": predictions
})

# Agar koi NaN ho to remove
result = result.dropna()

actual = result["Actual"]
predicted = result["Predicted"]

print("\nRows used for evaluation:", len(result))

# ==========================
# Evaluation
# ==========================

mae = mean_absolute_error(actual, predicted)

rmse = mean_squared_error(
    actual,
    predicted
) ** 0.5

print("\nMAE :", round(mae, 4))
print("RMSE:", round(rmse, 4))

# ==========================
# Visualization
# ==========================

plt.figure(figsize=(15, 6))

plt.plot(
    actual.index,
    actual,
    label="Actual"
)

plt.plot(
    predicted.index,
    predicted,
    label="Predicted"
)

plt.title("Electricity Consumption Forecasting")

plt.xlabel("Date")
plt.ylabel("Global Active Power")

plt.legend()

plt.grid(True)

plt.show()

# yearly consumption
import matplotlib.pyplot as plt

yearly_data = daily_data.resample("YE").mean()

plt.figure(figsize=(10,5))

plt.plot(
    yearly_data.index,
    yearly_data,
    marker="o"
)

plt.title("Yearly Average Electricity Consumption")

plt.xlabel("Year")

plt.ylabel("Global Active Power")

plt.grid(True)

plt.show()



# Forecast DataFrame create karo
forecast = model_fit.forecast(steps=len(test))
forecast.index = test.index
forecast_df = pd.DataFrame({
    "Datetime": test.index,
    "Actual": test.values.flatten(),
    "Forecast": forecast.values
})
forecast_df.to_csv("data/forecast_output.csv", index=False)
print("Forecast file saved!")
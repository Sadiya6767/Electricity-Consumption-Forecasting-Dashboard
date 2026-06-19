#"EDA helps understand patterns, trends, seasonality, and anomalies before building forecasting models."


#load the clean data file
import pandas as pd


daily_data = pd.read_csv("data/daily_consumption.csv", index_col=0, parse_dates=True)
print(daily_data.head())

#Trend Graph Plot
import matplotlib.pyplot as plt
plt.figure(figsize = (15,5))

plt.plot(daily_data)
plt.title("Daily Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Electricity Consumption")
plt.show()


#Monthly consumption Analysis
monthly_data = daily_data.resample('ME').mean()

print(monthly_data.head())
plt.figure(figsize=(15,5))

plt.plot(monthly_data)

plt.title("Monthly Electricity Consumption")

plt.show()


#Rolling Average
rolling_avg = daily_data.rolling(window=30).mean()
plt.figure(figsize=(15,5))
plt.plot(daily_data, alpha=0.5, label="Actual")


plt.plot(
    rolling_avg,
    linewidth=2,
    label="30-Day Moving Average",
)
plt.legend()
plt.show()

#peak consumption day

print("Highest Consumption Day")

print(daily_data.idxmax())
print(daily_data.max())
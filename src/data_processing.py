import pandas as pd

df = pd.read_csv('data/household_power_consumption.txt', sep=';', low_memory=False, na_values=['?'])

print(df.head())
print(df.info())
print(df.shape)


#checking missing values

print("missing values")
print(df.isnull().sum())

#Handle the missing values
print("Before Cleaning", df.shape)
df.dropna(inplace=True)
print("After Cleaning", df.shape)

#create datetime column
df['Datetime'] = pd.to_datetime(
    df['Date'] + ' ' + df['Time'],
    dayfirst=True
)

print(df[['Date', 'Time', 'Datetime']].head())

#set index
df.set_index('Datetime', inplace=True)
print("Datetime Index Created")


daily_data = df['Global_active_power'].resample('D').mean()

print(daily_data.head())
print("Total Days:" , len(daily_data))

daily_data.to_csv("data/daily_consumption.csv")
print("Daily Consumption Summary")
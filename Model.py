import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# --- Kinneret Water Level Forecast Project ---
# This script predicts the Sea of Galilee (Kinneret) water level 
# based on historical level data and precipitation (rain) records.

# User input - how many months to forecast
months_to_forecast = int(input("Enter number of months to forecast: "))
days_to_forecast = months_to_forecast * 30  # Convert months to days

# Load precipitation data
df_rain = pd.read_csv("rain.csv")

# Convert year, month, and day columns to a single datetime object, ignoring errors
df_rain['ds'] = pd.to_datetime(df_rain[['year', 'month', 'day']], errors='coerce')
df_rain = df_rain.dropna(subset=['ds'])

# Calculate daily total precipitation
df_rain_daily = df_rain.groupby('ds')['pr'].sum().reset_index()

# Load Kinneret water level data
df_level = pd.read_csv("Level.csv")
df_level['ds'] = pd.to_datetime(df_level['Survey_Date'], dayfirst=True)
df_level['y'] = df_level['Kinneret_Level']

# Merge water level and rain data
df = pd.merge(df_level, df_rain_daily, on='ds', how='left')
df['pr'] = df['pr'].fillna(0)

# Initialize the Prophet model and add precipitation as a regressor
model = Prophet()
model.add_regressor('pr')
model.fit(df)

# Create a future dataframe based on user input
future = model.make_future_dataframe(periods=days_to_forecast)

# Merge future precipitation data (assuming 0 if no data is available)
future = pd.merge(future, df_rain_daily, on='ds', how='left')
future['pr'] = future['pr'].fillna(0)

# Run the forecast
forecast = model.predict(future)

# Filter the forecast to show only future dates
last_date_in_data = df['ds'].max()
forecast_future = forecast[forecast['ds'] > last_date_in_data]

# Visualization - Plotting only the future forecast
plt.figure(figsize=(10,6))
plt.plot(forecast_future['ds'], forecast_future['yhat'], label='Forecast')
plt.fill_between(forecast_future['ds'], forecast_future['yhat_lower'], forecast_future['yhat_upper'],
                 color='lightblue', alpha=0.5, label='Confidence Interval')
plt.title(f'Kinneret Water Level Forecast - Next {months_to_forecast} months')
plt.xlabel('Date')
plt.ylabel('Water Level')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

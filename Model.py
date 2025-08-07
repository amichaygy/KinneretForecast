import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# קלט ממשתמש - כמה חודשים לחזות
months_to_forecast = int(input("Enter number of months to forecast: "))
days_to_forecast = months_to_forecast * 30  # המרה לימים

# קרא את קובץ המשקעים
df_rain = pd.read_csv("rain.csv")

# המרת עמודות year, month, day לתאריך, התעלמות משגיאות
df_rain['ds'] = pd.to_datetime(df_rain[['year', 'month', 'day']], errors='coerce')
df_rain = df_rain.dropna(subset=['ds'])

# סכום משקעים יומי
df_rain_daily = df_rain.groupby('ds')['pr'].sum().reset_index()

# קרא את נתוני מפלס הכנרת
df_level = pd.read_csv("Level.csv")
df_level['ds'] = pd.to_datetime(df_level['Survey_Date'], dayfirst=True)
df_level['y'] = df_level['Kinneret_Level']

# מיזוג נתוני מפלס וגשם
df = pd.merge(df_level, df_rain_daily, on='ds', how='left')
df['pr'] = df['pr'].fillna(0)

# יצירת המודל עם רגרסור של משקעים
model = Prophet()
model.add_regressor('pr')
model.fit(df)

# יצירת נתונים עתידיים בהתאם לקלט
future = model.make_future_dataframe(periods=days_to_forecast)

# מיזוג משקעים עתידיים (או 0 אם אין)
future = pd.merge(future, df_rain_daily, on='ds', how='left')
future['pr'] = future['pr'].fillna(0)

# חיזוי
forecast = model.predict(future)

# סינון התחזית - רק ימים עתידיים (התחזית) בלבד
last_date_in_data = df['ds'].max()
forecast_future = forecast[forecast['ds'] > last_date_in_data]

# גרף - רק התחזית העתידית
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

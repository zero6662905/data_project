import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("T1.csv")
#print(df.head(10).to_string())
#print("\n", f"Bows: {df.shape[0]}, Columns: {df.shape[1]}")
#print("\n", f"Info about data types: \n{df.info()}")

print("\n", f"Null values in each column: \n{df.isnull().sum()}")

df = df.dropna()
duplicate_count = df.duplicated().sum()

if duplicate_count > 0:
    print(f"\nDuplicate rows found: {duplicate_count}")
    df = df.drop_duplicates()

df.loc[df["LV ActivePower (kW)"] < 0, "LV ActivePower (kW)"] = 0

print("\n",df.describe().to_string())

max_wind_speed = df["Wind Speed (m/s)"].max()
print(f"\nMaximum wind speed: {max_wind_speed}")

max_lv_activepower = df["LV ActivePower (kW)"].max()
print(f"\nMaximum LV ActivePower: {max_lv_activepower}")

df["Date/Time"] = pd.to_datetime(df["Date/Time"], format="%d %m %Y %H:%M")
daily_power = df.set_index("Date/Time")["LV ActivePower (kW)"].resample("D").mean()
daily_power.plot(kind="line", figsize=(12, 5), title="Динаміка фактичної потужності за днями", xlabel="Дата", ylabel="LV ActivePower (kW)")
plt.show()

df.plot.scatter(x="Wind Speed (m/s)", y="LV ActivePower (kW)", figsize=(10, 6), title="Залежність потужності від швидкості вітру")
plt.show()

df["Wind Direction (°)"].plot.hist(bins=36, figsize=(10, 6), title="Розподіл напрямку вітру", xlabel="Wind Direction (°)", ylabel="Частота")
plt.show()

df["Month"] = df["Date/Time"].dt.month
df["Hour"] = df["Date/Time"].dt.hour

df["Loss_kW"] = df["Theoretical_Power_Curve (KWh)"] - df["LV ActivePower (kW)"]

df["Is_Anomalous"] = (
    (df["LV ActivePower (kW)"] == 0) &
    (df["Theoretical_Power_Curve (KWh)"] > 500)
).astype(int)

df.to_csv("wind_turbine_clean.csv", index=False)

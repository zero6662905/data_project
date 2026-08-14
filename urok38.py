import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("wind_turbine_clean.csv")

correlation_matrix = df[
    [
        "Wind Speed (m/s)",
        "Wind Direction (°)",
        "LV ActivePower (kW)",
        "Theoretical_Power_Curve (KWh)"
    ]
].corr()

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Матриця кореляцій")
plt.show()

monthly_power = df.groupby("Month")["LV ActivePower (kW)"].mean()

most_windy_month = monthly_power.idxmax()
least_windy_month = monthly_power.idxmin()

print("Найбільш вітряний місяць:", most_windy_month)
print("Найменш вітряний місяць:", least_windy_month)

monthly_power.plot(
    kind="bar",
    figsize=(10, 6),
    title="Середній виробіток енергії за місяцями",
    xlabel="Місяць",
    ylabel="Середня потужність (kW)"
)

plt.show()

plt.figure(figsize=(10, 6))

sns.boxplot(
    x="Month",
    y="Wind Speed (m/s)",
    data=df
)

plt.title("Розподіл швидкості вітру за місяцями")
plt.xlabel("Місяць")
plt.ylabel("Wind Speed (m/s)")

plt.show()

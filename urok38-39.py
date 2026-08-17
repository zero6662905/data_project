import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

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

X = df.drop(columns=[
    "Loss_kW",
    "Date/Time",
    "Is_Anomalous",
    "LV ActivePower (kW)",
    "Theoretical_Power_Curve (KWh)"
])

y_classification = df["Is_Anomalous"]

y_regression = df["LV ActivePower (kW)"]

X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
    X,
    y_classification,
    test_size=0.2,
    random_state=42
)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X,
    y_regression,
    test_size=0.2,
    random_state=42
)

# print("Classification:")
# print("X_train:", X_train_class.shape)
# print("X_test:", X_test_class.shape)
#
# print("\nRegression:")
# print("X_train:", X_train_reg.shape)
# print("X_test:", X_test_reg.shape)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_class)
X_test_scaled = scaler.transform(X_test_class)

logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

logistic_model.fit(X_train_scaled, y_train_class)

y_pred = logistic_model.predict(X_test_scaled)

accuracy = accuracy_score(y_test_class, y_pred)
precision = precision_score(y_test_class, y_pred, zero_division=0)
recall = recall_score(y_test_class, y_pred, zero_division=0)
f1 = f1_score(y_test_class, y_pred, zero_division=0)

# print("Accuracy:", accuracy)
# print("Precision:", precision)
# print("Recall:", recall)
# print("F1-score:", f1)

tree_model = DecisionTreeRegressor(
    random_state=42
)

tree_model.fit(X_train_reg, y_train_reg)

y_pred_reg = tree_model.predict(X_test_reg)

mse = mean_squared_error(y_test_reg, y_pred_reg)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_reg, y_pred_reg)
r2 = r2_score(y_test_reg, y_pred_reg)

# print(f"MSE:  {mse:.2f}")
# print(f"RMSE: {rmse:.2f}")
# print(f"MAE:  {mae:.2f}")
# print(f"R²:   {r2:.4f}")

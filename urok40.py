import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split

df = pd.read_csv("wind_turbine_clean.csv")

X = df.drop(columns=[
    "Date/Time", "Is_Anomalous",
    "LV ActivePower (kW)",
    "Theoretical_Power_Curve (KWh)",
    "Loss_kW"
])

y_class = df["Is_Anomalous"]
y_reg = df["LV ActivePower (kW)"]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_class, test_size=0.2, random_state=42
)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

rf_c = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

grid_c = GridSearchCV(
    rf_c,
    {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    },
    cv=5,
    scoring="recall",
    n_jobs=-1
)

grid_c.fit(X_train_c, y_train_c)
pred_c = grid_c.predict(X_test_c)

print("Random Forest Classifier")
print("Best parameters:", grid_c.best_params_)
print(f"Accuracy:  {accuracy_score(y_test_c, pred_c):.4f}")
print(f"Precision: {precision_score(y_test_c, pred_c, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test_c, pred_c):.4f}")
print(f"F1-score:  {f1_score(y_test_c, pred_c):.4f}")

rf_r = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

grid_r = GridSearchCV(
    rf_r,
    {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5]
    },
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid_r.fit(X_train_r, y_train_r)
pred_r = grid_r.predict(X_test_r)

mse = mean_squared_error(y_test_r, pred_r)

print("\nRandom Forest Regressor")
print("Best parameters:", grid_r.best_params_)
print(f"MSE:  {mse:.2f}")
print(f"RMSE: {np.sqrt(mse):.2f}")
print(f"MAE:  {mean_absolute_error(y_test_r, pred_r):.2f}")
print(f"R²:   {r2_score(y_test_r, pred_r):.4f}")

importance = pd.Series(
    grid_r.best_estimator_.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importances:")
print(importance)

importance.plot(
    kind="bar",
    title="Feature Importances"
)
plt.tight_layout()
plt.show()

print(
    "\nWind Direction importance:",
    importance["Wind Direction (°)"]
)

residuals = y_test_r - pred_r

plt.scatter(pred_r, residuals, alpha=0.5)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Power (kW)")
plt.ylabel("Residual")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()

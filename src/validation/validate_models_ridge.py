# Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------------------
# Plot settings
# --------------------------------------------------------------

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (15, 5)
plt.rcParams["figure.dpi"] = 150

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df = pd.read_pickle("../../data/interim/03_data_features_hr.pkl")

df_set = df.dropna().copy()

# Normalización del año
df_set["bit-year"] = df_set["bit-year"].astype(int)

# Año de evaluación
ano_corte = 2025

# División cronológica
train_df = df_set[df_set["bit-year"] < ano_corte].copy()
test_df = df_set[df_set["bit-year"] == ano_corte].copy()

print(f"Registros de entrenamiento: {len(train_df)}")
print(f"Registros de prueba: {len(test_df)}")

# --------------------------------------------------------------
# Feature definition
# --------------------------------------------------------------

numeric_features = [
    "uso_anual",
    "dias_utilizados",
    "uso_promedio",
    "uso_std",
    "uso_max",
    "log_med_ini",
    "log_med_fin",
    "edad",
    "type_loc_mean_usage",
    "type_mean_usage",
    "uso_t_1",
    "uso_t_2",
    "uso_t_3",
    "dias_t_1",
    "dias_t_2",
    "dias_t_3",
    "media_2_anos",
    "media_3_anos",
    "trend_1",
    "trend_2",
    "growth_pct",
    "std_2_anos",
    "std_3_anos",
    "uso_por_dia",
    "uso_vs_media",
]

label = "target"

X_train = train_df[numeric_features]
y_train = train_df[label]

X_test = test_df[numeric_features]
y_test = test_df[label]

# --------------------------------------------------------------
# Feature selection - Random Forest
# --------------------------------------------------------------

rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)

rf.fit(X_train, y_train)

importance_df = pd.DataFrame(
    {"feature": X_train.columns, "importance": rf.feature_importances_}
)

importance_df = importance_df.sort_values("importance", ascending=False)

top10_features = importance_df.head(10)["feature"].tolist()

print("\nTop 10 Features:")
print(importance_df.head(10))

# Selección definitiva de variables
train_X = X_train[top10_features].copy()
test_X = X_test[top10_features].copy()

sns.barplot(data=importance_df.head(10), x="importance", y="feature")

plt.title("Top 10 Features - Random Forest")
plt.xlabel("Feature Importance")
plt.ylabel("Feature")
plt.show()

# --------------------------------------------------------------
# Model training
# --------------------------------------------------------------

reg = Ridge(alpha=1.0, solver="lsqr")

reg.fit(train_X, y_train)

# --------------------------------------------------------------
# Making predictions
# --------------------------------------------------------------

predictions = reg.predict(test_X)

# --------------------------------------------------------------
# Global performance metrics
# --------------------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\nGlobal Performance")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# --------------------------------------------------------------
# Individual asset validation
# --------------------------------------------------------------

id_columns = [
    col
    for col in ["activo", "sigla", "type", "loc", "medidor", "bit-year"]
    if col in test_df.columns
]

results_df = test_df[id_columns].copy()

# Valores reales y predichos
results_df["uso_real"] = y_test.to_numpy()
results_df["uso_predicho"] = predictions

# Diferencia
results_df["diferencia"] = results_df["uso_real"] - results_df["uso_predicho"]

# Error absoluto
results_df["error_absoluto"] = results_df["diferencia"].abs()

# Desviación porcentual
results_df["desviacion_pct"] = (
    results_df["diferencia"].div(results_df["uso_real"].replace(0, np.nan)).mul(100)
)

# Error porcentual absoluto
results_df["error_absoluto_pct"] = results_df["desviacion_pct"].abs()

# Ordenamiento
results_df = results_df.sort_values("error_absoluto_pct")

results_df = results_df.reset_index(drop=True)

print(results_df.head(10))

# --------------------------------------------------------------
# Global error analysis
# --------------------------------------------------------------

error = results_df["error_absoluto_pct"].dropna()

bias = results_df["diferencia"].mean()

std_error = results_df["diferencia"].std()

uso_real = results_df["uso_real"].sum()
uso_predicho = results_df["uso_predicho"].sum()

# Desviación acumulada
desviacion_global = (
    100 * (uso_real - uso_predicho) / uso_real if uso_real != 0 else np.nan
)

# Weighted Absolute Percentage Error
wape = (
    100 * results_df["error_absoluto"].sum() / results_df["uso_real"].abs().sum()
    if results_df["uso_real"].abs().sum() != 0
    else np.nan
)

print("\nGlobal Error Analysis")

print(f"Registros evaluados: {len(results_df)}")
print(f"Activos evaluados: {results_df['activo'].nunique()}")
print(f"Registros con error porcentual válido: {len(error)}")

print(f"Uso real: {uso_real:,.0f} h")
print(f"Uso predicho: {uso_predicho:,.0f} h")

print(f"Desviación global: {desviacion_global:.2f}%")
print(f"Sesgo promedio: {bias:.2f} h")
print(f"Desviación estándar del error: {std_error:.2f} h")

print(f"MAPE: {error.mean():.2f}%")
print(f"WAPE: {wape:.2f}%")
print(f"Error mediano: {error.median():.2f}%")

print(f"Percentil 75: {error.quantile(0.75):.2f}%")
print(f"Percentil 90: {error.quantile(0.90):.2f}%")
print(f"Percentil 95: {error.quantile(0.95):.2f}%")

print(f"Error <= 10%: {(error <= 10).mean() * 100:.2f}%")
print(f"Error <= 20%: {(error <= 20).mean() * 100:.2f}%")
print(f"Error <= 30%: {(error <= 30).mean() * 100:.2f}%")

# --------------------------------------------------------------
# Performance classification
# --------------------------------------------------------------

results_df["evaluacion"] = pd.cut(
    results_df["error_absoluto_pct"],
    bins=[-np.inf, 5, 10, 20, 30, np.inf],
    labels=["Excelente", "Bueno", "Aceptable", "Deficiente", "Crítico"],
)

evaluation_df = (
    results_df["evaluacion"].value_counts(sort=False, dropna=False).reset_index()
)

evaluation_df.columns = ["evaluacion", "cantidad"]

evaluation_df["porcentaje"] = evaluation_df["cantidad"] / len(results_df) * 100

print(evaluation_df)

# --------------------------------------------------------------
# Real vs predicted
# --------------------------------------------------------------

plt.figure(figsize=(8, 8))

sns.scatterplot(data=results_df, x="uso_real", y="uso_predicho", alpha=0.5)

min_value = min(results_df["uso_real"].min(), results_df["uso_predicho"].min())

max_value = max(results_df["uso_real"].max(), results_df["uso_predicho"].max())

plt.plot(
    [min_value, max_value], [min_value, max_value], "r--", label="Predicción perfecta"
)

plt.xlabel("Utilización real (h)")
plt.ylabel("Utilización predicha (h)")
plt.title(f"Ridge Regression - R² = {r2:.3f}")
plt.legend()
plt.show()

# --------------------------------------------------------------
# Error distribution
# --------------------------------------------------------------

sns.histplot(data=results_df, x="diferencia", bins=40, kde=True)

plt.axvline(0, color="black", linestyle="--")

plt.axvline(bias, color="red", linestyle="--", label=f"Sesgo: {bias:.2f} h")

plt.xlabel("Error de predicción (h)")
plt.ylabel("Cantidad de equipos")
plt.title("Distribución de errores - Ridge Regression")
plt.legend()
plt.show()

sns.histplot(data=results_df, x="desviacion_pct", bins=50, kde=True)

plt.axvline(0, color="black", linestyle="--")
plt.axvline(-20, color="red", linestyle="--")
plt.axvline(20, color="red", linestyle="--")

plt.xlabel("Desviación porcentual (%)")
plt.ylabel("Cantidad de equipos")
plt.title("Distribución de desviaciones porcentuales")

plt.show()

sns.ecdfplot(data=results_df, x="error_absoluto_pct", stat="proportion")

plt.axvline(10, color="green", linestyle="--")
plt.axvline(20, color="orange", linestyle="--")
plt.axvline(30, color="red", linestyle="--")

plt.xlabel("Error porcentual absoluto (%)")
plt.ylabel("Proporción acumulada de equipos")
plt.title("Distribución acumulada del error")

plt.show()

# --------------------------------------------------------------
# Performance by equipment type
# --------------------------------------------------------------

summary_df = (
    results_df.groupby("type")
    .agg(
        cantidad_equipos=("activo", "nunique"),
        uso_real=("uso_real", "sum"),
        uso_predicho=("uso_predicho", "sum"),
        diferencia=("diferencia", "sum"),
        MAE=("error_absoluto", "mean"),
        error_total=("error_absoluto", "sum"),
        MAPE=("error_absoluto_pct", "mean"),
        error_mediano_pct=("error_absoluto_pct", "median"),
        desviacion_std=("desviacion_pct", "std"),
    )
    .reset_index()
)

summary_df["desviacion_global_pct"] = (
    summary_df["diferencia"] / summary_df["uso_real"].replace(0, np.nan) * 100
)

summary_df["WAPE"] = (
    summary_df["error_total"] / summary_df["uso_real"].replace(0, np.nan) * 100
)

summary_df = summary_df.sort_values("WAPE")

print(summary_df)

plt.figure(figsize=(15, 10))

sns.boxplot(
    data=results_df, x="desviacion_pct", y="type", order=summary_df["type"].tolist()
)

plt.axvline(0, color="black", linestyle="--")
plt.axvline(-20, color="red", linestyle="--")
plt.axvline(20, color="red", linestyle="--")

plt.xlabel("Desviación porcentual (%)")
plt.ylabel("Tipología de maquinaria")
plt.title("Desempeño de Ridge Regression por tipología")

plt.show()

# --------------------------------------------------------------
# Ridge Regression coefficients
# --------------------------------------------------------------

coefficients_df = pd.DataFrame({"feature": top10_features, "coefficient": reg.coef_})

coefficients_df["abs_coefficient"] = coefficients_df["coefficient"].abs()

coefficients_df = coefficients_df.sort_values("abs_coefficient", ascending=False)

print(coefficients_df)

print(f"Intercept: {reg.intercept_:.4f}")

sns.barplot(data=coefficients_df, x="coefficient", y="feature")

plt.axvline(0, color="black", linestyle="--")
plt.title("Ridge Regression - Model Coefficients")
plt.show()

# --------------------------------------------------------------
# Export validation results
# --------------------------------------------------------------

from pathlib import Path

output_path = Path("../../data/processed")
output_path.mkdir(parents=True, exist_ok=True)

# Año correspondiente a la variable objetivo
results_df["target_year"] = results_df["bit-year"].astype(int) + 1

# Export validation results
results_df.to_pickle(output_path / "04_validation_ridge.pkl")

results_df.to_excel(output_path / "04_validation_ridge.xlsx", index=False)

print("Ridge validation results exported successfully.")

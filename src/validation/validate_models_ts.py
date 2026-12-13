# Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------------------
# Plot settings
# --------------------------------------------------------------

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (15, 5)
plt.rcParams["figure.dpi"] = 150

# ==========================================
# Load data
# ==========================================

df = pd.read_pickle("../../data/interim/03_data_features_ts.pkl")

df["FECHA"] = pd.to_datetime(df["FECHA"])

fecha_corte = pd.Timestamp("2026-01-31")

# Listado de equipos
siglas = df["sigla"].dropna().unique()

# Almacenamiento de resultados
results = []
predictions_list = []
skipped = []

# ==========================================
# Model validation by asset
# ==========================================

for i, sigla in enumerate(siglas):
    print(f"Evaluando {i + 1}/{len(siglas)}: {sigla}")

    # Selección del equipo
    activo = df.loc[df["sigla"] == sigla, "activo"].values[0]
    df_set = df[df["activo"] == activo].copy()
    df_set = df_set.sort_values("FECHA")

    # Información del equipo
    tipo = df_set["type"].iloc[0]
    medidor = df_set["medidor"].iloc[0]
    loc = df_set["loc"].iloc[0]

    # Eliminación de variables descriptivas
    df_set = df_set.drop(columns=["activo", "sigla", "medidor", "type", "loc"])

    # Features y target
    df_set = df_set.dropna()

    features = [
        "delta",
        "month",
        "quarter",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_6",
        "lag_12",
        "rolling_mean_2",
        "rolling_mean_3",
        "rolling_mean_6",
        "rolling_mean_12",
        "rolling_std_3",
        "rolling_std_6",
        "rolling_std_12",
    ]
    # features = list(df_set.columns[1:20])
    label = "target"

    # División cronológica
    train_df = df_set[df_set["FECHA"] < fecha_corte].dropna(subset=[label])

    test_df = df_set[df_set["FECHA"] >= fecha_corte].dropna(subset=[label]).copy()

    # Verificación de cantidad de registros
    if len(train_df) < 24 or len(test_df) < 3:
        skipped.append(
            {
                "sigla": sigla,
                "n_train": len(train_df),
                "n_test": len(test_df),
                "motivo": "Historial insuficiente",
            }
        )
        continue

    X_train = train_df[features]
    y_train = train_df[label]

    X_test = test_df[features]
    y_test = test_df[label]

    # ==========================================
    # Model training
    # ==========================================

    reg = XGBRegressor(
        n_estimators=500,
        learning_rate=0.01,
        eval_metric="mae",
        random_state=42,
        n_jobs=1,
    )

    reg.fit(X_train, y_train)

    # ==========================================
    # Making predictions
    # ==========================================

    predictions = reg.predict(X_test)

    test_df["predictions"] = predictions
    test_df["error"] = y_test - predictions
    test_df["absolute_error"] = abs(test_df["error"])

    # ==========================================
    # Performance metrics
    # ==========================================

    target = y_test.sum()
    pred = predictions.sum()

    dif = target - pred

    desviacion = 100 * dif / target if target != 0 else np.nan

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = r2_score(y_test, predictions)

    bias = test_df["error"].mean()

    std_error = test_df["error"].std()

    # ==========================================
    # Save results
    # ==========================================

    results.append(
        {
            "sigla": sigla,
            "type": tipo,
            "medidor": medidor,
            "loc": loc,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "uso_real": target,
            "uso_predicho": pred,
            "diferencia": dif,
            "desviacion_pct": desviacion,
            "error_absoluto_pct": abs(desviacion),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "bias": bias,
            "std_error": std_error,
        }
    )

    # Almacenar predicciones mensuales
    test_df["sigla"] = sigla
    test_df["type"] = tipo
    test_df["medidor"] = medidor

    predictions_list.append(test_df)

# ==========================================
# Consolidation of results
# ==========================================

results_df = pd.DataFrame(results)
skipped_df = pd.DataFrame(skipped)

results_df.to_excel("../../data/interim/validate_results.xlsx")

if not results_df.empty:
    predictions_df = pd.concat(predictions_list, ignore_index=True)

    results_df = results_df.sort_values("error_absoluto_pct", ascending=True)

    print(results_df.head(10))
else:
    print("No existen equipos con historial suficiente.")

# ==========================================
# Uso anual real vs predicho
# ==========================================

desc = "CARGADOR FRONTAL"

plt.figure(figsize=(10, 5))
plt.hist(results_df[results_df["type"] == desc]["diferencia"], bins=30)
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Error")
plt.ylabel("Frecuencia")
plt.title("Distribución de errores")
plt.show()

results = pd.DataFrame(
    {
        "real": results_df[results_df["type"] == desc]["uso_real"],
        "pred": results_df[results_df["type"] == desc]["uso_predicho"],
    }
)

results = results.sort_values("real")
plt.figure(figsize=(15, 5))
plt.plot(results["real"].values, label="Real")
plt.plot(results["pred"].values, label="Predicho")
plt.legend()
plt.title("Uso anual real vs predicho")
plt.show()

# --------------------------------------------------------------
# Global performance metrics
# --------------------------------------------------------------
# HOROMET
results_df_hr = results_df[results_df["medidor"] == "HOROMET"]
mae = mean_absolute_error(results_df_hr["uso_real"], results_df_hr["uso_predicho"])
rmse = np.sqrt(
    mean_squared_error(results_df_hr["uso_real"], results_df_hr["uso_predicho"])
)
r2 = r2_score(results_df_hr["uso_real"], results_df_hr["uso_predicho"])
print("\nGlobal Performance (hr)")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# ODOMKM
results_df_km = results_df[results_df["medidor"] == "ODOMKM"]
mae = mean_absolute_error(results_df_km["uso_real"], results_df_km["uso_predicho"])
rmse = np.sqrt(
    mean_squared_error(results_df_km["uso_real"], results_df_km["uso_predicho"])
)
r2 = r2_score(results_df_km["uso_real"], results_df_km["uso_predicho"])
print("\nGlobal Performance (km)")
print(f"MAE  : {mae:,.2f}")
print(f"RMSE : {rmse:,.2f}")
print(f"R²   : {r2:.4f}")

# --------------------------------------------------------------
# Individual asset validation
# --------------------------------------------------------------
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
# HOROMET
results_df_hr = results_df[results_df["medidor"] == "HOROMET"]
error = results_df_hr["error_absoluto_pct"].dropna()
bias = results_df_hr["diferencia"].mean()
std_error = results_df_hr["diferencia"].std()
uso_real = results_df_hr["uso_real"].sum()
uso_predicho = results_df_hr["uso_predicho"].sum()

# Desviación acumulada
desviacion_global = (
    100 * (uso_real - uso_predicho) / uso_real if uso_real != 0 else np.nan
)

# Weighted Absolute Percentage Error
wape = (
    100 * results_df_hr["error_absoluto"].sum() / results_df_hr["uso_real"].abs().sum()
    if results_df_hr["uso_real"].abs().sum() != 0
    else np.nan
)

print("\nGlobal Error Analysis")

print(f"Registros evaluados: {len(results_df_hr)}")
print(f"Activos evaluados: {results_df_hr['sigla'].nunique()}")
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

# ODOMKM
results_df_km = results_df[results_df["medidor"] == "ODOMKM"]
error = results_df_km["error_absoluto_pct"].dropna()
bias = results_df_km["diferencia"].mean()
std_error = results_df_km["diferencia"].std()
uso_real = results_df_km["uso_real"].sum()
uso_predicho = results_df_km["uso_predicho"].sum()

# Desviación acumulada
desviacion_global = (
    100 * (uso_real - uso_predicho) / uso_real if uso_real != 0 else np.nan
)

# Weighted Absolute Percentage Error
wape = (
    100 * results_df_km["error_absoluto"].sum() / results_df_km["uso_real"].abs().sum()
    if results_df_km["uso_real"].abs().sum() != 0
    else np.nan
)

print("\nGlobal Error Analysis")

print(f"Registros evaluados: {len(results_df_km)}")
print(f"Activos evaluados: {results_df_km['sigla'].nunique()}")
print(f"Registros con error porcentual válido: {len(error)}")

print(f"Uso real: {uso_real:,.0f} km")
print(f"Uso predicho: {uso_predicho:,.0f} km")

print(f"Desviación global: {desviacion_global:.2f}%")
print(f"Sesgo promedio: {bias:.2f} km")
print(f"Desviación estándar del error: {std_error:.2f} km")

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
# HOROMET
result_df_hr = results_df[results_df["medidor"] == "HOROMET"]
r2 = r2_score(result_df_hr["uso_real"], result_df_hr["uso_predicho"])

plt.figure(figsize=(8, 8))

sns.scatterplot(data=result_df_hr, x="uso_real", y="uso_predicho", alpha=0.5)

min_value = min(result_df_hr["uso_real"].min(), result_df_hr["uso_predicho"].min())

max_value = max(result_df_hr["uso_real"].max(), result_df_hr["uso_predicho"].max())

plt.plot(
    [min_value, max_value], [min_value, max_value], "r--", label="Predicción perfecta"
)

plt.xlabel("Utilización real (h)")
plt.ylabel("Utilización predicha (h)")
plt.title(f"XGBoost - R² = {r2:.3f}")
plt.legend()
plt.show()

# ODOMKM
result_df_km = results_df[results_df["medidor"] == "ODOMKM"]
r2 = r2_score(results_df_km["uso_real"], results_df_km["uso_predicho"])

plt.figure(figsize=(8, 8))

sns.scatterplot(data=result_df_km, x="uso_real", y="uso_predicho", alpha=0.5)

min_value = min(result_df_km["uso_real"].min(), result_df_km["uso_predicho"].min())

max_value = max(result_df_km["uso_real"].max(), result_df_km["uso_predicho"].max())

plt.plot(
    [min_value, max_value], [min_value, max_value], "r--", label="Predicción perfecta"
)

plt.xlabel("Utilización real (h)")
plt.ylabel("Utilización predicha (h)")
plt.title(f"XGBoost - R² = {r2:.3f}")
plt.legend()
plt.show()

# --------------------------------------------------------------
# Error
# --------------------------------------------------------------
# HOROMET
# Error distribution
bias = results_df_hr["diferencia"].mean()
sns.histplot(data=results_df_hr, x="diferencia", bins=40, kde=True)
plt.axvline(0, color="black", linestyle="--")
plt.axvline(bias, color="red", linestyle="--", label=f"Sesgo: {bias:.2f} h")
plt.xlabel("Error de predicción (h)")
plt.ylabel("Cantidad de equipos")
plt.title("Distribución de errores - XGBoost")
plt.legend()
plt.show()

# Ac. Error distribution
sns.ecdfplot(data=results_df_hr, x="error_absoluto_pct", stat="proportion")
plt.axvline(10, color="green", linestyle="--")
plt.axvline(20, color="orange", linestyle="--")
plt.axvline(30, color="red", linestyle="--")
plt.xlabel("Error porcentual absoluto (%)")
plt.ylabel("Proporción acumulada de equipos")
plt.title("Distribución acumulada del error")
plt.xlim(0, 100)
plt.legend()
plt.show()

# ODOMKM
# Error distribution
bias = results_df_km["diferencia"].mean()
sns.histplot(data=results_df_km, x="diferencia", bins=40, kde=True)
plt.axvline(0, color="black", linestyle="--")
plt.axvline(bias, color="red", linestyle="--", label=f"Sesgo: {bias:.2f} km")
plt.xlabel("Error de predicción (km)")
plt.ylabel("Cantidad de equipos")
plt.title("Distribución de errores - XGBoost")
plt.legend()
plt.show()

# Ac. Error distribution
sns.ecdfplot(data=results_df_km, x="error_absoluto_pct", stat="proportion")
plt.axvline(10, color="green", linestyle="--")
plt.axvline(20, color="orange", linestyle="--")
plt.axvline(30, color="red", linestyle="--")
plt.xlabel("Error porcentual absoluto (%)")
plt.ylabel("Proporción acumulada de equipos")
plt.title("Distribución acumulada del error")
plt.xlim(0, 100)
plt.legend()
plt.show()

# --------------------------------------------------------------
# Performance by equipment type
# --------------------------------------------------------------
summary_df = (
    results_df.groupby("type")
    .agg(
        cantidad_equipos=("sigla", "nunique"),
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

# Desempeño por tipología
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
plt.xlim(-100, 100)
plt.show()

# --------------------------------------------------------------
# Export validation results
# --------------------------------------------------------------

from pathlib import Path

output_path = Path("../../data/processed")
output_path.mkdir(parents=True, exist_ok=True)

if not results_df.empty:
    # Resultados acumulados por equipo
    results_df.to_pickle(output_path / "04_validation_xgboost.pkl")

    # Predicciones mensuales
    predictions_df.to_pickle(output_path / "04_predictions_xgboost.pkl")

    # Equipos excluidos de la evaluación
    skipped_df.to_pickle(output_path / "04_skipped_xgboost.pkl")

    print("XGBoost validation results exported successfully.")

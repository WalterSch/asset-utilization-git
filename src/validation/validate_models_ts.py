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
    df_set = df[df["sigla"] == sigla].copy()
    df_set = df_set.sort_values("FECHA")

    # Información del equipo
    tipo = df_set["type"].iloc[0]
    medidor = df_set["medidor"].iloc[0]
    loc = df_set["loc"].iloc[0]

    # Eliminación de variables descriptivas
    df_set = df_set.drop(columns=["sigla", "medidor", "type", "loc"])

    # Features y target
    features = list(df_set.columns[1:21])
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

if not results_df.empty:
    predictions_df = pd.concat(predictions_list, ignore_index=True)

    results_df = results_df.sort_values("error_absoluto_pct", ascending=True)

    print(results_df.head(10))
else:
    print("No existen equipos con historial suficiente.")

plt.figure(figsize=(10, 5))
plt.hist(results_df[results_df["type"] == "FURGON PESAJE"]["diferencia"], bins=30)
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Error")
plt.ylabel("Frecuencia")
plt.title("Distribución de errores")
plt.show()

results_df.to_excel("../../data/interim/validate_results.xlsx")


results = pd.DataFrame(
    {
        "real": results_df[results_df["type"] == "CARGADOR FRONTAL"]["uso_real"],
        "pred": results_df[results_df["type"] == "CARGADOR FRONTAL"]["uso_predicho"],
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

result_df_hr = results_df[results_df["medidor"] == "HOROMET"]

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

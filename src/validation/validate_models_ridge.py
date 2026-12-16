# Libraries
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df_hr = pd.read_pickle("../../data/interim/03_data_features_hr.pkl")

df_km = pd.read_pickle("../../data/interim/03_data_features_km.pkl")

# --------------------------------------------------------------
# Feature definition
# --------------------------------------------------------------

numeric_features = [
    "type_loc_mean_usage",
    "uso_anual",
    "uso_t_2",
    "media_3_anos",
    "media_2_anos",
    "dias_t_1",
    "uso_t_3",
    "uso_t_1",
    "dias_utilizados",
    "uso_promedio",
]

label = "target"

# Último año calendario completo
last_complete_year = pd.Timestamp.today().year - 1

# --------------------------------------------------------------
# Ridge validation function
# --------------------------------------------------------------


def validate_ridge(df, medidor):

    df_set = df.copy()

    df_set["bit-year"] = df_set["bit-year"].astype(int)

    df_set = df_set.replace([np.inf, -np.inf], np.nan)

    df_set = df_set.dropna(subset=numeric_features + [label])

    results = []

    years = sorted(df_set["bit-year"].unique())

    # ----------------------------------------------------------
    # Historical backtesting
    # ----------------------------------------------------------

    for ano_corte in years:
        target_year = ano_corte + 1

        # Excluir años que todavía no han finalizado
        if target_year > last_complete_year:
            continue

        # División cronológica
        train_df = df_set[df_set["bit-year"] < ano_corte].copy()

        test_df = df_set[df_set["bit-year"] == ano_corte].copy()

        if train_df.empty or test_df.empty:
            continue

        print(f"Evaluando {medidor} | Año objetivo: {target_year}")

        # ------------------------------------------------------
        # Features and target
        # ------------------------------------------------------

        X_train = train_df[numeric_features]
        y_train = train_df[label]

        X_test = test_df[numeric_features]
        y_test = test_df[label]

        # ------------------------------------------------------
        # Model training
        # ------------------------------------------------------

        reg = Ridge(alpha=1.0, solver="lsqr")

        reg.fit(X_train, y_train)

        # ------------------------------------------------------
        # Making predictions
        # ------------------------------------------------------

        predictions = reg.predict(X_test)

        # Evitar predicciones negativas
        predictions = np.maximum(0, predictions)

        # ------------------------------------------------------
        # Individual asset validation
        # ------------------------------------------------------

        id_columns = [
            col
            for col in ["activo", "sigla", "type", "loc", "medidor", "bit-year"]
            if col in test_df.columns
        ]

        result = test_df[id_columns].copy()

        result["medidor"] = medidor

        result["model"] = "Ridge"

        result["target_year"] = target_year

        result["forecast_origin"] = pd.Timestamp(f"{ano_corte}-12-31")

        result["uso_real"] = y_test.to_numpy()

        result["uso_predicho"] = predictions

        results.append(result)

    # ----------------------------------------------------------
    # Consolidation
    # ----------------------------------------------------------

    if not results:
        raise ValueError(f"No existen resultados válidos para {medidor}")

    results_df = pd.concat(results, ignore_index=True)

    # ----------------------------------------------------------
    # Error calculation
    # ----------------------------------------------------------

    results_df["diferencia"] = results_df["uso_real"] - results_df["uso_predicho"]

    results_df["residual"] = results_df["diferencia"]

    results_df["error_absoluto"] = results_df["diferencia"].abs()

    results_df["desviacion_pct"] = (
        results_df["diferencia"].div(results_df["uso_real"].replace(0, np.nan)).mul(100)
    )

    results_df["error_absoluto_pct"] = results_df["desviacion_pct"].abs()

    return results_df


# --------------------------------------------------------------
# Independent model validation
# --------------------------------------------------------------

results_df_hr = validate_ridge(df_hr, medidor="HOROMET")

results_df_km = validate_ridge(df_km, medidor="ODOMKM")

# --------------------------------------------------------------
# Consolidation of results
# --------------------------------------------------------------

results_df = pd.concat([results_df_hr, results_df_km], ignore_index=True)

results_df = results_df.sort_values(["medidor", "activo", "target_year"]).reset_index(
    drop=True
)

# --------------------------------------------------------------
# Global performance by meter and year
# --------------------------------------------------------------

for (medidor, year), group in results_df.groupby(["medidor", "target_year"]):
    y_test = group["uso_real"]
    predictions = group["uso_predicho"]

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    r2 = (
        r2_score(y_test, predictions)
        if len(group) > 1 and y_test.nunique() > 1
        else np.nan
    )

    wape = (
        100 * group["error_absoluto"].sum() / group["uso_real"].abs().sum()
        if group["uso_real"].abs().sum() > 0
        else np.nan
    )

    print(f"\nPerformance | {medidor} | {year}")
    print(f"Activos : {group['activo'].nunique()}")
    print(f"MAE     : {mae:,.2f}")
    print(f"RMSE    : {rmse:,.2f}")
    print(f"R²      : {r2:.4f}")
    print(f"WAPE    : {wape:.2f}%")

# --------------------------------------------------------------
# Export validation results
# --------------------------------------------------------------

results_df.to_pickle("../../data/processed/04_validation_ridge.pkl")

print("\nRidge validation results exported successfully.")

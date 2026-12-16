# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# --------------------------------------------------------------
# Load validation results
# --------------------------------------------------------------

ridge = pd.read_pickle("../../data/processed/04_validation_ridge.pkl")

xgb = pd.read_pickle("../../data/processed/04_predictions_xgboost.pkl")

# --------------------------------------------------------------
# XGBoost - Annual aggregation
# --------------------------------------------------------------

xgb["target_date"] = pd.to_datetime(xgb["FECHA"]) + pd.offsets.MonthEnd(1)

xgb["target_year"] = xgb["target_date"].dt.year

xgb_annual = (
    xgb.groupby(["activo", "medidor", "target_year"])
    .agg(
        sigla=("sigla", "first"),
        uso_real=("target", "sum"),
        uso_predicho=("predictions", "sum"),
        meses=("target_date", "nunique"),
        registros=("target_date", "size"),
    )
    .reset_index()
)
"""
# Conservar únicamente años completos sin meses duplicados
xgb_annual = xgb_annual[
    (xgb_annual["meses"] == 12) & (xgb_annual["registros"] == 12)
].copy()
"""
# --------------------------------------------------------------
# Merge validation results
# --------------------------------------------------------------


comparison = pd.merge(
    ridge,
    xgb_annual,
    on=["activo", "medidor"],
    suffixes=("_ridge", "_xgb"),
    how="inner",
    validate="one_to_one",
)

"""
# Verificar que ambos modelos tengan el mismo uso real
comparison = comparison[
    np.isclose(comparison["uso_real_ridge"], comparison["uso_real_xgb"])
].copy()
"""
# --------------------------------------------------------------
# Absolute error
# --------------------------------------------------------------

comparison["error_ridge"] = (
    comparison["uso_real_ridge"] - comparison["uso_predicho_ridge"]
).abs()

comparison["error_xgb"] = (
    comparison["uso_real_xgb"] - comparison["uso_predicho_xgb"]
).abs()

# --------------------------------------------------------------
# Absolute percentage error
# --------------------------------------------------------------

comparison["error_pct_ridge"] = (
    comparison["error_ridge"] / comparison["uso_real_ridge"].abs().replace(0, np.nan)
) * 100

comparison["error_pct_xgb"] = (
    comparison["error_xgb"] / comparison["uso_real_xgb"].abs().replace(0, np.nan)
) * 100

# --------------------------------------------------------------
# Best model by asset
# --------------------------------------------------------------

comparison["best_model"] = np.select(
    [
        np.isclose(comparison["error_ridge"], comparison["error_xgb"]),
        comparison["error_ridge"] < comparison["error_xgb"],
        comparison["error_xgb"] < comparison["error_ridge"],
    ],
    ["Empate", "Ridge", "XGBoost"],
    default="No evaluado",
)

# Diferencia entre errores absolutos
comparison["error_difference"] = comparison["error_ridge"] - comparison["error_xgb"]

# --------------------------------------------------------------
# Final dataframe
# --------------------------------------------------------------

comparison = comparison[
    [
        "activo",
        "medidor",
        "uso_real_ridge",
        "uso_predicho_ridge",
        "uso_predicho_xgb",
        "error_ridge",
        "error_xgb",
        "error_pct_ridge",
        "error_pct_xgb",
        "error_difference",
        "best_model",
    ]
].rename(columns={"uso_real_ridge": "uso_real"})

comparison = comparison.sort_values("activo")
comparison = comparison.reset_index(drop=True)

print(comparison)

# --------------------------------------------------------------
# Model comparison summary
# --------------------------------------------------------------

summary = pd.crosstab(comparison["medidor"], comparison["best_model"])

print(summary)

# --------------------------------------------------------------
# Cumulative error distribution
# --------------------------------------------------------------

for medidor, group in comparison.groupby("medidor"):
    plt.figure(figsize=(12, 5))

    sns.ecdfplot(
        data=group,
        x="error_pct_ridge",
        label="Ridge",
        color="steelblue",
        linewidth=2,
    )

    sns.ecdfplot(
        data=group,
        x="error_pct_xgb",
        label="XGBoost",
        color="seagreen",
        linewidth=2,
    )

    for threshold in [10, 20, 30]:
        plt.axvline(
            threshold,
            color="gray",
            linestyle="--",
            alpha=0.6,
        )

    plt.xlabel("Error porcentual absoluto (%)")
    plt.ylabel("Proporción acumulada de activos")
    plt.title(f"Cumulative Error Distribution - {medidor}")
    plt.xlim(0, 100)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.show()

# --------------------------------------------------------------
# Error difference by asset
# --------------------------------------------------------------

for medidor, group in comparison.groupby("medidor"):
    plot_df = group.copy()

    plot_df["abs_difference"] = plot_df["error_difference"].abs()

    plot_df = plot_df.nlargest(20, "abs_difference").sort_values("error_difference")

    if plot_df.empty:
        continue

    colors = np.where(
        plot_df["error_difference"] > 0,
        "seagreen",
        "steelblue",
    )

    unit = "h" if medidor == "HOROMET" else "km"

    plt.figure(figsize=(12, 8))

    plt.barh(
        plot_df["activo"].astype(str),
        plot_df["error_difference"],
        color=colors,
    )

    plt.axvline(0, color="black", linewidth=1)

    plt.xlabel(f"Error Ridge - Error XGBoost ({unit})")
    plt.ylabel("Activo")
    plt.title(f"Model Error Difference - {medidor}")
    plt.tight_layout()
    plt.show()

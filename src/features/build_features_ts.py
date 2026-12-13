# Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------------------------------------------
# LOAD DATA, TARGET = uso del año siguiente
# --------------------------------------------------------------

# VISUALIZATION
print("Cargando dataset...")

df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenets.pkl")

df = df.dropna()
df.info()

print(f"Total numbers of unique days in dataset: {df.index.nunique()}")
print(f"Total numbers of days in dataset: {len(df.index)}")

# Plotting distributions
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100

set_df = df[
    (df["type"] == "MOTONIVELADORA")
    | (df["type"] == "RETROEXCAVADORA")
    | (df["type"] == "CARGADOR FRONTAL")
    | (df["type"] == "RODRILLO VIBRATORIO UN TAMBOR")
    | (df["type"] == "EXCAVADORA ORUGA")
    | (df["type"] == "BULLDOZER ORUGA")
]

set_df[["delta"] + ["type"]].boxplot(by="type", figsize=(60, 10), layout=(1, 3))

set_df = df[
    (df["type"] == "CAMIONETA")
    | (df["type"] == "CAMION TOLVA")
    | (df["type"] == "CAMION PLANO")
    | (df["type"] == "CAMION ALJIBE")
    | (df["type"] == "CAMION GRUA")
    | (df["type"] == "FURGON PESAJE")
]

set_df[["delta"] + ["type"]].boxplot(by="type", figsize=(60, 10), layout=(1, 3))


# Equipos con mayores registros
df.reset_index().groupby("sigla")["FECHA"].count().reset_index().sort_values(
    "FECHA", ascending=False
).head(50)

# import logging
# logging.getLogger().setLevel(logging.CRITICAL)

# plotting an asset
df_aux = df[df["sigla"] == "4D-MMKO-493"].reset_index()
df_aux = df_aux[df_aux["bit-year"] == "2025"].reset_index()

fig, ax = plt.subplots()
sns.lineplot(data=df_aux, x="FECHA", y="delta")
ax.tick_params(axis="x", rotation=90)

df["FECHA_aux"] = df.index

# monthly order volume
sampling = {
    "sigla": "last",
    "medidor": "last",
    "ini": "first",
    "fin": "last",
    "region": "last",
    "bit-year": "last",
    "set": "last",
    "type": "last",
    "loc": "last",
    "year": "last",
    "ulectura": "last",
    "delta": "sum",
    "FECHA_aux": "nunique",
}

df_resampled = (
    df.groupby([pd.Grouper(freq="ME"), "activo"]).agg(sampling).dropna().reset_index()
)

df_resampled = df_resampled.rename(columns={"FECHA_aux": "dias"})


# --------------------------------------------------------------
# SAMPLING
# --------------------------------------------------------------

# distribution month
set_df = df_resampled[
    (df_resampled["type"] == "MOTONIVELADORA")
    | (df_resampled["type"] == "RETROEXCAVADORA")
    | (df_resampled["type"] == "CARGADOR FRONTAL")
    | (df_resampled["type"] == "RODRILLO VIBRATORIO UN TAMBOR")
    | (df_resampled["type"] == "EXCAVADORA ORUGA")
    | (df_resampled["type"] == "BULLDOZER ORUGA")
]

set_df[["delta"] + ["type"]].boxplot(by="type", figsize=(60, 10), layout=(1, 3))

set_df = df_resampled[
    (df_resampled["type"] == "CAMIONETA")
    | (df_resampled["type"] == "CAMION TOLVA")
    | (df_resampled["type"] == "CAMION PLANO")
    | (df_resampled["type"] == "CAMION ALJIBE")
    | (df_resampled["type"] == "CAMION GRUA")
    | (df_resampled["type"] == "STATION WAGON")
]

set_df[["delta"] + ["type"]].boxplot(by="type", figsize=(60, 10), layout=(1, 3))

# tabla uso promedio por tipología y región
mean_df = pd.pivot_table(
    df_resampled,
    values="delta",
    index="type",
    columns="region",
    aggfunc=lambda x: x.mean(),
)

std_df = pd.pivot_table(
    df_resampled,
    values="delta",
    index="type",
    columns="region",
    aggfunc=lambda x: x.std(),
)

mean_df.to_excel("../../reports/delta_promedio_mensual_tipo_region.xlsx")


# Rango completo de meses
def complete_months(group):

    group = group.sort_values("FECHA")

    activo = group["activo"].iloc[0]

    full_dates = pd.date_range(
        start=group["FECHA"].min(), end=group["FECHA"].max(), freq="ME"
    )

    group = (
        group.set_index("FECHA").reindex(full_dates).rename_axis("FECHA").reset_index()
    )

    group["activo"] = activo

    return group


df_resampled = pd.concat(
    [complete_months(group) for _, group in df_resampled.groupby("activo")],
    ignore_index=True,
)

# Fill na
# edad
df_resampled = pd.merge(
    left=df_resampled,
    right=df_resampled.groupby("activo")["year"].last().reset_index(),
    how="left",
    left_on="activo",
    right_on="activo",
)
del df_resampled["year_x"]
df_resampled = df_resampled.rename(columns={"year_y": "year"})
df_resampled["bit-year"] = df_resampled["FECHA"].dt.year
df_resampled["edad"] = pd.to_numeric(df_resampled["bit-year"]) - df_resampled["year"]

# medidor
df_resampled = pd.merge(
    left=df_resampled,
    right=df_resampled.groupby("activo")["medidor"].last().reset_index(),
    how="left",
    left_on="activo",
    right_on="activo",
)
del df_resampled["medidor_x"]
df_resampled = df_resampled.rename(columns={"medidor_y": "medidor"})

# loc
df_resampled = pd.merge(
    left=df_resampled,
    right=df_resampled.groupby("activo")["loc"].last().reset_index(),
    how="left",
    left_on="activo",
    right_on="activo",
)
del df_resampled["loc_x"]
df_resampled = df_resampled.rename(columns={"loc_y": "loc"})

# type
df_resampled = pd.merge(
    left=df_resampled,
    right=df_resampled.groupby("activo")["type"].last().reset_index(),
    how="left",
    left_on="activo",
    right_on="activo",
)
del df_resampled["type_x"]
df_resampled = df_resampled.rename(columns={"type_y": "type"})

# delta
df_resampled["delta"] = df_resampled["delta"].fillna(0)

# dias
df_resampled["dias"] = df_resampled["dias"].fillna(0)

# promedio delta anual
anual_mean_df = pd.pivot_table(
    df_resampled,
    values="delta",
    index="type",
    columns="region",
    aggfunc=lambda x: x.mean() * 12,
)

anual_mean_df.to_excel("../../reports/delta_promedio_anual_tipo_region.xlsx")

# promedio delta anual
anual_mean_sigla_df = pd.pivot_table(
    df_resampled,
    values="delta",
    index="activo",
    columns="bit-year",
    aggfunc=lambda x: x.mean() * 12,
)

anual_mean_sigla_df.to_excel("../../reports/delta_promedio_anual_sigla_ano.xlsx")

# sigla
df_resampled = pd.merge(
    left=df_resampled,
    right=df_resampled.groupby("activo")["sigla"].last().reset_index(),
    how="left",
    left_on="activo",
    right_on="activo",
)

del df_resampled["sigla_x"]
df_resampled = df_resampled.rename(columns={"sigla_y": "sigla"})

# del df_resampled["activo"]
del df_resampled["ini"]
del df_resampled["fin"]
del df_resampled["region"]
del df_resampled["bit-year"]
del df_resampled["set"]
del df_resampled["year"]
del df_resampled["ulectura"]

# Visualiza un activo
df_aux = df_resampled[df_resampled["sigla"] == "5F-CPFR-1174"].reset_index()
plt.rcParams.update({"figure.figsize": (17, 3), "figure.dpi": 300})
fig, ax = plt.subplots()
sns.lineplot(data=df_aux, x="FECHA", y="delta")
ax.tick_params(axis="x", rotation=90)

# Calendar Features: enero ≈ diciembre; mejor que un número entero.
df_resampled["month"] = df_resampled["FECHA"].dt.month
df_resampled["quarter"] = df_resampled["FECHA"].dt.quarter
df_resampled["year_feature"] = df_resampled["FECHA"].dt.year

# Features cíclicas
df_resampled["month_sin"] = np.sin(2 * np.pi * df_resampled["month"] / 12)
df_resampled["month_cos"] = np.cos(2 * np.pi * df_resampled["month"] / 12)

# Ordenamiento temporal
df_resampled = df_resampled.sort_values(["sigla", "FECHA"]).reset_index(drop=True)

# Lag Features
lags = [1, 2, 3, 6, 12]

for lag in lags:
    df_resampled[f"lag_{lag}"] = df_resampled.groupby("sigla")["delta"].shift(lag)

# Lag Days
for lag in lags:
    df_resampled[f"lag_days_{lag}"] = df_resampled.groupby("sigla")["dias"].shift(lag)

# Rolling Means Features
for rolling in [2, 3, 6, 12]:
    df_resampled[f"rolling_mean_{rolling}"] = df_resampled.groupby("sigla")[
        "delta"
    ].transform(lambda x: x.shift(1).rolling(rolling).mean())

# Rolling Std Features
for std in [3, 6, 12]:
    df_resampled[f"rolling_std_{std}"] = df_resampled.groupby("sigla")[
        "delta"
    ].transform(lambda x: x.shift(1).rolling(std).std())

# --------------------------------------------------------------
# TARGETS
# --------------------------------------------------------------

# Target: utilización del mes siguiente
df_resampled["target"] = df_resampled.groupby("sigla")["delta"].shift(-1)

# Target: días del mes siguiente
df_resampled["target_days"] = df_resampled.groupby("sigla")["dias"].shift(-1)

# Fecha del período objetivo
df_resampled["target_date"] = df_resampled["FECHA"] + pd.offsets.MonthEnd(1)

# --------------------------------------------------------------
# EXPORT
# --------------------------------------------------------------

# Dataset completo para entrenamiento e inferencia
df_resampled.to_pickle("../../data/interim/03_data_features_ts.pkl")

df_resampled.to_csv("../../data/interim/03_data_features_ts.csv", index=False)

# ==============================================================
# Feature Engineering para Análisis de Utilización de Flota
# ==============================================================
#
# Objetivo:
# Construir atributos para:
#
# - Predicción de horas futuras
# - Predicción de kilómetros futuros
#
# ==============================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

import matplotlib.pyplot as plt

# --------------------------------------------------------------
# LOAD DATA, TARGET = uso del año siguiente
# --------------------------------------------------------------

print("Cargando dataset...")

df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenets.pkl")

df = df.dropna()
df.info()

# --------------------------------------------------------------
# Agregacion inicial: km
# --------------------------------------------------------------

print("Agregación inicial...")
annual = df.groupby(["activo", "bit-year"], as_index=False).agg(
    uso_anual=("delta", "sum"),
    dias_utilizados=("delta", lambda x: (x > 0).sum()),
    uso_promedio=("delta", "mean"),
    uso_std=("delta", "std"),
    uso_max=("delta", "max"),
    med_ini=("ini", "min"),
    med_fin=("fin", "max"),
)

annual["log_med_ini"] = np.log1p(annual["med_ini"])
annual["log_med_fin"] = np.log1p(annual["med_fin"])
del annual["med_ini"]
del annual["med_fin"]

# --------------------------------------------------------------
# Features del equipo
# --------------------------------------------------------------
print("Features del equipo...")
# Edad
year = df.groupby("activo")["year"].max().reset_index()
annual = pd.merge(
    left=annual, right=year, how="left", left_on="activo", right_on="activo"
)
annual["edad"] = annual["bit-year"].astype(int) - annual["year"].astype(int)
annual = annual.dropna()
annual = annual[annual["edad"] >= 0]
del annual["year"]

# location
loc = df.groupby("activo")["loc"].last().reset_index()
annual = pd.merge(
    left=annual, right=loc, how="left", left_on="activo", right_on="activo"
)
annual = annual.dropna()

# type
types = df.groupby("activo")["type"].last().reset_index()
annual = pd.merge(
    left=annual, right=types, how="left", left_on="activo", right_on="activo"
)
annual = annual.dropna()

# --------------------------------------------------------------
# Uso promedio por tipología en la provincia
# --------------------------------------------------------------
type_loc_df = annual.groupby(["type", "loc"])["uso_anual"].mean().reset_index()
annual = pd.merge(
    left=annual,
    right=type_loc_df,
    how="left",
    left_on=["type", "loc"],
    right_on=["type", "loc"],
)
annual = annual.rename(
    columns={"uso_anual_x": "uso_anual", "uso_anual_y": "type_loc_mean_usage"}
)

# --------------------------------------------------------------
# Uso promedio histórico de la tipología
# --------------------------------------------------------------
type_df = annual.groupby("type")["uso_anual"].mean().reset_index()
annual = pd.merge(
    left=annual, right=type_df, how="left", left_on="type", right_on="type"
)
annual = annual.rename(
    columns={"uso_anual_x": "uso_anual", "uso_anual_y": "type_mean_usage"}
)

# --------------------------------------------------------------
# Historial de utilización
# --------------------------------------------------------------
print("Historial de utilización...")

annual = annual.sort_values(["activo", "bit-year"])

# Uso años anteriores
annual["uso_t_1"] = annual.groupby("activo")["uso_anual"].shift(1)
annual["uso_t_2"] = annual.groupby("activo")["uso_anual"].shift(2)
annual["uso_t_3"] = annual.groupby("activo")["uso_anual"].shift(3)

# Días utilizados años anteriores
annual["dias_t_1"] = annual.groupby("activo")["dias_utilizados"].shift(1)
annual["dias_t_2"] = annual.groupby("activo")["dias_utilizados"].shift(2)
annual["dias_t_3"] = annual.groupby("activo")["dias_utilizados"].shift(3)

# --------------------------------------------------------------
# Promedios móviles
# --------------------------------------------------------------
print("Promedios móviles...")

annual["media_2_anos"] = annual.groupby("activo")["uso_anual"].transform(
    lambda x: x.shift(1).rolling(2).mean()
)
annual["media_3_anos"] = annual.groupby("activo")["uso_anual"].transform(
    lambda x: x.shift(1).rolling(3).mean()
)

# --------------------------------------------------------------
# Tendencias
# --------------------------------------------------------------
print("Tendencias...")

annual["trend_1"] = annual["uso_t_1"] - annual["uso_t_2"]
annual["trend_2"] = annual["uso_t_1"] - annual["media_3_anos"]

# --------------------------------------------------------------
# Variación porcentual
# --------------------------------------------------------------
print("Variación porcentual...")
annual["growth_pct"] = annual["uso_t_1"] / annual["uso_t_2"] - 1

# --------------------------------------------------------------
# Estabilidad histórica
# --------------------------------------------------------------
print("Estabilidad histórica...")
annual["std_2_anos"] = annual.groupby("activo")["uso_anual"].transform(
    lambda x: x.shift(1).rolling(2).std()
)
annual["std_3_anos"] = annual.groupby("activo")["uso_anual"].transform(
    lambda x: x.shift(1).rolling(3).std()
)

# --------------------------------------------------------------
# Intensidad operacional
# --------------------------------------------------------------
print("Intensidad operacional...")
annual["uso_por_dia"] = annual["uso_anual"] / annual["dias_utilizados"]

# --------------------------------------------------------------
# Ranking
# --------------------------------------------------------------
print("Ranking...")
annual["uso_vs_media"] = annual["uso_t_1"] / annual["media_3_anos"]

# --------------------------------------------------------------
# Separar por odómetro/horómetro
# --------------------------------------------------------------
med = df.groupby("activo")["medidor"].max().reset_index()
annual = pd.merge(
    left=annual, right=med, how="left", left_on="activo", right_on="activo"
)

# --------------------------------------------------------------
# Target
# --------------------------------------------------------------
annual["target"] = annual.groupby("activo")["uso_anual"].shift(-1)

annual_hr = annual[annual["medidor"] == "HOROMET"]
annual_km = annual[annual["medidor"] == "ODOMKM"]

# --------------------------------------------------------------
# Export
# --------------------------------------------------------------

annual_hr.to_pickle("../../data/interim/03_data_features_hr.pkl")
annual_hr.to_csv("../../data/interim/03_data_features_hr.csv")

annual_km.to_pickle("../../data/interim/03_data_features_km.pkl")
annual_km.to_csv("../../data/interim/03_data_features_km.csv")

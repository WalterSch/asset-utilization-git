import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# --------------------------------------------------------------
# FEATURE GROUPS
# --------------------------------------------------------------

FEATURE_GROUPS = {
    "current_usage": ["delta"],
    "current_days": ["dias"],
    "asset": ["edad"],
    "calendar": ["month", "quarter", "year_feature"],
    "cyclical": ["month_sin", "month_cos"],
    "lag_usage": ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12"],
    "lag_days": ["lag_days_1", "lag_days_2", "lag_days_3", "lag_days_6", "lag_days_12"],
    "rolling_mean": [
        "rolling_mean_2",
        "rolling_mean_3",
        "rolling_mean_6",
        "rolling_mean_12",
    ],
    "rolling_std": ["rolling_std_3", "rolling_std_6", "rolling_std_12"],
}

FEATURES = [feature for group in FEATURE_GROUPS.values() for feature in group]

TARGET_USAGE = "target"
TARGET_DAYS = "target_days"

# --------------------------------------------------------------
# LOAD DATA
# --------------------------------------------------------------

# Load data
df = pd.read_pickle("../../data/interim/03_data_features_ts.pkl")

# Seleccionar activo
sigla = "16N-KDMA-1565"

df_set = df[df["sigla"] == sigla].sort_values("FECHA").copy()

# Conservar observaciones con targets conocidos
df_set = df_set.dropna(subset=["target", "target_days"])

# Períodos de experimentación
train_df = df_set[df_set["target_date"] < "2025-01-01"]

valid_df = df_set[
    (df_set["target_date"] >= "2025-01-01") & (df_set["target_date"] < "2026-01-01")
]

test_df = df_set[df_set["target_date"] >= "2026-01-01"]

# --------------------------------------------------------------
# MODEL PARAMETERS
# --------------------------------------------------------------

PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "max_depth": 3,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "importance_type": "gain",
    "random_state": 42,
    "n_jobs": 1,
}

# --------------------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------------------

importance_results = []

for target in ["target", "target_days"]:
    X_train = train_df[FEATURES]
    y_train = train_df[target]

    model = XGBRegressor(**PARAMS)

    model.fit(X_train, y_train)

    importance_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": model.feature_importances_,
            "target": target,
        }
    )

    importance_results.append(importance_df)

importance_df = pd.concat(importance_results, ignore_index=True)

# --------------------------------------------------------------
# VISUALIZATION
# --------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(18, 10))

for ax, target in zip(axes, ["target", "target_days"]):
    plot_df = importance_df[importance_df["target"] == target].sort_values(
        "importance", ascending=False
    )

    sns.barplot(data=plot_df, x="importance", y="feature", ax=ax)

    ax.set_title(f"Feature Importance: {target}")

plt.tight_layout()
plt.show()

# --------------------------------------------------------------
# PERMUTATION
# --------------------------------------------------------------

permutation_results = []

for target in ["target", "target_days"]:
    X_train = train_df[FEATURES]
    y_train = train_df[target]

    X_valid = valid_df[FEATURES]
    y_valid = valid_df[target]

    model = XGBRegressor(**PARAMS)
    model.fit(X_train, y_train)

    result = permutation_importance(
        model,
        X_valid,
        y_valid,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=42,
        n_jobs=-1,
    )

    result_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "target": target,
        }
    )

    permutation_results.append(result_df)

permutation_df = pd.concat(permutation_results, ignore_index=True)

print(
    permutation_df.sort_values(["target", "importance_mean"], ascending=[True, False])
)

# --------------------------------------------------------------
# FEATURE SETS
# --------------------------------------------------------------

feature_sets = {"All Features": FEATURES}

for group_name, group_features in FEATURE_GROUPS.items():
    feature_sets[f"Without {group_name}"] = [
        feature for feature in FEATURES if feature not in group_features
    ]

# --------------------------------------------------------------
# TRAINING AND EVALUATION
# --------------------------------------------------------------

results = []

for target in ["target", "target_days"]:
    for experiment, selected_features in feature_sets.items():
        X_train = train_df[selected_features]
        y_train = train_df[target]

        X_valid = valid_df[selected_features]
        y_valid = valid_df[target]

        model = XGBRegressor(**PARAMS)
        model.fit(X_train, y_train)

        predictions = model.predict(X_valid)

        mae = mean_absolute_error(y_valid, predictions)

        rmse = np.sqrt(mean_squared_error(y_valid, predictions))

        results.append(
            {
                "target": target,
                "experiment": experiment,
                "n_features": len(selected_features),
                "MAE": mae,
                "RMSE": rmse,
            }
        )

results_df = pd.DataFrame(results)

# Comparar contra el modelo completo
baseline = results_df[results_df["experiment"] == "All Features"].set_index("target")[
    "MAE"
]

results_df["MAE_full_model"] = results_df["target"].map(baseline)

results_df["delta_MAE"] = results_df["MAE"] - results_df["MAE_full_model"]

results_df = results_df.sort_values(["target", "MAE"])

print(results_df)

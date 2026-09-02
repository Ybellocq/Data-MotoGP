# -*- coding: utf-8 -*-
"""
Exercice MotoGP — pipeline complet de data science.

Le but est de montrer la logique de travail d'un data scientist sur une série
temporelle de télémétrie : nettoyage, anomalies, feature engineering,
modélisation et recommandations métier.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)

SEED = 42
np.random.seed(SEED)


def load_data():
    train = pd.read_csv(DATA_DIR / "telemetrie_entrainement.csv")
    test = pd.read_csv(DATA_DIR / "telemetrie_test.csv")
    return train, test


def clean_missing_values(df):
    """On garde la logique temporelle d'un tour : interpolation par lap.
    Les séries sont corrélées dans le temps, donc un dropna aveugle supprimerait
    de l'information utile et casserait des séquences de course.

    Le point important : time_s est numérique, pas DatetimeIndex, donc on utilise
    une interpolation linéaire sur le temps trié du tour, pas method='time'.
    """
    df = df.sort_values(["lap_id", "time_s"]).copy()
    cols_for_interp = [
        "throttle_pct",
        "lean_deg",
        "rpm",
    ]
    for col in cols_for_interp:
        if col in df.columns:
            df[col] = (
                df.groupby("lap_id")[col]
                .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
            )

    for col in ["tire_temp_front", "tire_temp_rear"]:
        if col in df.columns:
            df[col] = (
                df.groupby("lap_id")[col]
                .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
            )

    remaining = df.columns[df.isna().any()].tolist()
    for col in remaining:
        if col in df.columns and df[col].notna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def detect_outliers(df):
    """Détection robuste via IQR, adaptée aux séries temporelles et aux capteurs.
    On ne cherche pas à supprimer tous les points extrêmes, mais à repérer les
    valeurs franchement incohérentes avec le reste du tour.
    """
    features = [
        "speed_kmh",
        "throttle_pct",
        "lean_deg",
        "rpm",
        "tire_temp_front",
        "tire_temp_rear",
    ]
    rows = []
    for col in features:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        rows.append(
            {
                "colonne": col,
                "q1": q1,
                "q3": q3,
                "lower": lower,
                "upper": upper,
                "count": int(mask.sum()),
            }
        )
    return pd.DataFrame(rows)


def generate_time_features(df):
    """Variables de physique et de télémétrie utiles pour la prédiction."""
    df = df.sort_values(["lap_id", "time_s"]).copy()
    df["speed_lean_interaction"] = df["speed_kmh"] * df["lean_deg"]
    df["speed_rpm_interaction"] = df["speed_kmh"] * df["rpm"]
    df["accel_kmh_s"] = df.groupby("lap_id")["speed_kmh"].diff().fillna(0.0) / df.groupby("lap_id")["time_s"].diff().replace(0, np.nan).fillna(1.0)
    df["decel_kmh_s"] = -df["accel_kmh_s"]
    return df


def build_lap_aggregates(df):
    """Agrégats par tour : on synthétise la performance et le comportement du tour.
    Sur le test, la cible lap_time n'existe pas ; on construit donc les features
    sans dépendre de colonnes absentes.
    """
    agg_dict = {
        "air_temp_mean": ("air_temp_c", "mean"),
        "mean_speed": ("speed_kmh", "mean"),
        "median_speed": ("speed_kmh", "median"),
        "max_speed": ("speed_kmh", "max"),
        "std_speed": ("speed_kmh", "std"),
        "mean_throttle": ("throttle_pct", "mean"),
        "std_throttle": ("throttle_pct", "std"),
        "max_throttle": ("throttle_pct", "max"),
        "brake_ratio": ("brake", "mean"),
        "mean_lean": ("lean_deg", "mean"),
        "max_lean": ("lean_deg", "max"),
        "mean_rpm": ("rpm", "mean"),
        "std_rpm": ("rpm", "std"),
        "speed_lean_mean": ("speed_lean_interaction", "mean"),
        "speed_lean_max": ("speed_lean_interaction", "max"),
        "accel_mean": ("accel_kmh_s", "mean"),
        "decel_mean": ("decel_kmh_s", "mean"),
    }
    if "lap_time" in df.columns:
        agg_dict["lap_time"] = ("lap_time", "first")
    if "tire_temp_front" in df.columns:
        agg_dict["mean_front_temp"] = ("tire_temp_front", "mean")
    if "tire_temp_rear" in df.columns:
        agg_dict["mean_rear_temp"] = ("tire_temp_rear", "mean")
        agg_dict["max_rear_temp"] = ("tire_temp_rear", "max")

    lap = df.groupby("lap_id").agg(**agg_dict).reset_index()

    if "lap_time" in lap.columns:
        lap["fast_lap"] = (lap["lap_time"] < lap["lap_time"].median()).astype(int)
    return lap


def plot_speed_profile(df, output_path):
    profile = (
        df.groupby("track_pos", as_index=False)["speed_kmh"]
        .mean()
        .sort_values("track_pos")
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(profile["track_pos"], profile["speed_kmh"], color="tab:blue", linewidth=2)
    ax.set_title("Profil de vitesse moyen sur un tour")
    ax.set_xlabel("Position sur le circuit (track_pos)")
    ax.set_ylabel("Vitesse moyenne (km/h)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_throttle_vs_lean(df, lap_id, output_path):
    sub = df[df["lap_id"] == lap_id].sort_values("time_s")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(sub["lean_deg"], sub["throttle_pct"], alpha=0.7, s=12, color="tab:orange")
    ax.set_title(f"Throttle vs lean angle — tour {lap_id}")
    ax.set_xlabel("Inclinaison (lean_deg)")
    ax.set_ylabel("Ouverture des gaz (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_rear_temp_by_lap(df, output_path):
    summary = df.groupby("lap_id")["tire_temp_rear"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(summary.index, summary.values, marker="o", linewidth=2, color="tab:red")
    ax.set_title("Température moyenne du pneu arrière par tour")
    ax.set_xlabel("lap_id")
    ax.set_ylabel("Température arrière moyenne (°C)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def fit_ridge_gradient_descent(X, y, lr=0.01, l2=1e-3, epochs=2000):
    """Régression linéaire from scratch avec descent de gradient et Ridge."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    X_design = np.column_stack([np.ones(len(X)), X])
    beta = np.zeros(X_design.shape[1], dtype=float)
    n = len(X)

    for _ in range(epochs):
        pred = X_design @ beta
        err = pred - y
        grad = (2.0 / n) * (X_design.T @ err)
        grad[1:] += 2.0 * l2 * beta[1:]
        beta -= lr * grad

    return beta


def predict_linear_model(beta, X):
    X = np.asarray(X, dtype=float)
    X_design = np.column_stack([np.ones(len(X)), X])
    return X_design @ beta


def regression_eval(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def main():
    train, test = load_data()
    print("Train:", train.shape)
    print("Test:", test.shape)
    print("\nValeurs manquantes avant nettoyage:")
    print(train.isna().sum().to_string())

    train = clean_missing_values(train.copy())
    test = clean_missing_values(test.copy())

    train = generate_time_features(train)
    test = generate_time_features(test)

    outliers = detect_outliers(train)
    print("\nOutliers IQR par canal:")
    print(outliers.to_string(index=False))

    plot_speed_profile(train, PLOTS_DIR / "speed_profile.png")
    plot_throttle_vs_lean(train, 1, PLOTS_DIR / "throttle_vs_lean_lap1.png")
    plot_rear_temp_by_lap(train, PLOTS_DIR / "rear_temp_by_lap.png")

    print("\nMoyennes de temp pneu arrière par tour:")
    print(train.groupby("lap_id")["tire_temp_rear"].mean().sort_index().to_string())

    # ---------------- Partie 3 : feature engineering ----------------
    lap_agg = build_lap_aggregates(train)
    print("\nExemple de features par tour:")
    print(lap_agg.head().to_string(index=False))

    # ---------------- Partie 4 : régression ----------------
    # On travaille sur les échantillons de télémétrie, avec split par tour pour
    # éviter les fuites d'information entre échantillons du même tour.
    raw_features = [
        "air_temp_c",
        "time_s",
        "track_pos",
        "speed_kmh",
        "throttle_pct",
        "brake",
        "lean_deg",
        "gear",
        "rpm",
        "speed_lean_interaction",
        "accel_kmh_s",
        "decel_kmh_s",
    ]

    laps = sorted(train["lap_id"].unique())
    train_laps = laps[:-3]
    val_laps = laps[-3:]

    X_train = train[train["lap_id"].isin(train_laps)][raw_features].copy()
    y_train = train[train["lap_id"].isin(train_laps)]["tire_temp_rear"].copy()
    X_val = train[train["lap_id"].isin(val_laps)][raw_features].copy()
    y_val = train[train["lap_id"].isin(val_laps)]["tire_temp_rear"].copy()

    # Normalisation avant descente de gradient
    mean = X_train.mean()
    std = X_train.std(ddof=0).replace(0, 1.0)
    X_train_std = (X_train - mean) / std
    X_val_std = (X_val - mean) / std

    beta = fit_ridge_gradient_descent(X_train_std.values, y_train.values, lr=0.01, l2=1e-3, epochs=2000)
    y_pred_train = predict_linear_model(beta, X_train_std.values)
    y_pred_val = predict_linear_model(beta, X_val_std.values)

    baseline_pred = np.full(len(y_val), y_train.mean())
    print("\nRégression : métriques sur validation par tour")
    print("Baseline moyen:", regression_eval(y_val.values, baseline_pred))
    print("From scratch ridge grad desc:", regression_eval(y_val.values, y_pred_val))

    sk_model = Ridge(alpha=1.0)
    sk_model.fit(X_train_std, y_train)
    y_pred_sk = sk_model.predict(X_val_std)
    print("Sklearn Ridge:", regression_eval(y_val.values, y_pred_sk))

    # ---------------- Partie 4 : classification ----------------
    feature_cols = [
        "mean_speed",
        "std_speed",
        "mean_throttle",
        "std_throttle",
        "max_throttle",
        "mean_lean",
        "max_lean",
        "brake_ratio",
        "mean_rpm",
        "std_rpm",
        "speed_lean_mean",
        "accel_mean",
        "decel_mean",
    ]

    X_lap_train = lap_agg[lap_agg["lap_id"].isin(train_laps)][feature_cols].copy()
    y_lap_train = lap_agg[lap_agg["lap_id"].isin(train_laps)]["fast_lap"].copy()
    X_lap_val = lap_agg[lap_agg["lap_id"].isin(val_laps)][feature_cols].copy()
    y_lap_val = lap_agg[lap_agg["lap_id"].isin(val_laps)]["fast_lap"].copy()

    scaler = (X_lap_train - X_lap_train.mean()) / X_lap_train.std(ddof=0).replace(0, 1.0)
    X_lap_train_std = scaler
    X_lap_val_std = (X_lap_val - X_lap_train.mean()) / X_lap_train.std(ddof=0).replace(0, 1.0)

    clf = LogisticRegression(max_iter=5000)
    clf.fit(X_lap_train_std, y_lap_train)
    pred_lap = clf.predict(X_lap_val_std)

    majority = y_lap_train.mode().iloc[0]
    baseline_pred_lap = np.full(len(y_lap_val), majority)
    print("\nClassification : métriques sur validation par tour")
    print("Baseline majorité:", accuracy_score(y_lap_val, baseline_pred_lap), f1_score(y_lap_val, baseline_pred_lap), confusion_matrix(y_lap_val, baseline_pred_lap))
    print("LogisticRegression:", accuracy_score(y_lap_val, pred_lap), f1_score(y_lap_val, pred_lap), confusion_matrix(y_lap_val, pred_lap))

    # ---------------- Prédictions sur le test ----------------
    test = clean_missing_values(test)
    test = generate_time_features(test)

    # Régression : prédiction par échantillon
    X_test = test[raw_features].copy()
    X_test_std = (X_test - mean) / std
    test["tire_temp_rear_pred"] = predict_linear_model(beta, X_test_std.values)

    pred_reg = test[["lap_id", "time_s", "tire_temp_rear_pred"]].copy()
    pred_reg.to_csv("predictions_regression.csv", index=False)

    # Classification : prédiction par tour
    lap_test = build_lap_aggregates(test)
    lap_test_std = (lap_test[feature_cols] - X_lap_train.mean()) / X_lap_train.std(ddof=0).replace(0, 1.0)
    lap_test["fast_lap_pred"] = clf.predict(lap_test_std)
    pred_class = lap_test[["lap_id", "fast_lap_pred"]].copy()
    pred_class.to_csv("predictions_classification.csv", index=False)

    print("\nFichiers exportés :")
    print("- predictions_regression.csv")
    print("- predictions_classification.csv")
    print("- plots/speed_profile.png")
    print("- plots/throttle_vs_lean_lap1.png")
    print("- plots/rear_temp_by_lap.png")


if __name__ == "__main__":
    main()

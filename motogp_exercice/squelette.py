# -*- coding: utf-8 -*-
"""
Squelette de départ — Exercice Data Scientist MotoGP.
Remplace les TODO, complète, et n'hésite pas à restructurer à ta guise.
"""

import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# ---------------------------------------------------------------- chargement
train = pd.read_csv(os.path.join(DATA_DIR, "telemetrie_entrainement.csv"))
test = pd.read_csv(os.path.join(DATA_DIR, "telemetrie_test.csv"))

print("Train :", train.shape)
print("Test  :", test.shape)
print("\n--- Aperçu train ---")
print(train.head())
print("\n--- Valeurs manquantes ---")
print(train.isna().sum())

# ---------------------------------------------------------------- TODO Partie 1
# Exploration & nettoyage...
# TODO Partie 2
# Détection d'anomalies...
# TODO Partie 3
# Feature engineering (agrégats par tour)...
# TODO Partie 4
# Régression (tire_temp_rear) + Classification (fast_lap)...
# TODO Partie 5
# Interprétation + rapport...

# ---------------------------------------------------------------- prédictions test
# predictions_regression = pd.DataFrame({"lap_id": ..., "time_s": ..., "tire_temp_rear_pred": ...})
# predictions_regression.to_csv("predictions_regression.csv", index=False)
#
# predictions_classification = pd.DataFrame({"lap_id": ..., "fast_lap_pred": ...})
# predictions_classification.to_csv("predictions_classification.csv", index=False)

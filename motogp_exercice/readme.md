# 🏁 Exercice — Data Scientist MotoGP : Télémétrie & Performance

> **Difficulté : élevée (assumé)** · **Durée estimée : 2-3 jours intensifs, ou 1-2 semaines à temps partiel**
> **Public : parcours Data & IA (RNCP 7) — École 42**
> Consignes de rendu en **Partie 6** : tu m'envoies ton travail, je te corrige avec la grille de la **Partie 7**.

---

## 1. Contexte (lis ça comme un brief)

Tu viens d'être recruté·e comme **data scientist** dans une écurie MotoGP. Le team manager te tend une clé USB avec la télémétrie d'un week-end de course (12 tours d'entraînement) et te dit :

> « On a trois problèmes. Primo, nos pneus arrière montent trop en température et on ne sait pas exactement pourquoi. Deuxio, notre data logger a parfois des bugs — retrouve-moi les tours pourris. Tertio, dis-moi ce qui fait qu'un tour est rapide, et si tu peux prédire un tour rapide avant qu'il n'arrive, c'est encore mieux. Débrouille-toi, t'as 3 jours avant la prochaine course. »

La seule chose qu'on te demande en plus : **des recommandations compréhensibles par un race engineer** (pas un pavé de jargon), parce que c'est lui qui va agir.

**Note importante :** les données sont **simulées** (générées à partir d'un modèle physique simplifié : virages, accélération, freinage, échauffement des pneus). Elles sont réalistes mais ce ne sont pas de vraies données de course. Des anomalies ont **volontairement** été injectées : ton travail est de les retrouver.

---

## 2. Objectifs pédagogiques

- Pipeline data complet : chargement → nettoyage → exploration → features → modèles → interprétation
- Gestion des **valeurs manquantes** et des **outliers** de façon justifiée
- **Détection d'anomalies** sur des séries temporelles
- **Feature engineering** sur de la télémétrie (agrégats par tour, variables croisées)
- **Régression** (prédire la température du pneu arrière) : implémentation **from scratch** + scikit-learn
- **Classification** (prédire si un tour sera rapide) : from scratch ou scikit-learn
- **Rigueur d'évaluation** : split par tour (pas de shuffle naïf — les données sont corrélées dans le temps !)
- **Communication** : un rapport court et actionnable pour un non-data

---

## 3. Les données

### Dictionnaire des variables

| Variable | Description | Unité / valeurs |
|---|---|---|
| `lap_id` | Numéro du tour | 1-12 (train), 13-16 (test) |
| `air_temp_c` | Température de l'air pendant le tour | °C |
| `time_s` | Temps écoulé depuis le début du tour | s (pas de 0,1 s → 10 Hz) |
| `track_pos` | Position sur le circuit | 0 → 1 (un tour complet) |
| `speed_kmh` | Vitesse | km/h |
| `throttle_pct` | Ouverture des gaz | 0-100 % |
| `brake` | Freinage actif | 1 = oui, 0 = non |
| `lean_deg` | Angle d'inclinaison de la moto | degrés (0-60) |
| `gear` | Rapport engagé | 1-6 |
| `rpm` | Régime moteur | tr/min |
| `tire_temp_front` | Température pneu avant | °C (**cible régression — absente du test**) |
| `tire_temp_rear` | Température pneu arrière | °C (**cible régression — absente du test**) |
| `lap_time` | Temps au tour | s (**cible classification — absente du test**) |

### Fichiers fournis

```
motogp_exercice/
├── README.md                       ← ce fichier
├── requirements.txt
├── squelette.py                    ← point de départ minimal
└── data/
    ├── telemetrie_entrainement.csv ← 12 tours complets (avec cibles)
    ├── telemetrie_test.csv         ← 4 tours SANS cibles (à prédire)
    └── telemetrie_test_labels.csv  ← ⚠️ LA CORRECTION — voir règles en Partie 8
```

Le fichier `telemetrie_test_labels.csv` contient les vraies valeurs des tours de test.
**Tu n'as le droit de l'ouvrir qu'UNE FOIS tes prédictions produites et envoyées.** C'est une question de discipline — personne ne vérifie, mais tu te mentirais à toi-même.

---

## 4. Consignes détaillées

### Partie 1 — Exploration & nettoyage (15 pts)

1. Charge `telemetrie_entrainement.csv`. Décris : dimensions, types, stats par canal, **nombre et localisation des valeurs manquantes**.
2. Traite les valeurs manquantes avec une **stratégie justifiée** (dropna aveugle = 0). Pense à la nature temporelle des données (interpolation ? par tour ? par canal ?).
3. Détecte les **outliers** sur chaque canal (méthode au choix, justifiée).
4. Visualise :
   - le profil de vitesse en fonction de `track_pos` (moyenne par position sur un tour) → repère les virages et la ligne droite ;
   - `throttle_pct` vs `lean_deg` sur un tour ;
   - l'évolution de `tire_temp_rear` **par tour** (moyenne) → que remarques-tu ?
5. Réponds en quelques lignes : quel est le virage le plus lent ? Où est la ligne droite la plus rapide ?

### Partie 2 — Chasse aux anomalies (15 pts)

Il y a **3 types d'anomalies cachées** dans le train (et au moins une aussi dans le test). Trouve-les, caractérise-les, et explique comment tu les as détectées.

Suggestions de pistes (à toi de choisir) : règles métier, calcul de dérivées (`diff`), z-scores, corrélations croisées entre canaux, comparaison de tours.

**Livrable :** un tableau récapitulatif — `lap_id`, canal concerné, fenêtre temporelle, diagnostic (ex. « pic de vitesse à 333 km/h, impossible physiquement »), et ta méthode de détection.

### Partie 3 — Feature engineering (15 pts)

1. Crée des **agrégats par tour** à partir des canaux bruts (moyennes, min/max, écart-type, quantiles, « énergie » comme somme des carrés, régularité comme l'écart-type de `throttle_pct`, etc.). Justifie chaque feature en une phrase.
2. Crée au moins **2 variables croisées** (ex. `speed_kmh × lean_deg`, décélération calculée, etc.).
3. Ajoute la cible de classification : `fast_lap = 1 si lap_time < médiane des lap_time du train, sinon 0`.
4. (Bonus) Détecte les virages automatiquement (zones où `lean_deg` dépasse un seuil) et agrège aussi par virage.

### Partie 4 — Modélisation (25 pts)

**Problème A — Régression : prédire `tire_temp_rear` (niveau échantillon)**

- Implémente **from scratch** une **régression linéaire multivariée** (descente de gradient + régularisation Ridge), avec gestion des NaN et normalisation des features. C'est ton `ft_linear_regression` version 2.0.
- Compare avec au moins un modèle scikit-learn (Ridge, GradientBoosting ou RandomForest au choix).
- **Évalue proprement :** split **par tour** (ex. 9 tours train / 3 tours validation — surtout PAS de shuffle aléatoire, les échantillons d'un même tour sont corrélés). Métriques : RMSE, MAE, R². Compare avec une baseline naïve (prédire la moyenne).

**Problème B — Classification : prédire `fast_lap` (niveau tour)**

- À partir des agrégats de la Partie 3, entraîne un classifieur (from scratch **ou** scikit-learn — mais au moins un des deux problèmes A/B doit être fait from scratch).
- Métriques : accuracy, F1, matrice de confusion, **comparée à une baseline** (ex. toujours prédire la classe majoritaire).
- Attention : seulement 12 tours en train → le sur-apprentissage guette. Discute-en.

**Prédictions sur le test :**

- `predictions_regression.csv` : colonnes `lap_id, time_s, tire_temp_rear_pred`
- `predictions_classification.csv` : colonnes `lap_id, fast_lap_pred` (0/1) et éventuellement la probabilité

### Partie 5 — Interprétation & recommandations (20 pts)

1. Analyse les corrélations / feature importances : **qu'est-ce qui fait qu'un tour est rapide ?** Qu'est-ce qui fait monter la température du pneu arrière ?
2. Rédige un **rapport d'une page maximum** (markdown ou PDF) destiné au race engineer, en français, sans jargon inutile :
   - les anomalies trouvées et leur impact,
   - ce qui pilote la température du pneu arrière (et donc quoi surveiller),
   - ce qui fait un tour rapide,
   - 3 à 5 recommandations concrètes et actionnables.
3. Mentionne les **limites** de ton travail (données simulées, petite taille, généralisation).

### Bonus (10 pts)

- Détecter les anomalies **dans le test** aussi (il y en a au moins une).
- Un graphique « pro » façon dashboard télémétrie (plusieurs canaux synchronisés, annotations).
- Un modèle plus avancé sur la régression (ex. gradient boosting avec tuning).

---

## 5. Livrables à m'envoyer

Un **zip** (ou un dépôt GitHub) contenant :

1. Ton code : scripts **ou** notebook, commentés et exécutables de bout en bout ;
2. `predictions_regression.csv` et `predictions_classification.csv` ;
3. Le rapport de la Partie 5 (markdown ou PDF) ;
4. (Optionnel) tes visualisations.

Envoie-le moi ici — je te ferai une **correction détaillée**, partie par partie, avec la grille ci-dessous, des commentaires sur le fond ET sur la forme du code.

---

## 6. Grille de correction

| Partie | Critère | Points |
|---|---|---|
| 1 | Exploration & nettoyage justifié | 15 |
| 2 | Anomalies trouvées & méthode | 15 |
| 3 | Feature engineering justifié | 15 |
| 4 | Modélisation & rigueur d'évaluation | 25 |
| 5 | Interprétation & recommandations | 20 |
| — | Qualité du code & du rapport | 10 |
| — | **Total** | **100** |
| — | Bonus | +10 |

---

## 7. Règles du jeu

- **Autonomie totale.** Tous les outils autorisés (docs, stackoverflow, LLM) — sauf recopier une solution toute faite de cet exercice. L'objectif c'est que **tu** apprennes.
- Le fichier `telemetrie_test_labels.csv` est ta feuille de correction : **ne l'ouvre qu'après avoir produit et envoyé tes prédictions**. Après l'envoi, compare et note ton écart — c'est aussi un apprentissage.
- Pas de limite de temps stricte, mais vise les **3 jours** du brief. Si tu bloques plus d'une heure sur un point, note la question et continue — on en parlera en correction.
- Si un truc est vraiment incompréhensible dans l'énoncé, demande-moi — mais précise ce que tu as déjà essayé.

---

## 8. Démarrage rapide

```bash
cd motogp_exercice
pip install -r requirements.txt
python squelette.py          # ou ouvre un notebook
```

Suggestions de libs : `numpy`, `pandas`, `matplotlib`, `scikit-learn` (+ `seaborn`, `scipy` si tu veux).

**Piège classique à éviter :** ne fais pas de `train_test_split` aléatoire sur les échantillons — découpe **par tour** (`GroupKFold` ou split manuel), sinon tu fuites de l'information entre train et validation (les échantillons d'un même tour sont quasi identiques entre eux).

Bon courage, et amuse-toi. 🏍️

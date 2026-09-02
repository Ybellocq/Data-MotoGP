# MotoGP — Guide complet du projet et explication des fonctions

Ce document explique le projet de télémétrie MotoGP de façon pédagogique, avec le nom de chaque fonction, ce qu’elle fait, pourquoi elle existe, et comment elle s’insère dans le pipeline complet.

---

## 1. Objectif du projet

Le but de ce projet est d’analyser la télémétrie d’une moto pour :

- comprendre pourquoi la température du pneu arrière monte,
- retrouver les tours anormaux ou “pourris”,
- identifier les facteurs qui rendent un tour plus rapide,
- prédire la température du pneu arrière,
- prédire si un tour sera rapide ou non.

On travaille sur des données simulées, donc le but n’est pas seulement d’obtenir un bon score, mais surtout de comprendre la logique physique sous-jacente.

---

## 2. Structure du projet

Les fichiers principaux sont :

- `telemetrie_entrainement.csv` : données avec les vraies cibles pour construire le modèle,
- `telemetrie_test.csv` : données sans cibles, à prédire,
- `squelette.py` : script principal du projet,
- `predictions_regression.csv` : prédictions de température du pneu arrière,
- `predictions_classification.csv` : prédiction “tour rapide ou non”.

---

## 3. Logique globale du pipeline

Le script suit cette logique :

1. Charger les données,
2. nettoyer les valeurs manquantes,
3. repérer les outliers,
4. préparer des features temporelles,
5. construire des agrégats par tour,
6. modéliser la température du pneu arrière,
7. modéliser la rapidité d’un tour,
8. exporter les prédictions.

C’est une démarche typique de data science appliquée à une série temporelle.

---

## 4. Explication fonction par fonction

## `load_data()`

### Rôle
Charge les jeux de données d’entraînement et de test.

### Ce qu’elle fait
- lit `telemetrie_entrainement.csv`
- lit `telemetrie_test.csv`
- retourne deux DataFrame pandas

### Pourquoi c’est important
Sans cette étape, rien ne peut être analysé. C’est la base du projet.

### Exemple de logique
```python
def load_data():
    train = pd.read_csv(DATA_DIR / "telemetrie_entrainement.csv")
    test = pd.read_csv(DATA_DIR / "telemetrie_test.csv")
    return train, test
```

---

## `clean_missing_values(df)`

### Rôle
Nettoie les valeurs manquantes de manière intelligente.

### Ce qu’elle fait
- trie les données par `lap_id` puis `time_s`
- interpole les valeurs manquantes dans le temps à l’intérieur d’un même tour
- complète les NaN restants avec la médiane

### Pourquoi c’est important
Un `dropna()` aveugle serait mauvais ici, car on perdrait des points de course et on casserait la continuité temporelle de la télémétrie.

### Raison de cette stratégie
La moto enregistre des valeurs sur une série temporelle. Les signaux évoluent progressivement : vitesse, régulateur, angle d’inclinaison, température. Donc il faut préserver la continuité.

### Exemple
```python
df = df.sort_values(["lap_id", "time_s"]).copy()
for col in ["throttle_pct", "lean_deg", "rpm"]:
    if col in df.columns:
        df[col] = df.groupby("lap_id")[col].transform(
            lambda s: s.interpolate(method="linear", limit_direction="both")
        )
```

---

## `detect_outliers(df)`

### Rôle
Repère les observations très éloignées de la distribution habituelle.

### Ce qu’elle fait
- choisit des colonnes importantes comme `speed_kmh`, `rpm`, `tire_temp_rear`, etc.
- calcule le Q1, Q3 et l’IQR
- détermine les bornes inférieures et supérieures
- compte les valeurs hors plage

### Pourquoi c’est important
Les anomalies peuvent correspondre à des défauts de capteur, à des erreurs de logger, ou à des points physiquement impossibles.

### Exemple
```python
q1 = df[col].quantile(0.25)
q3 = df[col].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
mask = (df[col] < lower) | (df[col] > upper)
```

---

## `generate_time_features(df)`

### Rôle
Crée des variables temporelles et physiques qui aident la modélisation.

### Ce qu’elle fait
Ajoute des colonnes comme :

- `speed_lean_interaction` = `speed_kmh * lean_deg`
- `speed_rpm_interaction` = `speed_kmh * rpm`
- `accel_kmh_s` = accélération calculée sur le temps
- `decel_kmh_s` = décélération calculée sur le temps

### Pourquoi c’est utile
La performance d’un tour ne dépend pas seulement de la vitesse instantanée. Elle dépend aussi de :

- l’inclinaison,
- la façon d’accélérer,
- la manière de freiner,
- la relation vitesse/régime.

### Exemple
```python
df["speed_lean_interaction"] = df["speed_kmh"] * df["lean_deg"]
df["accel_kmh_s"] = (
    df.groupby("lap_id")["speed_kmh"].diff().fillna(0.0)
    / df.groupby("lap_id")["time_s"].diff().replace(0, np.nan).fillna(1.0)
)
```

---

## `build_lap_aggregates(df)`

### Rôle
Regroupe les mesures par tour pour obtenir des caractéristiques plus lisibles au niveau du tour.

### Ce qu’elle fait
Calcule pour chaque `lap_id` :

- vitesse moyenne,
- vitesse maximale,
- écart-type de vitesse,
- moyenne de throttle,
- inclination moyenne,
- rapport de freinage,
- température moyenne du pneu arrière,
- température maximale du pneu arrière,
- etc.

### Pourquoi c’est important
Un tour est la vraie unité de performance. L’analyse au niveau “instant” est utile, mais pour comprendre le phénomène de performance, il faut regarder le tour dans son ensemble.

### Exemple de variables créées
```python
agg_dict = {
    "air_temp_mean": ("air_temp_c", "mean"),
    "mean_speed": ("speed_kmh", "mean"),
    "max_speed": ("speed_kmh", "max"),
    "std_speed": ("speed_kmh", "std"),
    "mean_throttle": ("throttle_pct", "mean"),
    "std_throttle": ("throttle_pct", "std"),
    "brake_ratio": ("brake", "mean"),
    "mean_lean": ("lean_deg", "mean"),
    "mean_rpm": ("rpm", "mean"),
    "mean_rear_temp": ("tire_temp_rear", "mean"),
}
```

### La cible `fast_lap`
```python
lap["fast_lap"] = (lap["lap_time"] < lap["lap_time"].median()).astype(int)
```

Cela dit : un tour est classé rapide s’il est plus rapide que la médiane des tours.

---

## `plot_speed_profile(df, output_path)`

### Rôle
Trace le profil moyen de vitesse selon la position sur le circuit.

### Ce qu’elle fait
- groupe les données par `track_pos`
- moyenne la vitesse pour chaque position sur un tour
- sauvegarde un graphique

### Pourquoi c’est important
Ça permet de repérer :

- les zones de freinage,
- les lignes droites,
- les virages,
- où le pilote perd ou gagne du temps.

### Interprétation métier
Une ligne droite rapide correspond à des vitesses élevées. Un virage lent correspond à la baisse de vitesse puis l’accélération très progressive.

---

## `plot_throttle_vs_lean(df, lap_id, output_path)`

### Rôle
Montre la relation entre l’ouverture des gaz et l’inclinaison de la moto.

### Ce qu’elle fait
- prend un tour précis,
- affiche `lean_deg` en abscisse,
- affiche `throttle_pct` en ordonnée,
- sauvegarde le graphique.

### Pourquoi c’est utile
On veut voir la relation entre :

- angle de moto dans le virage,
- ouverture des gaz,
- gestion de la phase d’accélération.

---

## `plot_rear_temp_by_lap(df, output_path)`

### Rôle
Affiche l’évolution de la température moyenne du pneu arrière de tour en tour.

### Ce qu’elle fait
- groupe par `lap_id`
- calcule la moyenne de `tire_temp_rear`
- trace l’évolution sur les 12 tours.

### Pourquoi c’est important
C’est la base de la compréhension du phénomène thermique. Si la température monte fortement sur certains tours, on sait qu’il y a un facteur de charge, de freinage, de vitesse ou de chronologie à analyser.

---

## `fit_ridge_gradient_descent(X, y, lr=0.01, l2=1e-3, epochs=2000)`

### Rôle
Implémente la régression linéaire avec descente de gradient et régularisation Ridge.

### Ce qu’elle fait
- convertit les données en tableau NumPy,
- ajoute une colonne de biais,
- calcule l’erreur de prédiction,
- met à jour les coefficients par descente de gradient,
- applique une régularisation `L2` pour contrôler le sur-apprentissage.

### Pourquoi c’est important
C’est le modèle “from scratch” demandé dans l’exercice.

### Formule clé
Le modèle cherche à minimiser :

$$
\text{erreur} = (y - X\beta)^2 + \lambda \|\beta\|^2
$$

où :

- $y$ = température cible,
- $X$ = variables explicatives,
- $\beta$ = coefficients du modèle,
- $\lambda$ = paramètre de régularisation.

### Exemple
```python
grad = (2.0 / n) * (X_design.T @ err)
grad[1:] += 2.0 * l2 * beta[1:]
beta -= lr * grad
```

---

## `predict_linear_model(beta, X)`

### Rôle
Applique les coefficients appris pour faire une prédiction.

### Ce qu’elle fait
- reconstruit la matrice avec la colonne de biais,
- calcule le produit scalaire `X_design @ beta`.

### Pourquoi c’est utile
C’est la fonction qui transforme le modèle en prédictions sur les données de validation ou de test.

---

## `regression_eval(y_true, y_pred)`

### Rôle
Calcule les métriques de performance de la régression.

### Ce qu’elle fait
Retourne :

- RMSE
- MAE
- R²

### Pourquoi c’est important
Ce sont les métrriques standard pour évaluer une prédiction de température.

### Exemple
```python
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)
```

---

## `main()`

### Rôle
C’est la fonction orchestratrice : elle enchaîne tout le pipeline.

### Ce qu’elle fait
- charge les données,
- nettoie les données,
- détecte les outliers,
- construit les visualisations,
- génère les agrégats par tour,
- fait le split par tour,
- entraîne le modèle de régression,
- entraîne le modèle de classification,
- exporte les prédictions CSV.

### Pourquoi c’est la fonction la plus importante
Elle relie toutes les étapes du projet. Sans elle, le script ne fait rien.

### Structure du pipeline principal
```python
def main():
    train, test = load_data()
    train = clean_missing_values(train.copy())
    test = clean_missing_values(test.copy())
    train = generate_time_features(train)
    test = generate_time_features(test)
    outliers = detect_outliers(train)
    plot_speed_profile(train, ...)
    plot_throttle_vs_lean(train, 1, ...)
    plot_rear_temp_by_lap(train, ...)
    lap_agg = build_lap_aggregates(train)
    # régression
    # classification
    # export CSV
```

---

## 5. Pourquoi le split est par tour et pas par ligne

C’est une règle fondamentale dans ce projet.

### Problème
Les mesures sur un même tour sont fortement corrélées. Si on mélange toutes les lignes dans un `train_test_split`, on laisse le modèle “voir” des points trop proches de ceux qu’il devra prédire.

### Solution
On coupe par `lap_id`.

Cela évite :

- le leak d’information,
- la surestimation artificielle des performances,
- la mauvaise interprétation du modèle.

---

## 6. Ce que les résultats veulent dire

### En régression
Le modèle essaie de prédire la température du pneu arrière à partir des capteurs et de l’état de course.

Les variables qui poussent la température vers le haut sont souvent :

- vitesse élevée,
- forte accélération,
- longues phases de freinage,
- friction et charge latérale,
- dégradation des pneus au fil des tours.

### En classification
Le modèle essaie de déterminer si un tour sera plus rapide que la médiane.

Les tours rapides sont généralement liés à :

- meilleure gestion de la vitesse de pointe,
- meilleure trajectoire dans les virages,
- bonne efficacité d’accélération,
- moins de perte de temps sur les zones de freinage.

---

## 7. À retenir

Ce projet est une excellente introduction à la data science appliquée à la performance sportive.

Les compétences mobilisées sont :

- nettoyage de données,
- analyse exploratoire,
- détection d’anomalies,
- feature engineering,
- validation rigoureuse,
- modélisation supervisée,
- communication métier.

---

## 8. Résumé en une phrase

Le projet consiste à transformer des signaux de télémétrie bruts en features utiles, à détecter les anomalies, à apprendre ce qui fait monter la température du pneu arrière et ce qui rend un tour rapide, puis à produire des prédictions vérifiables.

---

## 9. Fichiers de sortie

Le script exporte :

- `predictions_regression.csv`
- `predictions_classification.csv`
- visualisations dans le dossier `plots/`

Ceci permet de faire un vrai livrable exploitable pour un team principal ou un race engineer.
---

## 10. Version technique orientée code : ce qu’il faut comprendre en détail

### 10.1. Pourquoi `groupby("lap_id")` est central

La clé du projet est que la donnée n’est pas i.i.d. Elle est structurée en séquences de mesure par tour. Les lignes du même tour sont fortement corrélées, donc les traitements doivent respecter ce niveau d’organisation.

En pratique :

```python
train.groupby("lap_id")["speed_kmh"].mean()
```

Cela permet de passer d’une série de mesures ponctuelles à une mesure de tour. C’est exactement le bon niveau pour analyser la performance.

---

### 10.2. Pourquoi l’interpolation ne se fait pas au niveau global

Un traitement global de remplacement de NaN peut fausser la réalité de la course. Il faut garder la logique du tour.

```python
df[col] = (
    df.groupby("lap_id")[col]
      .transform(lambda s: s.interpolate(method="linear", limit_direction="both"))
)
```

Ici, on remplit sur chaque tour séparément. On évite ainsi de créer des artifices entre deux tours différents.

---

### 10.3. Pourquoi la normalisation est utile avant la descente de gradient

Les variables n’ont pas les mêmes ordres de grandeur. La vitesse est autour de 200 km/h, la température autour de 100°C, le régime moteur autour de 15000 tr/min.

Sans normalisation :

- les variables volumineuses dominent,
- le gradient est mal conditionné,
- le modèle apprend moins bien.

Le code applique donc :

```python
mean = X_train.mean()
std = X_train.std(ddof=0).replace(0, 1.0)
X_train_std = (X_train - mean) / std
```

Cette étape est indispensable avant la descente de gradient.

---

### 10.4. Pourquoi la régression linéaire “from scratch” est intéressante

On n’apprend pas seulement à utiliser un modèle prêt-à-porter. On apprend à comprendre la mécanique du modèle.

La structure de base est :

```python
X_design = np.column_stack([np.ones(len(X)), X])
pred = X_design @ beta
err = pred - y
grad = (2.0 / n) * (X_design.T @ err)
```

C’est la méthode standard de minimisation du coût de la régression linéaire. Le fait d’écrire cette logique à la main montre que l’on comprend réellement ce qui se passe.

---

### 10.5. Pourquoi les feature engineering sont essentielles

Les signaux bruts ne suffisent pas à expliquer complètement la performance. Il faut construire des variables qui reflètent la physique :

- `speed_lean_interaction` : charge latérale et vitesse
- `accel_kmh_s` : capacité à gagner du temps
- `brake_ratio` : part du tour où le freinage est actif
- `std_throttle` : régularité de la conduite

Ces variables capturent le comportement du pilote et le stress mécanique du matériel.

---

### 10.6. Pourquoi le code vérifie les outliers de façon robuste

Le choix de l’IQR est volontairement simple et interprétable :

```python
q1 = df[col].quantile(0.25)
q3 = df[col].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
```

On détecte les valeurs extrêmes sans faire de suppositions trop fortes sur la distribution. C’est adapté à la télémétrie où les capteurs peuvent avoir de gros écarts ponctuels.

---

### 10.7. Pourquoi la classification se fait sur les agrégats par tour

On ne veut pas prédire “si une ligne est rapide” ; on veut prédire “si le tour complet est rapide”. C’est pour cela qu’on aggregate à l’échelle du tour.

```python
lap_agg = build_lap_aggregates(train)
```

La cible est ensuite :

```python
lap["fast_lap"] = (lap["lap_time"] < lap["lap_time"].median()).astype(int)
```

C’est plus cohérent qu’un problème d’échantillon ponctuel, car la performance d’un tour est une variable de niveau tour.

---

### 10.8. Pourquoi on évite `train_test_split` sur les lignes

La règle du projet est claire : split par tour, pas par ligne.

C’est parce que les observations d’un même tour sont quasi identiques en termes de contexte. Si on fait un split classique, on crée une fuite de données.

La version correcte est :

```python
laps = sorted(train["lap_id"].unique())
train_laps = laps[:-3]
val_laps = laps[-3:]
```

Cela donne une validation qui reflète un vrai cas de généralisation sur de nouveaux tours.

---

### 10.9. Pourquoi le script exporte des fichiers CSV

Les prédictions ne sont pas seulement affichées dans la console. Elles sont exportées dans des fichiers CSV structurés.

Exemple :

```python
pred_reg.to_csv("predictions_regression.csv", index=False)
pred_class.to_csv("predictions_classification.csv", index=False)
```

Cela permet de :

- réutiliser les prédictions,
- les comparer ensuite à la vérité terrain,
- les livrer à un collaborateur ou à un client.

---

### 10.10. Ce que ce projet démontre dans la pratique

Ce projet montre le vrai workflow d’un data scientist sur une série temporelle :

1. on ne se contente pas d’un simple `head()`
2. on organise les données autour de la bonne unité d’analyse
3. on nettoie avec une logique métier
4. on crée des features utiles
5. on évalue sans fuite
6. on interprète le modèle pour prendre des décisions actionnables

C’est la différence entre “un script Python qui tourne” et “un projet de data science utile”.

---

## 11. Conclusion

Le fichier script est justement structuré pour montrer la réflexion scientifique et technique derrière le projet. On ne lance pas un modèle “à l’aveugle”. On commence par comprendre la donnée, on protège le split, on construit des features, on valide proprement, puis on interprète les résultats.

C’est exactement la bonne manière d’aborder une problématique de performance sportive en data science.

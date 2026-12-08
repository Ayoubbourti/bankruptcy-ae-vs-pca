# Bankruptcy Prediction : Undercomplete Autoencoder contre PCA

Ce projet compare, sur le dataset **Taiwan Bankruptcy Prediction**, la qualité de classification d'un SVM selon la façon dont les 95 ratios financiers sont compressés : par une **PCA** (linéaire) ou par un **Undercomplete Autoencoder** (non linéaire).

## Question étudiée

Un autoencodeur apprend-il une représentation des données financières meilleure que la PCA, à dimension égale, pour détecter les faillites ?

## Données

- Fichier : `data/company_bankruptcy.csv`
- Source : UCI Machine Learning Repository, *Taiwanese Bankruptcy Prediction* (aussi disponible sur Kaggle)
- 6 819 entreprises, 95 variables financières, cible `Bankrupt?`
- Fortement déséquilibré : 220 faillites (3,23 %)

## Les six expériences

| Expérience | Réduction de dimension | Classifieur |
|---|---|---|
| E1 | Aucune | SVM |
| E2 | PCA (3 dimensions) | SVM |
| E3 | Autoencodeur (3 dimensions) | SVM |
| E4 | PCA (5 dimensions) | SVM |
| E5 | Autoencodeur (5 dimensions) | SVM |
| E6 | Aucune | MLP |

## Méthodologie

- Split stratifié Training / Test (80 % / 20 %), identique pour les six expériences, graine fixe `42`.
- Standardisation, PCA et autoencodeur ajustés **uniquement sur le Training** (pas de fuite d'information). En validation croisée, ils sont réajustés dans chaque fold.
- Déséquilibre traité par **pondération des classes** (`class_weight="balanced"` pour le SVM, `pos_weight` pour le MLP), sans SMOTE ni sous-échantillonnage.
- Hyperparamètres choisis par validation croisée stratifiée à 5 folds, avec la PR-AUC comme critère.
- Le Test n'est utilisé qu'une seule fois par expérience.
- Incertitude mesurée par bootstrap stratifié (1 000 rééchantillonnages) et comparaisons appariées.

## Structure du projet

```
├── README.md
├── common.py                  blocs de code partagés (chargement, split, AE, MLP, métriques)
├── build_notebooks.py         génère les notebooks à partir des nbXX.py
├── nb01.py ... nb05.py        générateurs des notebooks
├── data/                      dataset
├── notebooks/                 notebooks vierges
├── notebooks_executes/        notebooks avec résultats et figures
└── results/                   produit à l'exécution (ignoré par Git)
```

## Notebooks (ordre d'exécution)

1. `01_EDA` : analyse exploratoire (qualité, déséquilibre, échelles, corrélations)
2. `02_Preprocessing` : split, standardisation sans fuite, poids de classes, validation croisée
3. `03_Autoencoder` : construction, entraînement, comparaison avec la PCA en reconstruction
4. `04_Experiments` : les six expériences E1 à E6
5. `05_Evaluation_Analysis` : métriques, courbes ROC et PR, matrices de confusion, bootstrap, questions d'analyse

Le notebook 05 lit uniquement les fichiers produits par le notebook 04.

## Installation

```
pip install numpy pandas matplotlib seaborn scikit-learn joblib torch jupyter
```

## Utilisation

```
jupyter notebook
```

Ouvre les notebooks du dossier `notebooks/` et exécute-les dans l'ordre (*Run All*). Le notebook 04 prend quelques minutes. Pour régénérer les `.ipynb` depuis les sources :

```
python build_notebooks.py
```

## Résultats (jeu de Test : 1 364 entreprises dont 44 faillites)

| | Recall | Precision | F1 | PR-AUC |
|---|---|---|---|---|
| E1 SVM, 95 variables | 0,864 | 0,168 | 0,281 | 0,297 |
| E2 PCA (3) + SVM | 0,886 | 0,166 | 0,280 | 0,269 |
| E3 AE (3) + SVM | 0,909 | 0,172 | 0,290 | 0,247 |
| E4 PCA (5) + SVM | 0,909 | 0,175 | 0,294 | 0,296 |
| E5 AE (5) + SVM | 0,864 | 0,153 | 0,260 | 0,288 |
| E6 MLP, 95 variables | 0,750 | 0,163 | 0,268 | 0,325 |

La PR-AUC d'un classifieur au hasard serait d'environ 0,032.

## Conclusions

- Les modèles détectent la plupart des faillites, mais avec beaucoup de fausses alertes (Precision d'environ 0,15 à 0,17), conséquence de la pondération des classes.
- Réduire à 3 ou 5 dimensions ne fait pas perdre de performance mesurable : les ratios sont très redondants.
- **Aucune différence démontrée entre l'autoencodeur et la PCA** à dimension égale : tous les intervalles de confiance des écarts contiennent 0.
- Le MLP a un Recall significativement plus bas que le SVM de référence, mais une PR-AUC comparable.

## Limites

- Seulement 44 faillites dans le Test : les intervalles de confiance sont larges.
- Une seule graine pour l'autoencodeur et le MLP : la variabilité due à l'initialisation n'est pas mesurée.
- Seuil de décision fixe (0).
- Le meilleur `C` du SVM est la plus petite valeur de la grille (0,1).
- L'autoencodeur à 5 dimensions atteint les 200 époques maximum sans que l'arrêt précoce se déclenche.
- Une entreprise du Test a un `Current Ratio` de 2,75 milliards, ce qui fausse les moyennes calculées sur le Test (notamment la MSE de reconstruction du notebook 03).
- Les hyperparamètres de l'autoencodeur et du MLP (`common.py`) sont des choix de l'auteur, non imposés par un protocole.

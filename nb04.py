from common import (md, code, CODE_PATHS_AND_LOADING, CODE_SPLIT_AND_PREPROCESSOR, CODE_TORCH_COMMON,
                    CODE_AE_DEFINITION, CODE_MLP_DEFINITION, CODE_METRICS)


def build():
    c = []

    c.append(md(r"""
# 04 — Les six expériences E1 à E6
### Projet : *Bankruptcy Prediction* — Undercomplete Autoencoder (AE) vs PCA

| | |
|---|---|
| **Objectif du notebook** | Implémenter **exactement** les six expériences du protocole, dans des conditions équitables et **sans aucune fuite de données**, puis sauvegarder les résultats. |
| **Bibliothèques** | `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `torch` (CPU), `joblib` |
| **Dataset à configurer** | Variable `DATA_PATH` (ou fichier `company_bankruptcy.csv` dans `data/`) |
| **Ordre d'exécution** | De haut en bas. Notebook **indépendant** (recharge les données). Les cellules E1 à E6 peuvent être lancées une par une. |
| **Sorties produites** | `results/metrics.csv`, `results/cv_results.csv`, `results/best_params.json`, `results/predictions.npz`, `results/experiments/E*.joblib`, `results/models/*` |
| **Durée** | Variable selon votre machine (plusieurs minutes à plusieurs dizaines de minutes). `QUICK_MODE = True` permet un essai rapide. |

> Ce notebook **ne contient aucun résultat pré-calculé**. Tous les chiffres apparaîtront à l'exécution.
"""))

    c.append(md(r"""
## 1. Présentation et objectifs

### Question scientifique
Un **Undercomplete Autoencoder** apprend-il une représentation des données financières qui améliore la classification de faillite par rapport à la **PCA**, à dimension égale ?

### Protocole imposé (non modifiable)

| Expérience | Réduction de dimensionnalité | Classifieur |
|---|---|---|
| **E1** | Aucune | SVM |
| **E2** | PCA (3 dimensions) | SVM |
| **E3** | Undercomplete AE (3 dimensions) | SVM |
| **E4** | PCA (5 dimensions) | SVM |
| **E5** | Undercomplete AE (5 dimensions) | SVM |
| **E6** | Aucune | MLP |

### Principes d'équité de la comparaison
1. **Même partition** Training/Test pour les six expériences.
2. **Mêmes folds** de validation croisée, **même grille** d'hyperparamètres du SVM pour E1 à E5, même critère de sélection (PR-AUC).
3. **Même traitement du déséquilibre** : pondération des classes.
4. **Même graine** aléatoire fixe.
5. Le **Test Set n'est utilisé qu'une seule fois par expérience**, pour l'évaluation finale. Aucun hyperparamètre n'est choisi dessus.
"""))

    c.append(md(r"""
## 2. Explication théorique

### 2.1 Validation croisée stratifiée **sans fuite**, fold par fold
Pour choisir les hyperparamètres sans toucher au Test Set, on utilise une validation croisée stratifiée à $K$ folds **sur le Training Set**. Pour **chaque fold**, on exécute la séquence complète :

1. séparer *Training Fold* / *Validation Fold* ;
2. ajuster le **scaler** sur le Training Fold ;
3. ajuster la **PCA** *ou entraîner un nouvel Autoencoder* sur le Training Fold uniquement ;
4. transformer le Training Fold **et** le Validation Fold ;
5. entraîner le classifieur sur le Training Fold ;
6. évaluer sur le Validation Fold.

Chaque fold a donc **son propre scaler, sa propre PCA, son propre Autoencoder**. Aucun AE entraîné sur l'ensemble du dataset n'est jamais réutilisé.

### 2.2 SVM à noyau RBF
Fonction de décision :
$$ f(x) = \sum_{i \in SV} \alpha_i y_i\, K(x_i, x) + b, \qquad K(x, x') = \exp\!\bigl(-\gamma\,\lVert x - x'\rVert^2\bigr) $$
Classe prédite : 1 si $f(x) > 0$. Hyperparamètres :
- $C$ : pénalité des erreurs. Grand $C$ = frontière complexe (risque de surapprentissage), petit $C$ = frontière lisse.
- $\gamma$ : portée du noyau. Grand $\gamma$ = influence très locale.
- `class_weight="balanced"` : le coût de chaque classe est multiplié par $w_c = n/(2n_c)$.

**Réglage de $\gamma$ comparable entre dimensions.** La valeur par défaut de scikit-learn est $\gamma_{\text{ref}} = 1/(d\cdot \operatorname{Var}(X))$, qui dépend de la dimension $d$. Nous cherchons $\gamma = m \cdot \gamma_{\text{ref}}$ avec un multiplicateur $m$ de même grille pour toutes les expériences. Ainsi la grille s'adapte automatiquement à 95, 3 ou 5 dimensions.

### 2.3 MLP (Multilayer Perceptron)
Réseau dense $95 \to h_1 \to h_2 \to 1$ avec activations ReLU et *dropout* (désactivation aléatoire de neurones, régularisation). Sortie : un logit $s$ ; la probabilité est $\sigma(s)$. Perte : entropie croisée binaire pondérée
$$ \mathcal{L} = -\frac{1}{N}\sum_i \bigl[\,w_1\, y_i \log \sigma(s_i) + (1-y_i)\log\bigl(1-\sigma(s_i)\bigr)\bigr], \qquad w_1 = \frac{n_0}{n_1} $$
Optimiseur Adam, **Early Stopping** sur une validation interne tirée du Training.

### 2.4 Critère de sélection des hyperparamètres : PR-AUC
Sous fort déséquilibre, la **PR-AUC** (aire sous la courbe Precision-Recall, calculée par *Average Precision*) est plus informative que la ROC-AUC car elle ne récompense pas les vrais négatifs, très nombreux. Nous sélectionnons les hyperparamètres qui maximisent la **PR-AUC moyenne de validation croisée**. Le seuil de décision n'est pas optimisé : on garde le seuil naturel (0 pour la fonction de décision du SVM et pour le logit du MLP).

### 2.5 Métriques finales (calculées sur le Test Set)
Accuracy, Precision, **Recall** (classe 1 = faillite), F1-score, ROC-AUC, PR-AUC, matrice de confusion. Le Recall de la classe 1 est la métrique prioritaire : une faillite non détectée est le coût le plus élevé.
"""))

    c.append(code(r'''
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from IPython.display import display
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.titleweight": "bold"})
pd.set_option("display.float_format", "{:,.4f}".format)
'''))

    c.append(md(r"""
## 3. Configuration, chargement et partition des données

### Objectif
Fixer la configuration (chemins, graine, hyperparamètres des grilles), charger les données et construire **la** partition Training/Test.

### Paramètres importants (cellule de configuration expérimentale)
- `QUICK_MODE` : grilles et nombre de folds réduits pour **tester le code** rapidement. À mettre à `False` pour les résultats finaux.
- `FORCE_RERUN` : par défaut, un résultat déjà calculé (même configuration) est rechargé depuis `results/experiments/` ; mettez `True` pour tout recalculer.
- `CONFIG` : grilles d'hyperparamètres du SVM et du MLP, nombre de folds.
"""))

    c.append(code(CODE_PATHS_AND_LOADING))
    c.append(code(CODE_SPLIT_AND_PREPROCESSOR))
    c.append(code(CODE_TORCH_COMMON))

    c.append(code(r'''
# ============================================================
# Configuration expérimentale
# ============================================================
QUICK_MODE = False       # True = essai rapide du code (grilles réduites, résultats NON représentatifs)
FORCE_RERUN = False      # True = ignorer les résultats déjà sauvegardés

CONFIG = {
    "cv_n_splits": 5,
    "svm_C": [0.1, 1, 10, 100],
    "svm_gamma_multipliers": [0.1, 1, 10],       # gamma = multiplicateur x gamma_ref = 1 / (d x Var(X))
    "mlp_hidden_dims": [(64, 32), (128, 64)],
    "mlp_dropout": [0.2, 0.5],
    "selection_metric": "PR-AUC",
}
if QUICK_MODE:
    CONFIG.update({"cv_n_splits": 3, "svm_C": [1, 10], "svm_gamma_multipliers": [1],
                   "mlp_hidden_dims": [(64, 32)], "mlp_dropout": [0.3]})
    print("*** QUICK_MODE actif : résultats uniquement destinés à tester le code ***")
QUICK_MAX_EPOCHS = 30    # durée maximale des entraînements des réseaux en QUICK_MODE

EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
'''))

    c.append(code(r'''
dataset_path = find_dataset(DATA_PATH)
df = load_dataset(dataset_path, drop_duplicates=DROP_DUPLICATES)
X_train, X_test, y_train, y_test = make_split(df)       # LA partition unique, utilisée par E1 à E6

X_train_raw, X_test_raw = X_train.to_numpy(), X_test.to_numpy()      # données NON standardisées
y_train_arr, y_test_arr = y_train.to_numpy(), y_test.to_numpy()

# Préprocesseur final : ajusté sur le Training complet, appliqué au Test
final_preprocessor = build_preprocessor().fit(X_train_raw)
X_train_scaled = final_preprocessor.transform(X_train_raw)
X_test_scaled = final_preprocessor.transform(X_test_raw)

# --- Vérifications mécaniques ---
assert set(X_train.index).isdisjoint(set(X_test.index)), "FUITE : chevauchement Training/Test"
assert np.isfinite(X_train_scaled).all() and np.isfinite(X_test_scaled).all()
INPUT_DIM = X_train_scaled.shape[1]
print(f"Training : {X_train_scaled.shape} ({int(y_train_arr.sum())} faillites) | "
      f"Test : {X_test_scaled.shape} ({int(y_test_arr.sum())} faillites)")

# Cohérence avec la partition sauvegardée par 02_Preprocessing (si disponible)
split_file = RESULTS_DIR / "split_indices.npz"
if split_file.exists():
    saved = np.load(split_file)
    if not (np.array_equal(saved["train_index"], X_train.index.to_numpy())
            and np.array_equal(saved["test_index"], X_test.index.to_numpy())):
        warnings.warn("La partition diffère de results/split_indices.npz (02_Preprocessing) : "
                      "les paramètres du split ont changé depuis. Ré-exécutez 02 pour la mettre à jour.")
    else:
        print("Partition identique à celle de 02_Preprocessing.")

# Les folds de CV sont construits UNE fois et partagés par toutes les expériences
CV_FOLDS = list(StratifiedKFold(n_splits=CONFIG["cv_n_splits"], shuffle=True,
                                random_state=RANDOM_STATE).split(X_train_raw, y_train_arr))
print(f"Validation croisée : {len(CV_FOLDS)} folds stratifiés (mêmes folds pour toutes les expériences)")
'''))

    c.append(md(r"""
### Interprétation des résultats

- Vérifiez le nombre de faillites dans le **Test Set** : il est faible, donc chaque faillite compte beaucoup dans le Recall.
- Le message « Partition identique » confirme que les six expériences travaillent sur la même partition que celle créée dans `02_Preprocessing`.
- `X_train_raw` (non standardisé) est conservé exprès : la validation croisée doit **réajuster le scaler dans chaque fold** à partir de ces données brutes.
"""))

    c.append(md(r"""
## 4. Définition du protocole et vérification de sa conformité

### Objectif
Encoder les six expériences dans une structure unique et **vérifier par `assert`** qu'elle correspond exactement au protocole du professeur : ni suppression, ni fusion, ni remplacement.
"""))

    c.append(code(r'''
EXPERIMENT_SPECS = [
    {"id": "E1", "reduction": "Aucune", "dimensions": None, "kind": "none", "classifier": "SVM"},
    {"id": "E2", "reduction": "PCA",    "dimensions": 3,    "kind": "pca",  "classifier": "SVM"},
    {"id": "E3", "reduction": "AE",     "dimensions": 3,    "kind": "ae",   "classifier": "SVM"},
    {"id": "E4", "reduction": "PCA",    "dimensions": 5,    "kind": "pca",  "classifier": "SVM"},
    {"id": "E5", "reduction": "AE",     "dimensions": 5,    "kind": "ae",   "classifier": "SVM"},
    {"id": "E6", "reduction": "Aucune", "dimensions": None, "kind": "none", "classifier": "MLP"},
]

PROTOCOL = [("E1", "Aucune", None, "SVM"), ("E2", "PCA", 3, "SVM"), ("E3", "AE", 3, "SVM"),
            ("E4", "PCA", 5, "SVM"), ("E5", "AE", 5, "SVM"), ("E6", "Aucune", None, "MLP")]
assert [(s["id"], s["reduction"], s["dimensions"], s["classifier"]) for s in EXPERIMENT_SPECS] == PROTOCOL, \
    "Le protocole E1-E6 ne correspond plus à celui du professeur !"

display(pd.DataFrame(EXPERIMENT_SPECS).drop(columns="kind"))
'''))

    c.append(md(r"""
## 5. Implémentation : briques communes

### Objectif
Définir une fois, proprement, toutes les fonctions utilisées par les six expériences.

### 5.1 Autoencodeur et MLP (PyTorch CPU)
Les classes et fonctions d'entraînement (`UndercompleteAutoencoder`, `train_autoencoder`, `MLPClassifierNet`, `train_mlp`, …) sont **identiques à celles du notebook 03** pour l'AE. Les paramètres d'entraînement sont documentés dans les constantes `AE_*` et `MLP_*`.
"""))

    c.append(code(CODE_AE_DEFINITION))
    c.append(code(CODE_MLP_DEFINITION))
    c.append(code(CODE_METRICS))

    c.append(code(r'''
# Mode rapide : seule la durée maximale d'entraînement des réseaux est réduite
# (train_autoencoder et train_mlp lisent AE_MAX_EPOCHS / MLP_MAX_EPOCHS au moment de l'appel)
if QUICK_MODE:
    AE_MAX_EPOCHS = MLP_MAX_EPOCHS = QUICK_MAX_EPOCHS

print("Hyperparamètres AE  :", dict(hidden=AE_HIDDEN_DIMS, lr=AE_LR, weight_decay=AE_WEIGHT_DECAY,
                                    batch=AE_BATCH_SIZE, max_epochs=AE_MAX_EPOCHS, patience=AE_PATIENCE))
print("Hyperparamètres MLP :", dict(lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY, batch=MLP_BATCH_SIZE,
                                    max_epochs=MLP_MAX_EPOCHS, patience=MLP_PATIENCE))

# Signature de configuration : permet de détecter un résultat sauvegardé devenu obsolète
CONFIG_SIGNATURE = json.dumps({
    **CONFIG, "n_train": int(len(y_train_arr)), "seed": RANDOM_STATE, "quick": QUICK_MODE,
    "ae": [AE_HIDDEN_DIMS, AE_LR, AE_WEIGHT_DECAY, AE_BATCH_SIZE, AE_MAX_EPOCHS, AE_PATIENCE, AE_VAL_FRACTION],
    "mlp": [MLP_LR, MLP_WEIGHT_DECAY, MLP_BATCH_SIZE, MLP_MAX_EPOCHS, MLP_PATIENCE, MLP_VAL_FRACTION],
}, sort_keys=True, default=str)
'''))

    c.append(md(r"""
### 5.2 Fonction `build_representation` : le cœur anti-fuite

Cette fonction reçoit les données **d'apprentissage** (`X_fit`) et les données **à transformer** (`X_other` : Validation Fold ou Test). Elle **apprend** la réduction **uniquement** sur `X_fit` puis transforme les deux :

| `kind` | Action |
|---|---|
| `none` | Aucune transformation (variables originales standardisées) |
| `pca` | `PCA(n_components=k).fit(X_fit)` |
| `ae` | **Nouvel** autoencodeur entraîné sur `X_fit`, puis **encodeur seul** appliqué aux deux jeux |

Comme `X_other` n'est jamais passé à `fit`, la fuite est structurellement impossible.
"""))

    c.append(code(r'''
def build_representation(kind, k, X_fit, X_other, y_fit, seed):
    """Apprend la réduction sur X_fit UNIQUEMENT, puis transforme X_fit et X_other.

    Retourne (Z_fit, Z_other, info). `info` contient des diagnostics (et le modèle AE si kind == "ae").
    """
    if kind == "none":
        return X_fit, X_other, {}
    if kind == "pca":
        pca = PCA(n_components=k, random_state=seed).fit(X_fit)
        info = {"explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum())}
        return pca.transform(X_fit), pca.transform(X_other), info
    if kind == "ae":
        model, history = train_autoencoder(X_fit, y_fit, latent_dim=k, seed=seed)
        info = {"ae_best_epoch": int(history["best_epoch"].iloc[0]),
                "ae_val_mse": float(history["val_mse"].min()), "ae_model": model}
        return encode(model, X_fit), encode(model, X_other), info
    raise ValueError(f"kind inconnu : {kind}")


def summarize_cv(cv_df, group_cols):
    """Moyenne/écart-type des scores de validation par combinaison d'hyperparamètres (triés par PR-AUC)."""
    summary = (cv_df.groupby(group_cols)
               .agg(PR_AUC_mean=("PR-AUC", "mean"), PR_AUC_std=("PR-AUC", "std"),
                    ROC_AUC_mean=("ROC-AUC", "mean"), Recall_mean=("Recall", "mean"),
                    F1_mean=("F1", "mean"))
               .reset_index()
               .sort_values("PR_AUC_mean", ascending=False)
               .reset_index(drop=True))
    return summary
'''))

    c.append(md(r"""
### 5.3 Validation croisée et entraînement final du SVM (E1 à E5)

`cross_validate_svm` applique **les six étapes** du §2.1 dans chaque fold, puis évalue toute la grille $(C, m)$. L'AE d'un fold est entraîné **une seule fois** et réutilisé pour toute la grille (les hyperparamètres du SVM n'influencent pas l'AE).

`run_svm_experiment` enchaîne ensuite : sélection des meilleurs hyperparamètres, **entraînement final sur le Training Set complet** (réduction apprise sur le Training uniquement), puis **évaluation unique sur le Test**.
"""))

    c.append(code(r'''
def cross_validate_svm(kind, k):
    """Validation croisée sans fuite : scaler + réduction (PCA/AE) + SVM refaits dans CHAQUE fold."""
    records = []
    for fold_id, (fit_idx, val_idx) in enumerate(CV_FOLDS, start=1):
        X_fit_raw, X_val_raw = X_train_raw[fit_idx], X_train_raw[val_idx]
        y_fit, y_val = y_train_arr[fit_idx], y_train_arr[val_idx]

        fold_preprocessor = build_preprocessor().fit(X_fit_raw)                 # 2. scaler sur le fold
        X_fit, X_val = fold_preprocessor.transform(X_fit_raw), fold_preprocessor.transform(X_val_raw)

        Z_fit, Z_val, _ = build_representation(kind, k, X_fit, X_val, y_fit,    # 3-4. PCA / nouvel AE
                                               seed=RANDOM_STATE + fold_id)
        gamma_ref = 1.0 / (Z_fit.shape[1] * Z_fit.var())
        for C, multiplier in itertools.product(CONFIG["svm_C"], CONFIG["svm_gamma_multipliers"]):
            svm = SVC(kernel="rbf", C=C, gamma=multiplier * gamma_ref, class_weight="balanced",
                      random_state=RANDOM_STATE)
            svm.fit(Z_fit, y_fit)                                               # 5. classifieur
            scores = svm.decision_function(Z_val)                               # 6. évaluation sur la validation
            predictions = (scores > 0).astype(int)
            records.append({"fold": fold_id, "C": C, "gamma_multiplier": multiplier,
                            "PR-AUC": average_precision_score(y_val, scores),
                            "ROC-AUC": roc_auc_score(y_val, scores),
                            "Recall": recall_score(y_val, predictions, zero_division=0),
                            "F1": f1_score(y_val, predictions, zero_division=0)})
    return pd.DataFrame(records)


def run_svm_experiment(spec):
    """Exécute une expérience SVM (E1-E5) : CV sans fuite, puis entraînement final et évaluation sur le Test."""
    start = time.time()
    kind, k = spec["kind"], spec["dimensions"]

    cv_df = cross_validate_svm(kind, k)
    cv_summary = summarize_cv(cv_df, ["C", "gamma_multiplier"])
    best = cv_summary.iloc[0]

    # Entraînement final : la réduction est apprise sur le Training COMPLET uniquement
    Z_train, Z_test, info = build_representation(kind, k, X_train_scaled, X_test_scaled, y_train_arr,
                                                 seed=RANDOM_STATE)
    assert Z_train.shape[0] == len(y_train_arr) and Z_test.shape[0] == len(y_test_arr)
    gamma = float(best["gamma_multiplier"]) / (Z_train.shape[1] * Z_train.var())
    svm = SVC(kernel="rbf", C=float(best["C"]), gamma=gamma, class_weight="balanced",
              random_state=RANDOM_STATE).fit(Z_train, y_train_arr)

    y_score = svm.decision_function(Z_test)
    y_pred = svm.predict(Z_test)
    if "ae_model" in info:                                   # sauvegarde de l'encodeur final (E3/E5)
        torch.save({"state_dict": info["ae_model"].state_dict(), "input_dim": INPUT_DIM,
                    "latent_dim": k, "hidden_dims": AE_HIDDEN_DIMS},
                   MODELS_DIR / f"{spec['id']}_autoencoder_k{k}.pt")
        info = {key: value for key, value in info.items() if key != "ae_model"}

    return {
        "id": spec["id"], "reduction": spec["reduction"],
        "dimensions": k if k is not None else INPUT_DIM, "classifier": spec["classifier"],
        "best_params": {"C": float(best["C"]), "gamma_multiplier": float(best["gamma_multiplier"]),
                        "gamma": gamma},
        "cv_best": {key: float(best[key]) for key in ["PR_AUC_mean", "PR_AUC_std", "Recall_mean"]},
        "cv_results": cv_df.assign(experiment=spec["id"]), "cv_summary": cv_summary,
        "test_metrics": compute_metrics(y_test_arr, y_pred, y_score),
        "y_score": y_score, "y_pred": y_pred, "info": info,
        "runtime_s": time.time() - start, "signature": CONFIG_SIGNATURE,
    }
'''))

    c.append(md(r"""
### 5.4 Validation croisée et entraînement final du MLP (E6)

Même logique que pour le SVM, avec la grille (architecture × dropout). À chaque entraînement, le MLP utilise un sous-ensemble de validation **interne au Training Fold** pour l'Early Stopping. Le seuil de décision est le logit 0 (probabilité 0,5), cohérent avec le seuil 0 du SVM.
"""))

    c.append(code(r'''
def cross_validate_mlp():
    """Validation croisée sans fuite du MLP (scaler refait dans chaque fold)."""
    records = []
    for fold_id, (fit_idx, val_idx) in enumerate(CV_FOLDS, start=1):
        X_fit_raw, X_val_raw = X_train_raw[fit_idx], X_train_raw[val_idx]
        y_fit, y_val = y_train_arr[fit_idx], y_train_arr[val_idx]
        fold_preprocessor = build_preprocessor().fit(X_fit_raw)
        X_fit, X_val = fold_preprocessor.transform(X_fit_raw), fold_preprocessor.transform(X_val_raw)

        for hidden_dims, dropout in itertools.product(CONFIG["mlp_hidden_dims"], CONFIG["mlp_dropout"]):
            model, _ = train_mlp(X_fit, y_fit, hidden_dims=hidden_dims, dropout=dropout,
                                 seed=RANDOM_STATE + fold_id)
            logits = predict_logits(model, X_val)
            predictions = (logits > 0).astype(int)
            records.append({"fold": fold_id, "hidden_dims": str(tuple(hidden_dims)), "dropout": dropout,
                            "PR-AUC": average_precision_score(y_val, logits),
                            "ROC-AUC": roc_auc_score(y_val, logits),
                            "Recall": recall_score(y_val, predictions, zero_division=0),
                            "F1": f1_score(y_val, predictions, zero_division=0)})
    return pd.DataFrame(records)


def run_mlp_experiment(spec):
    """Exécute E6 : CV sans fuite du MLP, entraînement final sur le Training complet, évaluation sur le Test."""
    start = time.time()
    cv_df = cross_validate_mlp()
    cv_summary = summarize_cv(cv_df, ["hidden_dims", "dropout"])
    best = cv_summary.iloc[0]

    best_hidden = tuple(int(width) for width in str(best["hidden_dims"]).strip("()").split(",") if width.strip())
    model, history = train_mlp(X_train_scaled, y_train_arr, hidden_dims=best_hidden,
                               dropout=float(best["dropout"]), seed=RANDOM_STATE)
    logits = predict_logits(model, X_test_scaled)
    y_pred = (logits > 0).astype(int)
    torch.save({"state_dict": model.state_dict(), "input_dim": INPUT_DIM, "hidden_dims": best_hidden,
                "dropout": float(best["dropout"])}, MODELS_DIR / "E6_mlp.pt")

    return {
        "id": spec["id"], "reduction": spec["reduction"], "dimensions": INPUT_DIM,
        "classifier": spec["classifier"],
        "best_params": {"hidden_dims": list(best_hidden), "dropout": float(best["dropout"]),
                        "best_epoch": int(history["best_epoch"].iloc[0])},
        "cv_best": {key: float(best[key]) for key in ["PR_AUC_mean", "PR_AUC_std", "Recall_mean"]},
        "cv_results": cv_df.assign(experiment=spec["id"]), "cv_summary": cv_summary,
        "test_metrics": compute_metrics(y_test_arr, y_pred, logits),
        "y_score": logits, "y_pred": y_pred, "info": {},
        "runtime_s": time.time() - start, "signature": CONFIG_SIGNATURE,
    }
'''))

    c.append(md(r"""
### 5.5 Orchestration : exécuter ou recharger une expérience

`run_or_load` exécute une expérience (SVM ou MLP), la **sauvegarde** dans `results/experiments/` puis affiche un résumé. Si un résultat de **même configuration** existe déjà, il est rechargé (gain de temps après une interruption). Si la configuration a changé, il est recalculé automatiquement.
"""))

    c.append(code(r'''
RESULTS = {}


def show_record(record):
    metrics = record["test_metrics"]
    print(f"[{record['id']}] {record['reduction']}"
          f"{'(' + str(record['dimensions']) + ')' if record['reduction'] != 'Aucune' else ''} + {record['classifier']}"
          f" | meilleurs hyperparamètres : {record['best_params']}")
    print(f"      CV PR-AUC = {record['cv_best']['PR_AUC_mean']:.4f} (+/- {record['cv_best']['PR_AUC_std']:.4f})"
          f" | TEST -> Recall = {metrics['Recall']:.4f} | Precision = {metrics['Precision']:.4f}"
          f" | F1 = {metrics['F1']:.4f} | PR-AUC = {metrics['PR-AUC']:.4f} | ROC-AUC = {metrics['ROC-AUC']:.4f}"
          f" | durée {record['runtime_s']:.0f} s")


def run_or_load(spec):
    path = EXPERIMENTS_DIR / f"{spec['id']}.joblib"
    record = None
    if path.exists() and not FORCE_RERUN:
        candidate = joblib.load(path)
        if candidate.get("signature") == CONFIG_SIGNATURE:
            print(f"[{spec['id']}] résultat existant rechargé ({path.name}). FORCE_RERUN=True pour recalculer.")
            record = candidate
        else:
            print(f"[{spec['id']}] configuration modifiée depuis la sauvegarde : recalcul.")
    if record is None:
        runner = run_svm_experiment if spec["classifier"] == "SVM" else run_mlp_experiment
        record = runner(spec)
        joblib.dump(record, path)
    RESULTS[spec["id"]] = record
    show_record(record)
    return record
'''))

    # ------------------------------------------------------------------ E1
    c.append(md(r"""
## 6. E1 — SVM sans réduction (baseline)

### Objectif
Établir la **référence** : performance d'un SVM sur les 95 variables standardisées, sans aucune réduction.

### Fonctionnement et étapes
1. Dans chaque fold : scaler ajusté sur le Training Fold → SVM RBF entraîné sur toutes les variables → évaluation sur le Validation Fold.
2. Sélection de $(C, m)$ par PR-AUC moyenne de validation croisée.
3. Entraînement final sur le Training complet, évaluation sur le Test.

### Données utilisées
Variables originales standardisées (dimension = nombre de variables explicatives).

### Paramètres du modèle
SVC, noyau RBF, `class_weight="balanced"`, grille $C \in$ `CONFIG["svm_C"]`, $\gamma = m\,\gamma_{\text{ref}}$ avec $m \in$ `CONFIG["svm_gamma_multipliers"]`.

### Métriques
Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, matrice de confusion (sur le Test) ; PR-AUC moyenne de CV (sélection).
"""))
    c.append(code(r'''
record_E1 = run_or_load(EXPERIMENT_SPECS[0])
'''))
    c.append(md(r"""
### Interprétation des résultats (E1)

- Comparez la **PR-AUC de CV** à la **PR-AUC du Test** : un écart important peut venir d'une forte variance (peu de faillites) ou d'un surapprentissage des hyperparamètres.
- Regardez le **Recall** et la **Precision** : avec la pondération des classes, on s'attend à un Recall plus élevé et une Precision plus faible qu'un SVM non pondéré. C'est le compromis voulu.
- Ces chiffres sont la **référence** à laquelle E2 à E6 seront comparées.
"""))

    # ------------------------------------------------------------------ E2
    c.append(md(r"""
## 7. E2 — PCA (3 dimensions) + SVM

### Objectif
Mesurer l'effet d'une compression **linéaire** à 3 dimensions sur le SVM.

### Fonctionnement et étapes
Dans chaque fold : scaler (Training Fold) → **PCA à 3 composantes ajustée sur le Training Fold** → transformation du Training et du Validation Fold → SVM sur les 3 composantes → évaluation sur la validation. Entraînement final : PCA ajustée sur le Training complet, Test seulement **transformé**.

### Données utilisées
3 composantes principales des variables standardisées.

### Paramètres du modèle
`PCA(n_components=3, random_state=42)` ; SVM identique à E1 (même grille, même pondération).

### Métriques
Identiques à E1.
"""))
    c.append(code(r'''
record_E2 = run_or_load(EXPERIMENT_SPECS[1])
print(f"Variance expliquée par les 3 composantes (Training complet) : "
      f"{100 * record_E2['info']['explained_variance_ratio_sum']:.2f} %")
'''))
    c.append(md(r"""
### Interprétation des résultats (E2)

- Comparez à E1 : si la performance **baisse**, la compression à 3 dimensions a éliminé de l'information utile ; si elle **monte ou reste stable**, la PCA a surtout supprimé du bruit/de la redondance.
- Reliez au pourcentage de variance expliquée : une forte variance conservée ne garantit pas la conservation du signal de faillite.
"""))

    # ------------------------------------------------------------------ E3
    c.append(md(r"""
## 8. E3 — Undercomplete Autoencoder (3 dimensions) + SVM

### Objectif
Tester si une compression **non linéaire** apprise par un autoencodeur donne, à 3 dimensions, de meilleurs résultats que la PCA (E2).

### Fonctionnement et étapes
Dans **chaque fold** : scaler (Training Fold) → **nouvel autoencodeur entraîné sur le Training Fold uniquement** (MSE, Adam, Early Stopping interne) → extraction de l'**encodeur seul** → représentations latentes (3-D) du Training et du Validation Fold → SVM sur les représentations → évaluation. Entraînement final : un AE entraîné sur le Training complet ; le Test est seulement encodé.

### Données utilisées
Codes latents à 3 dimensions produits par l'encodeur.

### Paramètres du modèle
AE : `95 → 64 → 32 → 3 → 32 → 64 → 95`, Adam (lr `AE_LR`), MSE, Early Stopping (patience `AE_PATIENCE`). SVM identique à E1/E2.

### Métriques
Identiques à E1. L'encodeur final est sauvegardé dans `results/models/`.

> Cette cellule est la plus longue (un AE par fold plus l'AE final).
"""))
    c.append(code(r'''
record_E3 = run_or_load(EXPERIMENT_SPECS[2])
print(f"AE final : meilleure époque = {record_E3['info']['ae_best_epoch']} | "
      f"MSE de validation interne = {record_E3['info']['ae_val_mse']:.4f}")
'''))
    c.append(md(r"""
### Interprétation des résultats (E3)

- Comparez **E3 à E2** (même dimension, même SVM, même pondération) : c'est la comparaison clé AE vs PCA à 3 dimensions. Regardez à la fois le Recall, la PR-AUC et le F1.
- L'AE est entraîné pour **reconstruire**, pas pour discriminer : son latent peut ne pas mieux séparer les faillites que la PCA. Ne présumez pas d'un avantage.
- Rappel : peu de faillites dans le Test ⇒ de petits écarts peuvent être du bruit (le notebook 05 quantifie cette incertitude).
"""))

    # ------------------------------------------------------------------ E4
    c.append(md(r"""
## 9. E4 — PCA (5 dimensions) + SVM

### Objectif
Mesurer l'effet d'une compression linéaire à **5** dimensions, et la comparer à E2 (effet 3 → 5).

### Fonctionnement, données, paramètres, métriques
Identiques à E2, avec `PCA(n_components=5)`. La PCA est ajustée sur le Training Fold dans chaque fold, puis sur le Training complet pour l'évaluation finale.
"""))
    c.append(code(r'''
record_E4 = run_or_load(EXPERIMENT_SPECS[3])
print(f"Variance expliquée par les 5 composantes (Training complet) : "
      f"{100 * record_E4['info']['explained_variance_ratio_sum']:.2f} %")
'''))
    c.append(md(r"""
### Interprétation des résultats (E4)

- Comparez à **E2** : passer de 3 à 5 composantes ajoute de l'information ; la performance monte-t-elle, stagne-t-elle ou baisse-t-elle ? Une baisse est possible : plus de dimensions peut aussi ajouter du bruit pour le noyau RBF.
- Comparez à **E1** : combien de la performance du SVM complet est retrouvée avec seulement 5 dimensions ?
"""))

    # ------------------------------------------------------------------ E5
    c.append(md(r"""
## 10. E5 — Undercomplete Autoencoder (5 dimensions) + SVM

### Objectif
Même test que E3 avec un espace latent de **5** dimensions ; comparaison directe à E4 (AE vs PCA à 5-D) et à E3 (effet 3 → 5 pour l'AE).

### Fonctionnement, données, paramètres, métriques
Identiques à E3 avec `latent_dim = 5` : architecture `95 → 64 → 32 → 5 → 32 → 64 → 95`, un AE par fold entraîné sur le Training Fold seul, puis AE final sur le Training complet.
"""))
    c.append(code(r'''
record_E5 = run_or_load(EXPERIMENT_SPECS[4])
print(f"AE final : meilleure époque = {record_E5['info']['ae_best_epoch']} | "
      f"MSE de validation interne = {record_E5['info']['ae_val_mse']:.4f}")
'''))
    c.append(md(r"""
### Interprétation des résultats (E5)

- **E5 vs E4** : AE vs PCA à 5 dimensions. **E5 vs E3** : effet de l'augmentation de la capacité latente pour l'AE.
- Plus de dimensions latentes améliorent presque toujours la *reconstruction*, mais l'effet sur la *classification* n'est pas garanti : jugez uniquement sur vos chiffres.
"""))

    # ------------------------------------------------------------------ E6
    c.append(md(r"""
## 11. E6 — MLP sans réduction

### Objectif
Comparer un classifieur **neuronal** appris directement sur les 95 variables au SVM de référence (E1), sans réduction de dimension.

### Fonctionnement et étapes
Dans chaque fold : scaler (Training Fold) → MLP entraîné avec perte pondérée et Early Stopping interne → évaluation sur le Validation Fold. Grille : architecture × dropout. Meilleure configuration par PR-AUC moyenne de CV, réentraînée sur le Training complet, évaluée sur le Test.

### Données utilisées
Variables originales standardisées.

### Paramètres du modèle
`95 → h1 → h2 → 1`, ReLU, dropout, `BCEWithLogitsLoss(pos_weight = n0/n1)`, Adam (lr `MLP_LR`), Early Stopping (patience `MLP_PATIENCE`).

### Métriques
Identiques à E1 (seuil de décision : logit > 0).
"""))
    c.append(code(r'''
record_E6 = run_or_load(EXPERIMENT_SPECS[5])
'''))
    c.append(md(r"""
### Interprétation des résultats (E6)

- Comparez **E6 à E1** à métriques égales. Un MLP a beaucoup de paramètres pour peu de faillites : surveillez l'écart entre PR-AUC de CV et PR-AUC de Test.
- Un MLP est plus sensible à l'initialisation qu'un SVM : avec peu de faillites, un seul résultat ne permet pas de conclure à une supériorité nette.
"""))

    # ------------------------------------------------------------------ consolidation
    c.append(md(r"""
## 12. Consolidation et sauvegarde des résultats

### Objectif
Rassembler les six expériences dans **un tableau comparatif unique** et sauvegarder : `metrics.csv` (Test), `cv_results.csv` (détail des validations croisées), `best_params.json`, `predictions.npz` (scores et prédictions du Test, utilisés par le notebook 05 pour les courbes ROC/PR et les matrices de confusion).
"""))
    c.append(code(r'''
missing = [spec["id"] for spec in EXPERIMENT_SPECS if spec["id"] not in RESULTS]
if missing:
    raise RuntimeError(f"Expériences non exécutées : {missing}. Lancez d'abord les cellules E1 à E6.")

metric_rows = []
for spec in EXPERIMENT_SPECS:
    record = RESULTS[spec["id"]]
    metric_rows.append({
        "Experiment": record["id"], "Reduction": record["reduction"], "Dimensions": record["dimensions"],
        "Classifier": record["classifier"], **record["test_metrics"],
        "CV_PR-AUC_mean": record["cv_best"]["PR_AUC_mean"], "CV_PR-AUC_std": record["cv_best"]["PR_AUC_std"],
        "Best_params": json.dumps(record["best_params"]), "Runtime_s": round(record["runtime_s"], 1),
    })
metrics_df = pd.DataFrame(metric_rows)

# Contrôles de cohérence
assert metrics_df["Experiment"].tolist() == ["E1", "E2", "E3", "E4", "E5", "E6"]
assert (metrics_df[["TN", "FP", "FN", "TP"]].sum(axis=1) == len(y_test_arr)).all(), "Matrice de confusion incohérente"
assert (metrics_df["TP"] + metrics_df["FN"] == int(y_test_arr.sum())).all(), "Nombre de faillites incohérent"

metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
pd.concat([RESULTS[s["id"]]["cv_results"] for s in EXPERIMENT_SPECS], ignore_index=True).to_csv(
    RESULTS_DIR / "cv_results.csv", index=False)
with open(RESULTS_DIR / "best_params.json", "w", encoding="utf-8") as file:
    json.dump({s["id"]: RESULTS[s["id"]]["best_params"] for s in EXPERIMENT_SPECS}, file, indent=2)
np.savez_compressed(RESULTS_DIR / "predictions.npz", y_test=y_test_arr,
                    **{f"{s['id']}_score": RESULTS[s["id"]]["y_score"] for s in EXPERIMENT_SPECS},
                    **{f"{s['id']}_pred": RESULTS[s["id"]]["y_pred"] for s in EXPERIMENT_SPECS})

display_cols = ["Experiment", "Reduction", "Dimensions", "Classifier", "Accuracy", "Precision", "Recall",
                "F1", "ROC-AUC", "PR-AUC", "TN", "FP", "FN", "TP"]
print("Tableau comparatif des six expériences (jeu de TEST) :")
display(metrics_df[display_cols])
print(f"\nFichiers écrits dans : {RESULTS_DIR}")
'''))

    c.append(md(r"""
### Interprétation des résultats

- Les contrôles `assert` garantissent que, pour chaque expérience, $TN+FP+FN+TP$ est égal au nombre d'observations du Test et que $TP+FN$ est égal au nombre réel de faillites.
- Lisez le tableau **colonne par colonne** : l'Accuracy est sans doute élevée partout (effet du déséquilibre) ; c'est le **Recall**, la **PR-AUC** et le **F1** qui différencient les expériences.
- Regardez le compromis **Recall ↔ Precision** : un modèle qui détecte presque toutes les faillites en déclenchant beaucoup de fausses alertes n'est pas forcément « meilleur » qu'un modèle plus prudent ; cela dépend du coût relatif de chaque type d'erreur.
"""))

    c.append(md(r"""
## 13. Visualisation des validations croisées

### Objectif
Comprendre **comment les hyperparamètres ont été choisis** et vérifier la stabilité du choix.

### Ce qu'il faut observer
- **Cartes de chaleur** (E1 à E5) : PR-AUC moyenne de CV en fonction de $(C, m)$. Un optimum sur le **bord** de la grille suggère d'étendre la grille ; une zone plate indique un modèle peu sensible.
- **PR-AUC de CV vs PR-AUC de Test** : des valeurs proches indiquent une sélection stable.
"""))
    c.append(code(r'''
svm_ids = [s["id"] for s in EXPERIMENT_SPECS if s["classifier"] == "SVM"]
fig, axes = plt.subplots(1, len(svm_ids), figsize=(4.2 * len(svm_ids), 3.8), sharey=True)
for ax, exp_id in zip(np.atleast_1d(axes), svm_ids):
    grid = RESULTS[exp_id]["cv_summary"].pivot(index="C", columns="gamma_multiplier", values="PR_AUC_mean")
    sns.heatmap(grid.sort_index(ascending=False), annot=True, fmt=".3f", cmap="viridis", cbar=False, ax=ax)
    ax.set_title(f"{exp_id} : PR-AUC de CV")
    ax.set_xlabel("Multiplicateur de gamma")
    ax.set_ylabel("C")
plt.tight_layout()
fig.savefig(FIGURES_DIR / "exp_cv_heatmaps.png", bbox_inches="tight")
plt.show()

fig, ax = plt.subplots(figsize=(8, 4.2))
compare = metrics_df[["Experiment", "CV_PR-AUC_mean", "PR-AUC"]].melt(
    id_vars="Experiment", var_name="Source", value_name="Valeur")
compare["Source"] = compare["Source"].map({"CV_PR-AUC_mean": "Validation croisée (Training)", "PR-AUC": "Test"})
sns.barplot(data=compare, x="Experiment", y="Valeur", hue="Source", palette=["#8172B2", "#C44E52"], ax=ax)
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)
baseline = float(y_test_arr.mean())
ax.axhline(baseline, color="gray", linestyle="--", label=f"Niveau de base (proportion de faillites = {baseline:.3f})")
ax.set_title("PR-AUC : validation croisée vs Test")
ax.set_xlabel("Expérience")
ax.set_ylabel("PR-AUC")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
fig.savefig(FIGURES_DIR / "exp_cv_vs_test_pr_auc.png", bbox_inches="tight")
plt.show()
'''))

    c.append(md(r"""
### Interprétation des résultats

- **Heatmaps** : repérez la case la plus claire (meilleure PR-AUC de CV). Si elle est sur un bord, le vrai optimum est peut-être hors grille.
- **CV vs Test** : un Test nettement inférieur à la CV peut signaler un surapprentissage de la sélection d'hyperparamètres ou une difficulté liée aux valeurs extrêmes du Test ; un Test supérieur est possible aussi (peu de faillites ⇒ forte variance). Le **niveau de base** (ligne grise) est la PR-AUC d'un classifieur aléatoire : toute expérience doit le dépasser nettement pour être utile.
"""))

    c.append(md(r"""
## 14. Conclusion intermédiaire

À compléter après exécution :

| Question | Votre constat |
|---|---|
| Performance de la baseline E1 (Recall, PR-AUC) | |
| PCA vs baseline (E2, E4 vs E1) | |
| AE vs PCA (E3 vs E2, E5 vs E4) | |
| Effet de 3 → 5 dimensions (PCA, AE) | |
| MLP (E6) vs SVM (E1) | |
| Stabilité : CV vs Test ? | |

**Garde-fous méthodologiques respectés dans ce notebook :** même partition, mêmes folds, même grille et même critère pour E1–E5, scaler/PCA/AE réajustés dans chaque fold, Test utilisé une seule fois par expérience, graine fixe, aucune sélection d'hyperparamètre sur le Test.

### Étape suivante
→ **`05_Evaluation_Analysis.ipynb`** : courbes ROC et Precision-Recall, matrices de confusion, intervalles de confiance *bootstrap*, comparaisons appariées et réponses aux sept questions d'analyse.
"""))

    return c

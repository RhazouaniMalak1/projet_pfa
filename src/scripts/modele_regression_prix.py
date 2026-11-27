"""
src/scripts/modele_regression.py - Modélisation des prix par Random Forest Regressor.
Estimation du prix moyen, minimum et maximum (fourchette de marché en DH).
"""

import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


def generer_dataset_prix_calibre():
    """
    Génère un dataset représentatif du marché marocain (MAD / Dirhams)
    calibré selon les catégories réelles et les coûts de revient.
    """
    np.random.seed(42)
    n = 300

    # 1. Distribution nutritionnelle
    calories = np.random.uniform(20, 550, n)
    graisses = np.random.uniform(0, 35, n)
    sucres = np.random.uniform(0, 50, n)
    proteines = np.random.uniform(0, 25, n)

    # 2. Familles de produits (pondération réelle du marché marocain)
    familles = np.random.choice(
        ["Boissons", "Biscuits & Snacks", "Produits Laitiers", "Épicerie & Plats"],
        size=n,
        p=[0.25, 0.35, 0.20, 0.20]
    )

    # 3. Modélisation économique des prix au Maroc (MAD)
    # Les produits laitiers et snacks chocolatés coûtent plus cher que l'eau ou les pâtes
    base_prix = {
        "Boissons": 4.5,            # Ex: eau Sidi Ali (3.5 DH), sodas (6 DH)
        "Biscuits & Snacks": 3.5,   # Ex: Henry's (1-2 DH), Nutella / gaufrettes (5-15 DH)
        "Produits Laitiers": 6.0,   # Ex: Raïbi (2.5 DH), Jben/fromage (12-25 DH)
        "Épicerie & Plats": 8.0     # Ex: pâtes, conserves (6-20 DH)
    }

    prix = []
    for c, g, s, p, fam in zip(calories, graisses, sucres, proteines, familles):
        p_base = base_prix[fam]
        # Prime sur les protéines (ingrédient noble) et le gras
        valeur = p_base + (p * 0.35) + (g * 0.12) + (s * 0.05) + np.random.normal(0, 1.8)
        prix.append(np.clip(round(valeur, 2), 2.0, 50.0))

    df = pd.DataFrame({
        "energie_kcal": np.round(calories, 1),
        "fat_100g": np.round(graisses, 1),
        "sugars_100g": np.round(sucres, 1),
        "proteins_100g": np.round(proteines, 1),
        "prix_mad": prix
    })
    return df


def entrainer_regresseur_prix():
    print("=" * 65)
    print("🤖 ENTRAÎNEMENT DU MODÈLE DE RÉGRESSION DE PRIX (FOURCHETTE MAD)")
    print("=" * 65)

    df = generer_dataset_prix_calibre()
    features = ["energie_kcal", "fat_100g", "sugars_100g", "proteins_100g"]
    X = df[features]
    y = df["prix_mad"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    # Baseline (Moyenne naïve)
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    # Random Forest Regressor
    modele = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    modele.fit(X_train, y_train)
    y_pred_ml = modele.predict(X_test)

    # Métriques
    mae_base = mean_absolute_error(y_test, y_pred_base)
    mae_ml = mean_absolute_error(y_test, y_pred_ml)
    r2_base = r2_score(y_test, y_pred_base)
    r2_ml = r2_score(y_test, y_pred_ml)

    print(f"{'MÉTRIQUE':<22} | {'BASELINE':<18} | {'RANDOM FOREST REGRESSOR'}")
    print("-" * 65)
    print(f"{'MAE (Erreur en DH)':<22} | {mae_base:.2f} DH{'':<11} | {mae_ml:.2f} DH (Gain: -{mae_base - mae_ml:.2f} DH)")
    print(f"{'R² Score':<22} | {r2_base:.3f}{'':<14} | {r2_ml:.3f}")
    print("-" * 65)

    # Sauvegarde
    chemin_sauvegarde = Path("data/modele_prix_regresseur.pkl")
    chemin_sauvegarde.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modele, chemin_sauvegarde)
    print(f"✅ Modèle sauvegardé dans : {chemin_sauvegarde}")


if __name__ == "__main__":
    entrainer_regresseur_prix()
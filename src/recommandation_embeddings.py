"""
src/recommandation_embeddings.py - Recherche de substituts culinaires par ingrédients.
"""

import numpy as np
import pandas as pd

_MODELE_EMBEDDINGS = None
_VECTEURS_DATASET_CACHE = None
_DF_CACHE = None


def _charger_ressources():
    global _MODELE_EMBEDDINGS, _VECTEURS_DATASET_CACHE, _DF_CACHE
    if _MODELE_EMBEDDINGS is None:
        try:
            from sentence_transformers import SentenceTransformer
            _MODELE_EMBEDDINGS = SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )
        except Exception:
            return None, pd.DataFrame(), None
    if _DF_CACHE is None:
        try:
            _DF_CACHE = pd.read_csv("data/openfoodfacts_clean.csv")
            textes = _DF_CACHE["ingredients_text"].fillna(
                _DF_CACHE["product_name"]
            ).tolist()
            _VECTEURS_DATASET_CACHE = _MODELE_EMBEDDINGS.encode(
                textes,
                normalize_embeddings=True,
            )
        except Exception:
            _DF_CACHE = pd.DataFrame()
            _VECTEURS_DATASET_CACHE = None
    return _MODELE_EMBEDDINGS, _DF_CACHE, _VECTEURS_DATASET_CACHE


def trouver_substituts_semantiques(produit_scanne: dict, top_k: int = 3) -> list[dict]:
    modele, df, vecteurs_db = _charger_ressources()
    if modele is None or df.empty or vecteurs_db is None:
        return []

    ingr_cible = (
        produit_scanne.get("ingredients")
        or (produit_scanne.get("off") or {}).get("ingredients")
        or produit_scanne.get("nom", "")
    )
    if not ingr_cible or len(str(ingr_cible).strip()) < 5:
        return []

    vect_cible = modele.encode([str(ingr_cible)], normalize_embeddings=True)[0]
    scores_similarite = np.dot(vecteurs_db, vect_cible)

    ns_cible = str(
        (produit_scanne.get("off") or {}).get("nutriscore", "E")
    ).upper()
    ordre_ns = {
        "A": 5, "B": 4, "C": 3, "D": 2, "E": 1,
        "UNKNOWN": 0, "INCONNU": 0,
    }
    val_ns_cible = ordre_ns.get(ns_cible, 1)
    candidats = []
    nom_exclu = str(
        produit_scanne.get("nom")
        or (produit_scanne.get("off") or {}).get("nom", "")
    ).lower()

    for idx, sim in enumerate(scores_similarite):
        if sim > 0.45:
            row = df.iloc[idx]
            if str(row["product_name"]).lower() != nom_exclu:
                ns_cand = str(row.get("nutriscore_grade", "E")).upper()
                if ordre_ns.get(ns_cand, 0) >= val_ns_cible:
                    candidats.append({
                        "nom": row["product_name"],
                        "nutriscore": ns_cand,
                        "similarite_recette": int(sim * 100),
                        "energie": row.get("energy_kcal", "N/A"),
                        "sucres": row.get("sugars_100g", "N/A"),
                    })

    candidats.sort(
        key=lambda item: (
            ordre_ns.get(item["nutriscore"], 0),
            item["similarite_recette"],
        ),
        reverse=True,
    )
    return candidats[:top_k]

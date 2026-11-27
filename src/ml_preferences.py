"""
src/ml_preferences.py - Apprentissage interactif des préférences de l'utilisateur.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


def preparer_vecteur_produit(produit: dict) -> list[float]:
    champs = produit.get("champs") or {}
    off = produit.get("off") or {}

    def _v(key_champs, key_off):
        valeur = champs.get(key_champs)
        if valeur not in [None, "inconnu"]:
            try:
                return float(valeur)
            except (TypeError, ValueError):
                pass
        valeur_off = off.get(key_off)
        if valeur_off not in [None, "inconnu"]:
            try:
                return float(valeur_off)
            except (TypeError, ValueError):
                pass
        return 0.0

    energie = _v("energie_kcal", "energie_kcal")
    gras = _v("graisses", "graisses_g")
    sucre = _v("sucres", "sucres_g")
    sel = _v("sel", "sel_g")
    nova_raw = off.get("nova")
    try:
        nova = float(nova_raw) if nova_raw not in [None, "inconnu"] else 3.0
    except (TypeError, ValueError):
        nova = 3.0

    return [energie, gras, sucre, sel, nova]


def entrainer_et_predire_affinite(
    produit_actuel: dict,
    historique_feedback: list[dict],
) -> int | None:
    if len(historique_feedback) < 4:
        return None

    X = [item["features"] for item in historique_feedback]
    y = [item["label"] for item in historique_feedback]
    if len(set(y)) < 2:
        return None

    try:
        clf = LogisticRegression(C=1.0, max_iter=200)
        clf.fit(np.asarray(X), np.asarray(y))
        vect_actuel = np.asarray([preparer_vecteur_produit(produit_actuel)])
        index_un = list(clf.classes_).index(1) if 1 in clf.classes_ else 1
        proba_achat = clf.predict_proba(vect_actuel)[0][index_un]
        return int(proba_achat * 100)
    except Exception:
        return None

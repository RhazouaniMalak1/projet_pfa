"""
tests/test_scoring.py - Validation des règles déterministes.
"""

import os
import sys

# Ajoute la racine du projet (C:\projet_pfa) au chemin de recherche Python
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.scoring import calculer_score_general, calculer_score_compatibilite

def test_score_produit_sain():
    nutriments = {
        "energie_kcal": 120.0,
        "graisses": 1.5,
        "sucres": 2.0,
        "proteines": 10.0,
        "sel": 0.2
    }
    res = calculer_score_general(nutriments)
    assert res["score"] is not None and res["score"] >= 60, "Un produit peu sucré doit avoir une score favorable"
    assert res["label"] in ["Très favorable", "Favorable"]

def test_securite_allergene():
    produit = {
        "ingredients": "Farine de blé (gluten), eau, sel.",
        "champs": {"sucres": 1.0, "sel": 0.1},
        "off": {}
    }
    profil = {"allergenes": ["Gluten"], "regime": "Aucun"}
    res = calculer_score_compatibilite(produit, profil)
    assert res["score"] == 0, "Un produit contenant un allergène déclaré doit recevoir un score de 0"
    assert res["statut"] == "DANGER"

def test_inconnu_nest_pas_absent():
    produit = {
        "ingredients": "inconnu",
        "champs": {},
        "off": {}
    }
    profil = {"allergenes": ["Lait"], "regime": "Aucun"}
    res = calculer_score_compatibilite(produit, profil)
    assert res["score"] <= 50, "Si l'ingrédient est inconnu, la compatibilité doit être plafonnée"

if __name__ == "__main__":
    test_score_produit_sain()
    test_securite_allergene()
    test_inconnu_nest_pas_absent()
    print("✅ Tous les tests unitaires ont été validés avec succès !")
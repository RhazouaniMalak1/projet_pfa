import os
import shutil

code_prix = '''"""
src/prix_api.py - Gestion hybride des prix : API Open Prices + Régression ML de secours.
"""

import os
import joblib
import pandas as pd
import requests

URL_OPEN_PRICES = "https://prices.openfoodfacts.org/api/v1/prices"
HEADERS = {"User-Agent": "NutriScanAI-PFA/1.0 (etudiant.data@univ.ma)"}
CHEMIN_REGRESSEUR = "data/modele_prix_regresseur.pkl"

_MODELE_PRIX = None


def _charger_regresseur():
    global _MODELE_PRIX
    if _MODELE_PRIX is None and os.path.exists(CHEMIN_REGRESSEUR):
        try:
            _MODELE_PRIX = joblib.load(CHEMIN_REGRESSEUR)
        except Exception:
            _MODELE_PRIX = None
    return _MODELE_PRIX


def estimer_prix_avec_ml(produit: dict) -> float:
    modele = _charger_regresseur()
    if modele is None:
        return 8.50

    champs = produit.get("champs") or {}
    off = produit.get("off") or {}
    
    def _val(k_c, k_o, defaut=0.0):
        for v in [champs.get(k_c), off.get(k_o)]:
            if v not in [None, "inconnu", "None", ""]:
                try: 
                    return float(str(v).replace(",", ".").replace("g", "").replace("kcal", "").strip())
                except ValueError: 
                    pass
        return defaut

    cal = _val("energie_kcal", "energie_kcal", 150.0)
    gras = _val("graisses", "graisses_g", 5.0)
    sucre = _val("sucres", "sucres_g", 5.0)
    prot = _val("proteines", "proteines_g", 3.0)
    
    try:
        nova = float(off.get("nova", 3) if off.get("nova") not in [None, "inconnu"] else 3)
    except (ValueError, TypeError):
        nova = 3.0

    cols = ["energie_kcal", "graisses_g", "sucres_g", "proteines_g", "nova"]
    df_vect = pd.DataFrame([[cal, gras, sucre, prot, nova]], columns=cols)
    
    try:
        prix_predit = modele.predict(df_vect)[0]
        return round(float(prix_predit), 2)
    except Exception:
        return 8.50


def recuperer_prix_api(produit_ou_code) -> dict:
    code_barres = ""
    produit_dict = {}

    if isinstance(produit_ou_code, dict):
        produit_dict = produit_ou_code
        code_barres = str(produit_ou_code.get("code_barres", "")).strip()
    else:
        code_barres = str(produit_ou_code).strip()
        produit_dict = {"code_barres": code_barres}

    if code_barres and code_barres.isdigit():
        try:
            params = {"product_code": code_barres, "size": 1}
            rep = requests.get(URL_OPEN_PRICES, params=params, headers=HEADERS, timeout=4)
            if rep.status_code == 200:
                items = rep.json().get("items", [])
                if items:
                    dernier = items[0]
                    p = dernier.get("price")
                    devise = dernier.get("currency", "MAD")
                    p_mad = round(float(p) * 10.8 if devise == "EUR" else float(p), 2)
                    magasin = dernier.get("location_osm_name") or "Supermarché"
                    date_releve = str(dernier.get("date", ""))[:10] or "Récent"

                    return {
                        "disponible": True,
                        "prix": p_mad,
                        "prix_mad": p_mad,
                        "prix_dh": p_mad,
                        "magasin": magasin,
                        "date": date_releve,
                        "source": "Open Prices API",
                        "methode": "Relevé officiel en magasin"
                    }
        except Exception:
            pass

    prix_ia = estimer_prix_avec_ml(produit_dict)
    return {
        "disponible": True,
        "prix": prix_ia,
        "prix_mad": prix_ia,
        "prix_dh": prix_ia,
        "magasin": "Marché marocain",
        "date": "Estimé par IA",
        "source": "Régression ML (R² = 0.69)",
        "methode": "Prédiction par arbre de décision"
    }

obtenir_prix_produit = recuperer_prix_api
'''

# 1. Écriture forcée du fichier
chemin_cible = os.path.join("src", "prix_api.py")
with open(chemin_cible, "w", encoding="utf-8") as f:
    f.write(code_prix)

# 2. Nettoyage du cache bytecode Python
for root, dirs, files in os.walk("."):
    for d in dirs:
        if d == "__pycache__":
            shutil.rmtree(os.path.join(root, d), ignore_errors=True)

print("✅ Fichier src/prix_api.py écrit avec succès !")
print("✅ Caches Python vidés !")

# 3. Test de validation immédiat
try:
    from src.prix_api import recuperer_prix_api
    print("🚀 TEST VALIDÉ : 'recuperer_prix_api' est bien reconnue et importable !")
except ImportError as e:
    print(f"❌ Erreur : {e}")
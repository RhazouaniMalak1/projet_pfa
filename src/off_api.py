import os
import json
import requests
from pathlib import Path

# En-tête obligatoire demandé par Open Food Facts
HEADERS = {
    "User-Agent": "ProjetPFA-Etiquettes/1.0 (etudiante; projet.etudiant@univ.fr)"
}

# Dossier pour sauvegarder les réponses en cache (Recommandation du guide)
RACINE_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_CACHE = RACINE_PROJET / "data" / "cache"
DOSSIER_CACHE.mkdir(parents=True, exist_ok=True)

def chercher_produit(code_barres: str) -> dict:
    """
    Interroge Open Food Facts par code-barres (S4).
    Gère le cache local et renvoie 'inconnu' pour les champs vides.
    """
    chemin_cache = os.path.join(DOSSIER_CACHE, f"{code_barres}.json")
    
    # 1. Vérifier si le produit est déjà en cache sur le PC
    if os.path.exists(chemin_cache):
        print(f"📦 [Cache local] Produit {code_barres} chargé sans appel Internet.")
        with open(chemin_cache, "r", encoding="utf-8") as f:
            produit_cache = json.load(f)

        # Compatibilité avec les anciens fichiers de cache créés avant l'ajout des catégories.
        if "categories" not in produit_cache:
            produit_cache["categories"] = ""
            with open(chemin_cache, "w", encoding="utf-8") as f:
                json.dump(produit_cache, f, indent=4, ensure_ascii=False)
        return produit_cache
            
    # 2. Sinon, interroger l'API Open Food Facts
    print(f"🌐 [API Internet] Interrogation d'Open Food Facts pour {code_barres}...")
    url = f"https://world.openfoodfacts.org/api/v2/product/{code_barres}.json"
    
    try:
        rep = requests.get(url, headers=HEADERS, timeout=15)
        if rep.status_code != 200:
            print(f"❌ Erreur HTTP {rep.status_code}")
            return None
            
        data = rep.json()
        if data.get("status") != 1:  # 1 = produit trouvé
            print("⚠️ Produit non trouvé dans la base.")
            return None
            
        p = data.get("product", {})
        n = p.get("nutriments", {})
        
        # Structure propre conforme au guide
        produit_structure = {
            "nom": p.get("product_name") or "inconnu",
            "categories": (
                p.get("categories")
                or (
                    ", ".join(p.get("categories_tags", []))
                    if isinstance(p.get("categories_tags"), list)
                    else p.get("categories_tags", "")
                )
                or ""
            ),
            "ingredients": p.get("ingredients_text") or "inconnu",
            "energie_kcal": n.get("energy-kcal_100g", "inconnu"),
            "graisses_g": n.get("fat_100g", "inconnu"),
            "sucres_g": n.get("sugars_100g", "inconnu"),
            "proteines_g": n.get("proteins_100g", "inconnu"),
            "sel_g": n.get("salt_100g", "inconnu"),
            # --- LES 3 INDICATEURS OFFICIELS ---
            "nutriscore": str(p.get("nutriscore_grade", "inconnu")).upper(),
            "nova": p.get("nova_group", "inconnu"),
            "ecoscore": str(p.get("ecoscore_grade", "inconnu")).upper(),
            "source": "Open Food Facts"
        }
        
        # 3. Sauvegarder dans le cache pour les prochains tests
        with open(chemin_cache, "w", encoding="utf-8") as f:
            json.dump(produit_structure, f, indent=4, ensure_ascii=False)
            
        return produit_structure
        
    except Exception as e:
        print(f"❌ Erreur de connexion : {e}")
        return None


def chercher_produit_par_nom(nom: str) -> dict | None:
    """Recherche Open Food Facts par mot-clé si aucun code-barres n'est visible."""
    if not nom or len(nom.strip()) < 3:
        return None

    url = "https://world.openfoodfacts.org/cgi/search.pl"
    params = {
        "search_terms": nom.strip(),
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 1
    }
    try:
        rep = requests.get(url, params=params, headers=HEADERS, timeout=6)
        if rep.status_code == 200:
            produits = rep.json().get("products", [])
            if produits:
                p = produits[0]
                n = p.get("nutriments", {})
                return {
                    "nom": p.get("product_name") or nom,
                    "categories": p.get("categories", ""),
                    "ingredients": p.get("ingredients_text", "inconnu"),
                    "energie_kcal": n.get("energy-kcal_100g", "inconnu"),
                    "graisses_g": n.get("fat_100g", "inconnu"),
                    "sucres_g": n.get("sugars_100g", "inconnu"),
                    "proteines_g": n.get("proteins_100g", "inconnu"),
                    "sel_g": n.get("salt_100g", "inconnu"),
                    "nutriscore": str(p.get("nutriscore_grade", "inconnu")).upper(),
                    "nova": p.get("nova_group", "inconnu"),
                    "source": "Open Food Facts (Recherche par nom)"
                }
    except Exception:
        pass
    return None

# --- TEST DIRECT SUR PRINCE DE LU ---
if __name__ == "__main__":
    code = "7622210449283"  # Prince de LU
    resultat = chercher_produit(code)
    
    print("\n" + "="*50)
    print("📋 FICHE PRODUIT RÉCUPÉRÉE D'OPEN FOOD FACTS :")
    print("="*50)
    if resultat:
        for cle, val in resultat.items():
            print(f"👉 {cle:15} : {val}")
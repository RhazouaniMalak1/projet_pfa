"""
src/recommandation.py - Sélection explicable et sécurisée d'alternatives saines.
Filtre strictement les allergènes (même cachés dans le nom), respecte la famille
et recharge automatiquement le cache si le catalogue CSV est modifié par l'admin.
"""

import os
import unicodedata
from pathlib import Path
import pandas as pd

from src.scoring import calculer_score_general, calculer_score_compatibilite

RACINE_PROJET = Path(__file__).resolve().parent.parent
CHEMIN_DATASET = RACINE_PROJET / "data" / "openfoodfacts_clean.csv"

_DF_CACHE = None
_CACHE_MTIME = None


def _sans_accents(texte: str) -> str:
    return unicodedata.normalize("NFKD", str(texte or "")).encode("ASCII", "ignore").decode("utf-8").lower()


def assigner_famille(cat: str) -> str:
    c = _sans_accents(cat)
    if any(m in c for m in [
        "boisson", "eau", "jus", "soda", "water", "drink", "biere", "the", "cafe",
        "sidi ali", "oulmes", "ain atlas", "ain soltane", "aquafina", "raibi", "coca", "pepsi",
    ]):
        return "Boissons"
    if any(m in c for m in [
        "biscuit", "cookie", "gateau", "chocolat", "bonbon", "confiserie", "marshmallow",
        "snack", "candy", "sweet", "chips", "pringles", "gaufr", "madeleine", "tartiner", "nutella",
    ]):
        return "Biscuits & Snacks"
    if any(m in c for m in ["lait", "yaourt", "fromage", "cheddar", "skyr", "dairy", "milk", "jben", "perly", "danino"]):
        return "Produits Laitiers"
    if any(m in c for m in ["pain", "brioche", "boulangerie", "wasa", "krisprolls", "cereale", "muesli"]):
        return "Boulangerie & Céréales"
    return "Épicerie & Plats"


def charger_dataset_prepare() -> pd.DataFrame:
    """Charge le CSV et invalide automatiquement le cache s'il a été modifié par l'admin."""
    global _DF_CACHE, _CACHE_MTIME
    if not CHEMIN_DATASET.exists():
        return pd.DataFrame()

    mtime = os.path.getmtime(CHEMIN_DATASET)
    if _DF_CACHE is not None and _CACHE_MTIME == mtime:
        return _DF_CACHE

    df = pd.read_csv(CHEMIN_DATASET)
    if "product_name" in df.columns:
        categories = df["categories"].fillna("") if "categories" in df.columns else ""
        noms = df["product_name"].fillna("")
        sources = (categories.astype(str) + " " + noms.astype(str)) if isinstance(categories, pd.Series) else noms.astype(str)
        df["famille"] = sources.apply(assigner_famille)

    _DF_CACHE = df
    _CACHE_MTIME = mtime
    return _DF_CACHE


def _est_sur_pour_profil(row: dict, profil: dict) -> bool:
    """Vérification de sécurité stricte sur le nom + ingrédients + allergènes du candidat."""
    nom = _sans_accents(row.get("product_name", ""))
    ingr = _sans_accents(row.get("ingredients_text", ""))
    allerg_tags = _sans_accents(row.get("allergens_tags", "") or row.get("allergens", ""))
    texte_complet = f"{nom} {ingr} {allerg_tags}".strip()

    allergenes_u = [_sans_accents(a) for a in profil.get("allergenes", [])]

    # Si l'utilisateur a des allergènes et que le produit n'a aucune info d'ingrédients ni label sûr, on ne le propose pas
    if allergenes_u and len(ingr) < 3 and "eau" not in nom:
        # Exception : si on reconnaît déjà explicitement l'allergène dans le nom (ex: Pain de mie), on bloque ci-dessous de toute façon
        pass

    mots_par_allergene = {
        "gluten": [
            "gluten", "ble", "seigle", "orge", "avoine", "epeautre", "kamut", "froment",
            "farine", "pain", "biscuit", "brioche", "pates", "couscous", "semoule", "malt", "chapelure",
        ],
        "lait": ["lait", "lactose", "beurre", "creme", "fromage", "yaourt", "caseine", "lactoserum", "jben"],
        "arachide": ["arachide", "cacahuete", "peanut"],
        "soja": ["soja", "soy", "tofu"],
        "oeuf": ["oeuf", "egg", "albumine"],
        "poisson": ["poisson", "thon", "saumon", "sardine", "fish"],
    }

    for al in allergenes_u:
        if al == "gluten" and ("sans gluten" in texte_complet or "gluten free" in texte_complet):
            continue
        mots_interdits = mots_par_allergene.get(al, [al])
        if any(m in texte_complet for m in mots_interdits):
            return False

    if profil.get("sans_porc"):
        if any(m in texte_complet for m in ["porc", "jambon", "lard", "gelatine", "bacon", "saucisson", "pork"]):
            return False

    if profil.get("sans_alcool"):
        if any(m in texte_complet for m in ["alcool", "vin ", "biere", "rhum", "liqueur", "ethanol", "alcohol"]):
            return False

    if profil.get("regime") in ("Végan", "Végétarien"):
        if any(m in texte_complet for m in ["viande", "poulet", "boeuf", "dinde", "poisson", "thon", "saumon", "porc", "gelatine"]):
            return False
        if profil.get("regime") == "Végan" and any(m in texte_complet for m in ["lait", "fromage", "yaourt", "oeuf", "miel", "beurre"]):
            return False

    # Si l'utilisateur a des allergènes stricts et que le produit n'a pas de liste d'ingrédients connue, prudence : on exclut
    if allergenes_u and len(ingr.strip()) < 3 and "eau" not in texte_complet:
        return False

    return True


def recommander_alternatives(
    produit_scanne: dict,
    profil_utilisateur: dict,
    n: int = 3,
) -> list[dict]:
    df = charger_dataset_prepare()
    if df.empty or "product_name" not in df.columns:
        return []

    off_scanne = produit_scanne.get("off") or {}
    famille_ia = produit_scanne.get("famille_ia")

    # Priorité : famille ML fiable -> catégorie OFF -> nom du produit
    if famille_ia and famille_ia not in ("Non classé", "Incertaine", "À confirmer"):
        famille_cible = "Épicerie & Plats" if famille_ia == "Épicerie & Plats" else famille_ia
    else:
        texte_cat = (
            str(off_scanne.get("categories", "") or "")
            + " "
            + str(off_scanne.get("nom", "") or "")
        ).strip()
        if not texte_cat or texte_cat.lower() == "produit scanné":
            # Produit totalement non identifié (ex: photo de code-barres seul sans nutriments) -> ne pas inventer de catégorie
            return []
        famille_cible = assigner_famille(texte_cat)

    nom_exclu = str(
        off_scanne.get("nom", "") or produit_scanne.get("nom", "")
    ).strip().lower()

    noms = df["product_name"].fillna("").astype(str).str.strip().str.lower()
    candidats = df[(df["famille"] == famille_cible) & (noms != nom_exclu)]
    if candidats.empty:
        return []

    score_ref = (produit_scanne.get("eval_generale") or {}).get("score")
    resultats = []

    for row in candidats.to_dict(orient="records"):
        if not _est_sur_pour_profil(row, profil_utilisateur):
            continue

        # Ignorer les produits sans aucune donnée nutritionnelle
        if pd.isna(row.get("energy_kcal")) and pd.isna(row.get("sugars_100g")) and pd.isna(row.get("fat_100g")):
            continue

        dict_nutr = {
            "energie_kcal": row.get("energy_kcal"),
            "graisses": row.get("fat_100g"),
            "sucres": row.get("sugars_100g"),
            "proteines": row.get("proteins_100g"),
            "sel": row.get("salt_100g"),
        }
        ingr_cand = str(row.get("ingredients_text") or "")
        ns_cand = str(row.get("nutriscore_grade") or "INCONNU")
        nova_cand = str(row.get("nova_group") or "INCONNU")

        mock_prod = {
            "nom": row.get("product_name") or "Alternative",
            "ingredients": ingr_cand,
            "champs": {**dict_nutr, "ingredients": ingr_cand},
            "off": {**dict_nutr, "ingredients": ingr_cand, "nutriscore": ns_cand, "nova": nova_cand},
        }

        eval_globale = calculer_score_general(dict_nutr, ns_cand, nova_cand)
        eval_profil = calculer_score_compatibilite(mock_prod, profil_utilisateur)

        score_global = eval_globale.get("score")
        score_profil = eval_profil.get("score")
        if score_global is None or score_profil == 0:
            continue
        if score_ref is not None and score_global < score_ref:
            continue

        score_mixte = (score_global * 0.4) + (score_profil * 0.6)

        gains = []
        sucre_ref = (produit_scanne.get("champs") or {}).get("sucres")
        sucre_candidat = row.get("sugars_100g")
        if sucre_ref not in [None, "inconnu"] and pd.notnull(sucre_candidat):
            try:
                diff_s = float(sucre_ref) - float(sucre_candidat)
                if diff_s > 3:
                    gains.append(f"-{diff_s:.1f}g de sucre")
            except (ValueError, TypeError):
                pass

        resultats.append({
            "nom": row.get("product_name", "Produit"),
            "nutriscore": ns_cand.upper() if ns_cand != "INCONNU" else "N/A",
            "score_general": score_global,
            "score_profil": score_profil,
            "score_mixte": score_mixte,
            "gains": gains,
            "nutriments": dict_nutr,
        })

    resultats.sort(key=lambda x: x["score_mixte"], reverse=True)
    return resultats[:n]


trouver_alternatives_saines = recommander_alternatives
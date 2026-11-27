"""
app.py - Plateforme Nutritionnelle Multimodale & Supervision MLOps (NutriScan Enterprise).
Design System : Obsidian Slate / Precision SaaS.
"""

# --- RÉSOLUTIONS CRITIQUES DLL WINDOWS ---
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
try:
    import torch
except Exception:
    pass
# ----------------------------------------

import base64
import uuid
import hashlib
import math
import unicodedata
from datetime import datetime, time
from pathlib import Path
import re
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# Base de données & Authentification (Schéma 9 tables)
from src.database import (
    authentifier_utilisateur,
    inscrire_utilisateur,
    sauvegarder_preferences_utilisateur,
    recuperer_historique_utilisateur,
    supprimer_scan_utilisateur,
    renommer_scan_utilisateur,
    recuperer_bilan_journalier,
    initialiser_base_et_admin,
    logger_scan,
    logger_rag,
    ajouter_favori,
    recuperer_favoris_utilisateur,
    supprimer_favori,
    enregistrer_comparaison,
    recuperer_comparaisons_utilisateur,
    DOSSIER_IMAGES_SCANS,
)

# Modules ML / OCR / RAG
from src.pipeline import analyser_image
from src.qualite_image import verifier_flou_image
from src.scoring import (
    calculer_score_general,
    calculer_score_compatibilite,
)
from src.visualisations import creer_donut_score
from src.recommandation import recommander_alternatives
from src.off_api import chercher_produit
from src.scripts.rag_s6 import expliquer_additif_rag
from src.assistant_llm import (
    repondre_chat_avec_contexte,
    suggerer_recettes_saines,
    generer_bilan_pedagogique_humain,
)
from src.comparateur import arbitrer_achat_produits, generer_texte_comparaison_humain
from src.prix_api import recuperer_prix_api
from src.xai import expliquer_prediction_famille
from src.audit_marketing import verifier_origine_maroc, detecter_greenwashing

# Initialisation de la base SQLite exécutée UNE SEULE FOIS au démarrage
@st.cache_resource
def demarrer_base_de_donnees():
    initialiser_base_et_admin()
    return True

demarrer_base_de_donnees()


@st.cache_resource
def charger_modele_famille():
    chemins = [
        Path("data/modele_famille.pkl"),
        Path("src/scripts/data/modele_famille.pkl"),
    ]
    for p in chemins:
        if p.exists():
            try:
                return joblib.load(p)
            except Exception:
                pass
    return None


modele_famille_ml = charger_modele_famille()

st.set_page_config(page_title="NutriScan Enterprise", page_icon="", layout="wide")
DISCLAIMER = "Notice indicative issue de l'analyse multimodale automatisée. Ne constitue pas une prescription médicale."


# ================= INJECTION CSS GLOBAL "OBSIDIAN ENTERPRISE" =================
st.markdown("""
<style>
.stApp {
    background-color: #06090e !important;
    color: #f1f5f9 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
}
section[data-testid="stSidebar"] {
    background-color: #0b0f17 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.07) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label div:first-child:not(:last-child) {
    display: none !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label input[type="radio"] {
    position: absolute !important;
    opacity: 0 !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label {
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    background: rgba(255, 255, 255, 0.02) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    padding: 9px 14px !important;
    margin-bottom: 6px !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:hover {
    background: rgba(255, 255, 255, 0.05) !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.14) 0%, rgba(16, 185, 129, 0.02) 100%) !important;
    border: 1px solid rgba(16, 185, 129, 0.4) !important;
    box-shadow: 0 0 16px rgba(16, 185, 129, 0.1) !important;
}
div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
    color: #34d399 !important;
    font-weight: 600 !important;
}
.obsidian-card {
    background: #0d131f;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 14px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
}
.divider-container {
    display: flex;
    align-items: center;
    text-align: center;
    margin: 20px 0;
    color: #475569;
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-weight: 600;
}
.divider-container::before, .divider-container::after {
    content: '';
    flex: 1;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
}
.divider-container:not(:empty)::before { margin-right: 1.2em; }
.divider-container:not(:empty)::after { margin-left: 1.2em; }
</style>
""", unsafe_allow_html=True)


def to_float(valeur, defaut=np.nan):
    if valeur in [None, "inconnu", "none", "n/a", "", "nan", np.nan]:
        return defaut
    try:
        if isinstance(valeur, float) and math.isnan(valeur):
            return defaut
        propre = str(valeur).replace("g", "").replace("kcal", "").replace("<", "").replace(">", "").strip()
        f = float(propre.replace(",", "."))
        return defaut if math.isnan(f) else f
    except (ValueError, TypeError):
        return defaut


def nan_to_none(valeur):
    if valeur is None or (isinstance(valeur, float) and math.isnan(valeur)):
        return None
    return float(valeur)


def extraire_nutriments(res: dict) -> tuple[float, float, float, float, float]:
    champs = res.get("champs") or {}
    nutr_u = (res.get("document_universel") or {}).get("nutrition", {})
    off_d = (res.get("off") or {}).get("nutriments") or res.get("off") or {}

    def _lire(*cles):
        sources = [
            champs,
            nutr_u,
            off_d,
            (res.get("off") or {}).get("nutrition", {}),
            (res.get("off") or {}).get("nutriments", {}),
            res.get("nutrition", {}),
        ]
        for cle in cles:
            if not cle:
                continue
            for src in sources:
                if isinstance(src, dict):
                    val = src.get(cle)
                    if val not in [None, "inconnu", "None", "", "nan", np.nan]:
                        return to_float(val)
        return np.nan

    energie = _lire("energie_kcal", "energy_kcal", "energy-kcal_100g")
    gras = _lire("graisses", "graisses_g", "fat_100g", "fat", "lipides")
    sucre = _lire("sucres", "sucres_g", "sugars_100g", "sugars", "sugar")
    prot = _lire("proteines", "proteines_g", "proteins_100g", "proteins")
    sel = _lire("sel", "sel_g", "salt_100g", "salt")
    return energie, gras, sucre, prot, sel


# ================= PARSER DE PROFIL INTELLIGENT =================
def parser_profil_naturel(texte: str, profil_actuel: dict) -> tuple[dict, list[str]]:
    t = texte.lower()
    t_clean = unicodedata.normalize("NFKD", t).encode("ASCII", "ignore").decode("utf-8")
    p = profil_actuel.copy()
    p["allergenes"] = list(p.get("allergenes", []))
    p["profils_sante"] = list(p.get("profils_sante", []))
    confirmations = []

    if any(w in t_clean for w in ["vegan", "vegetalien", "vege", "100% vegetal"]):
        p["regime"] = "Végan"
        p["sans_porc"] = True
        confirmations.append("Régime Végan")
    elif any(w in t_clean for w in ["vegetarien", "sans viande"]):
        p["regime"] = "Végétarien"
        p["sans_porc"] = True
        confirmations.append("Régime Végétarien")

    if any(w in t_clean for w in ["porc", "halal", "casher", "cochon", "lard"]):
        p["sans_porc"] = True
        confirmations.append("Exclusion Porc (Halal)")
    if any(w in t_clean for w in ["alcool", "vin", "biere", "liqueur"]):
        p["sans_alcool"] = True
        confirmations.append("Exclusion Alcool")

    if any(w in t_clean for w in ["hypertension", "tension", "sel", "sale", "cardiaque"]):
        if "Hypertension" not in p["profils_sante"]:
            p["profils_sante"].append("Hypertension")
        p["peu_de_sel"] = True
        confirmations.append("Contrôle Sodium (Hypertension)")

    if any(w in t_clean for w in ["diabet", "sucre", "glycemie"]):
        if "Diabète" not in p["profils_sante"]:
            p["profils_sante"].append("Diabète")
        p["peu_de_sucre"] = True
        confirmations.append("Régulation Glucidique (Diabète)")

    if any(w in t_clean for w in ["cholesterol", "gras", "lipide", "fat", "graisse"]):
        if "Cholestérol" not in p["profils_sante"]:
            p["profils_sante"].append("Cholestérol")
        p["peu_de_gras"] = True
        confirmations.append("Surveillance Lipides (Cholestérol)")

    if any(w in t_clean for w in ["sport", "sportif", "muscu", "fitness"]):
        if "Sportifs" not in p["profils_sante"]:
            p["profils_sante"].append("Sportifs")
        confirmations.append("Profil Sportif / Hyperprotéiné")

    for mots_cle, label_sante in [
        (["obesit", "surpoids", "maigrir", "perte de poids"], "Surpoids / Obésité"),
        (["renal", "rein"], "Insuffisance rénale"),
        (["enceinte", "grossesse"], "Femme enceinte"),
        (["enfant", "bebe"], "Enfants"),
    ]:
        if any(w in t_clean for w in mots_cle) and label_sante not in p["profils_sante"]:
            p["profils_sante"].append(label_sante)
            confirmations.append(f"Suivi : {label_sante}")

    mapping_all = {
        "gluten": "Gluten", "glutten": "Gluten", "ble": "Gluten", "coeliaque": "Gluten", "celiaque": "Gluten",
        "lait": "Lait", "lactose": "Lait",
        "oeuf": "Oeuf", "oeufs": "Oeuf",
        "arachide": "Arachide", "cacahuete": "Arachide",
        "noix": "Fruits à coque", "amande": "Fruits à coque", "noisette": "Fruits à coque", "fruits a coque": "Fruits à coque", "pistache": "Fruits à coque",
        "soja": "Soja",
        "poisson": "Poisson",
        "crustace": "Crustacés", "crevette": "Crustacés",
        "mollusque": "Mollusques",
        "sesame": "Sésame",
        "moutarde": "Moutarde",
        "celeri": "Céleri",
        "lupin": "Lupin",
        "sulfite": "Sulfites",
    }
    for mot, nom_all in mapping_all.items():
        if mot in t_clean and nom_all not in p["allergenes"]:
            p["allergenes"].append(nom_all)
            confirmations.append(f"Allergène exclu : {nom_all}")

    if not confirmations:
        confirmations.append("Standard")

    p["profil_configure"] = True
    return p, confirmations


# ================= PIPELINE UNIFIÉ D'ANALYSE & PERSISTANCE D'IMAGE =================
def sauvegarder_image_scan(octets: bytes) -> Path:
    """Enregistre l'image capturée dans data/scans_images/ pour historique & diagnostic admin."""
    DOSSIER_IMAGES_SCANS.mkdir(parents=True, exist_ok=True)
    nom_fichier = f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
    chemin = DOSSIER_IMAGES_SCANS / nom_fichier
    with open(chemin, "wb") as f:
        f.write(octets)
    return chemin


def enregistrer_duel_en_base(prod_1: dict, prod_2: dict, bilan_duel: dict, verdict_txt: str):
    """Persiste la comparaison entre deux produits dans la table `comparisons`."""
    id_u = st.session_state["user_connecte"]["id"] if st.session_state.get("user_connecte") else None
    score_1 = (prod_1.get("eval_compatibilite") or {}).get("score") or (prod_1.get("eval_generale") or {}).get("score")
    score_2 = (prod_2.get("eval_compatibilite") or {}).get("score") or (prod_2.get("eval_generale") or {}).get("score")
    enregistrer_comparaison(
        user_id=id_u,
        scan_a_id=prod_1.get("scan_id"),
        scan_b_id=prod_2.get("scan_id"),
        score_a=score_1,
        score_b=score_2,
        verdict=verdict_txt,
    )


def executer_pipeline_scan_image(octets: bytes, code_secours: str = ""):
    """Exécute le pipeline complet (flou -> OCR -> OFF -> Scoring -> ML -> Prix -> SQLite)."""
    chemin_persistant = sauvegarder_image_scan(octets)

    with st.chat_message("assistant"):
        with st.status("Traitement du pipeline optique et décisionnel...", expanded=True) as status:
            flou, score_flou = verifier_flou_image(str(chemin_persistant), seuil=80.0)
            res = analyser_image(str(chemin_persistant), code_barres_force=code_secours.strip() or None)

            source_donnees = "OCR"
            if res.get("off") and (res.get("off") or {}).get("nom") not in [None, "inconnu"]:
                if not (res.get("champs") or {}).get("energie_kcal"):
                    source_donnees = "base"

            if not res.get("off") or (res.get("off") or {}).get("nom") in [None, "inconnu"]:
                texte_ocr = str(res.get("texte") or "")
                for ligne in texte_ocr.split("\n"):
                    chiffres_seuls = re.sub(r"\D", "", ligne)
                    if len(chiffres_seuls) in [8, 12, 13, 14]:
                        prod_cb = chercher_produit(chiffres_seuls)
                        if prod_cb:
                            res["off"] = prod_cb
                            res["code_barres"] = chiffres_seuls
                            source_donnees = "base" if not (res.get("champs") or {}).get("energie_kcal") else "OCR"
                            break

            nutr_data = res.get("champs") or {}
            off_d = res.get("off") or {}
            res["eval_generale"] = calculer_score_general(
                nutr_data, off_d.get("nutriscore", "INCONNU"), off_d.get("nova", "INCONNU")
            )
            res["eval_compatibilite"] = calculer_score_compatibilite(res, st.session_state["profil"])
            status.update(label="Diagnostic nutritionnel consolidé", state="complete", expanded=False)

        if flou:
            st.warning(f"Gradation de netteté insuffisante ({score_flou:.1f} < seuil 80.0). Inférence sous incertitude optique.")

        nom_p = (res.get("off") or {}).get("nom") or res.get("nom") or "Produit scanné"
        cb_p = res.get("code_barres") or (res.get("off") or {}).get("code") or ""
        e_p, g_p, s_p, pr_p, sel_p = extraire_nutriments(res)
        id_u = st.session_state["user_connecte"]["id"] if st.session_state.get("user_connecte") else None

        famille_ia = res.get("eval_generale", {}).get("categorie") or "Non classé"
        explication_ia = None
        df_features = pd.DataFrame(
            [[e_p, g_p, s_p, pr_p, sel_p]],
            columns=["energy_kcal", "fat_100g", "sugars_100g", "proteins_100g", "salt_100g"],
        )

        if modele_famille_ml:
            try:
                explication_ia = expliquer_prediction_famille(modele_famille_ml, df_features)
                if explication_ia and explication_ia.get("disponible"):
                    famille_ia = explication_ia.get("classe", famille_ia)
                else:
                    famille_ia = modele_famille_ml.predict(df_features)[0]
            except Exception:
                pass

        conf_reelle = 75.0
        if explication_ia and explication_ia.get("confiance") is not None:
            conf_reelle = float(explication_ia["confiance"])
        elif modele_famille_ml and not df_features.isna().all().all():
            try:
                probas = modele_famille_ml.predict_proba(df_features)[0]
                conf_reelle = float(np.max(probas) * 100)
            except Exception:
                pass
        if flou:
            conf_reelle = min(conf_reelle, 55.0)

        nb_manquants_scan = sum(1 for v in [e_p, g_p, s_p, pr_p, sel_p] if v is None or (isinstance(v, float) and math.isnan(v)))
        if conf_reelle >= 55.0 and nb_manquants_scan < 3:
            res["famille_ia"] = famille_ia
        res["alternatives"] = recommander_alternatives(res, st.session_state["profil"], n=3)

        donnees_prix = recuperer_prix_api({
            "code": cb_p,
            "energie_kcal": e_p,
            "fat_100g": g_p,
            "sugars_100g": s_p,
            "proteins_100g": pr_p,
        })
        prix_est, prix_min, prix_max = None, None, None
        if donnees_prix and donnees_prix.get("disponible"):
            prix_est = donnees_prix.get("prix_estime") or donnees_prix.get("prix")
            prix_min = donnees_prix.get("prix_min")
            prix_max = donnees_prix.get("prix_max")

        scan_id = logger_scan(
            user_id=id_u,
            code_barres=cb_p,
            nom_produit=nom_p,
            classe_ia=famille_ia,
            confiance_ia=round(conf_reelle, 1),
            energie_kcal=nan_to_none(e_p),
            sucres_g=nan_to_none(s_p),
            sel_g=nan_to_none(sel_p),
            prix_estime_dh=prix_est,
            prix_min=prix_min,
            prix_max=prix_max,
            image_path=str(chemin_persistant),
            source=source_donnees,
        )
        res["scan_id"] = scan_id
        res["image_path"] = str(chemin_persistant)

        # Gestion Scénario Duel
        if st.session_state.get("mode_comparaison") == "attente_p1":
            st.session_state["produit_duel_1"] = res
            st.session_state["mode_comparaison"] = "attente_p2"
            st.session_state["historique_produits"].append(res)
            st.session_state["dernier_produit"] = res
            st.session_state["messages"].append({"role": "assistant", "type": "analyse", "data": res})
            st.session_state["messages"].append({
                "role": "assistant",
                "type": "text",
                "content": f"Élément initial consigné : **{nom_p}**. Transmettez la seconde étiquette.",
            })
            st.rerun()

        elif st.session_state.get("mode_comparaison") == "attente_p2":
            prod_1 = st.session_state["produit_duel_1"]
            st.session_state["mode_comparaison"] = None
            st.session_state["produit_duel_1"] = None
            st.session_state["historique_produits"].append(res)
            st.session_state["dernier_produit"] = res
            bilan_duel = arbitrer_achat_produits(prod_1, res, st.session_state["profil"])
            texte_comp = generer_texte_comparaison_humain(bilan_duel)
            enregistrer_duel_en_base(prod_1, res, bilan_duel, texte_comp)
            st.session_state["messages"].append({"role": "assistant", "type": "analyse", "data": res})
            st.session_state["messages"].append({
                "role": "assistant",
                "type": "text",
                "content": f"**Arbitrage comparatif complété :**\n\n{texte_comp}",
            })
            st.rerun()

        else:
            st.session_state["historique_produits"].append(res)
            st.session_state["dernier_produit"] = res
            st.session_state["messages"].append({"role": "assistant", "type": "analyse", "data": res})
            st.rerun()


def reinitialiser_session_complete():
    for k in ["user_connecte", "dernier_produit", "mode_comparaison", "produit_duel_1", "last_camera_hash"]:
        st.session_state[k] = None
    st.session_state["session_demarree"] = False
    st.session_state["historique_produits"] = []
    st.session_state["profil"] = {
        "allergenes": [], "regime": "Aucun", "sans_porc": False, "sans_alcool": False,
        "peu_de_sucre": False, "peu_de_sel": False, "peu_de_gras": False,
        "profils_sante": [], "profil_configure": False,
    }
    st.session_state["messages"] = [{
        "role": "assistant",
        "type": "accueil",
        "content": (
            "**NutriScan opérationnel.**\n\n"
            "Prenez une photo d'étiquette ou posez votre question ci-dessous."
        ),
    }]


def _ingredients_valides(res: dict) -> str:
    candidats = [
        (res.get("champs") or {}).get("ingredients"),
        (res.get("off") or {}).get("ingredients"),
        (res.get("document_universel") or {}).get("ingredients"),
        (res.get("document_universel") or {}).get("ingredients_text"),
    ]
    for val in candidats:
        if isinstance(val, list) and val:
            txt = ", ".join(str(x) for x in val).strip()
        else:
            txt = str(val or "").strip()
        if txt.lower() not in {"", "inconnu", "none", "nan", "n/a", "[]", "non renseigné"} and len(txt) >= 5:
            return txt
    return ""


def appliquer_securite_allergenes(res: dict, profil: dict, score_comp: dict) -> dict:
    sc = dict(score_comp or {})
    contraintes = list(profil.get("allergenes", []))
    if profil.get("sans_porc"):
        contraintes.append("Porc / Gélatine")
    if profil.get("sans_alcool"):
        contraintes.append("Alcool")
    if profil.get("regime", "Aucun") != "Aucun":
        contraintes.append(f"Régime {profil['regime']}")

    ingr_txt = _ingredients_valides(res)
    sc["verif_incomplete"] = False
    if contraintes and not ingr_txt:
        sc["verif_incomplete"] = True
        sc["contraintes_non_verifiees"] = contraintes
        sc["score"] = min(int(sc.get("score", 100)), 60)
        sc["couleur"] = "#f59e0b"
    return sc


# ================= INITIALISATION SESSION =================
if "profil" not in st.session_state:
    st.session_state["profil"] = {
        "allergenes": [], "regime": "Aucun", "sans_porc": False, "sans_alcool": False,
        "peu_de_sucre": False, "peu_de_sel": False, "peu_de_gras": False,
        "profils_sante": [], "profil_configure": False,
    }

for cle_def, val_def in [
    ("mode_comparaison", None),
    ("produit_duel_1", None),
    ("user_connecte", None),
    ("session_demarree", False),
    ("historique_produits", []),
    ("dernier_produit", None),
    ("last_camera_hash", None),
]:
    if cle_def not in st.session_state:
        st.session_state[cle_def] = val_def

if "messages" not in st.session_state:
    st.session_state["messages"] = [{
        "role": "assistant",
        "type": "accueil",
        "content": (
            "**NutriScan opérationnel.**\n\n"
            "Analyse multimodale active : **PaddleOCR PP-OCRv6**, **Classification Random Forest**, "
            "**RAG Réglementaire (ANSES / EFSA)** et **Audit de Formulation**.\n\n"
            "Utilisez la **caméra du téléphone** ci-dessus ou déposez une photo d'étiquette dans le chat, "
            "interrogez un additif (ex: *E250*), ou tapez **« comparer 2 produits »**."
        ),
    }]


# =====================================================================
# ÉCRAN D'ACCUEIL : DISPOSITION CENTRÉE, TITRE CINÉMATIQUE & FORMULAIRE LARGE
# =====================================================================
def _evaluer_force_mdp(mdp: str) -> tuple[str, str, int]:
    if not mdp:
        return "", "#475569", 0
    score = 0
    if len(mdp) >= 6:
        score += 1
    if len(mdp) >= 8:
        score += 1
    if any(c.isupper() for c in mdp) and any(c.islower() for c in mdp):
        score += 1
    if any(c.isdigit() for c in mdp):
        score += 1
    if any(not c.isalnum() for c in mdp):
        score += 1
    if score <= 2:
        return "Faible", "#ef4444", 33
    if score <= 3:
        return "Moyen", "#f59e0b", 66
    return "Fort", "#10b981", 100


def _obtenir_url_fond_login() -> str:
    """Charge data/login_bg.jpg si présent, sinon l'image du rayon en haute résolution."""
    chemins = [Path("data/login_bg.jpg"), Path("data/login_bg.png"), Path("login_bg.jpg")]
    for p in chemins:
        if p.exists():
            try:
                ext = p.suffix.lower().replace(".", "")
                mime = "image/png" if ext == "png" else "image/jpeg"
                b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
                return f"data:{mime};base64,{b64}"
            except Exception:
                pass
    return "https://images.unsplash.com/photo-1578916171728-46686eac8d58?auto=format&fit=crop&w=1920&q=80"


if not st.session_state["user_connecte"] and not st.session_state["session_demarree"]:
    url_fond = _obtenir_url_fond_login()

    css_accueil = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    /* Masquer la sidebar & le header Streamlit */
    section[data-testid="stSidebar"], header[data-testid="stHeader"] {{
        display: none !important;
    }}

    /* Mise en page globale : 100vh sans scroll, centré verticalement */
    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 1.5rem !important;
        max-width: 1100px !important;
        min-height: 100vh !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        align-items: center !important;
    }}

    /* Fond plein écran : photo avec voile sombre uniforme à 78% */
    .stApp {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        background: transparent !important;
    }}
    .stApp::before {{
        content: "" !important;
        position: fixed !important;
        top: 0 !important; left: 0 !important; right: 0 !important; bottom: 0 !important;
        background-image:
            linear-gradient(rgba(10, 15, 26, 0.78), rgba(10, 15, 26, 0.80)),
            url('{url_fond}') !important;
        background-size: cover !important;
        background-position: center center !important;
        pointer-events: none !important;
        z-index: -1 !important;
    }}

    /* ================= ANIMATION CINÉMATIQUE PROGRESSIVE (TEMPS ÉTIRÉ) ================= */
    @keyframes titleWordRevealSlow {{
        0% {{
            opacity: 0;
            transform: translateY(22px);
            filter: blur(7px);
        }}
        100% {{
            opacity: 1;
            transform: translateY(0);
            filter: blur(0);
        }}
    }}

    .hero-container {{
        text-align: center;
        margin-bottom: 22px;
    }}
    .hero-title {{
        font-size: 52px;
        font-weight: 800;
        line-height: 1.15;
        color: #ffffff;
        margin: 12px 0 10px 0;
        letter-spacing: -0.03em;
    }}
    .anim-word {{
        display: inline-block;
        opacity: 0;
        animation: titleWordRevealSlow 1.0s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }}
    .w-scannez   {{ animation-delay: 0.30s; }}
    .w-comprenez {{ animation-delay: 1.20s; }}
    .w-choisissez{{ animation-delay: 2.10s; }}
    .w-mieux     {{
        animation-delay: 2.90s;
        animation-duration: 1.1s;
        color: #10B981;
        font-weight: 900;
        text-shadow: 0 0 16px rgba(16, 185, 129, 0.45);
    }}

    .keywords-line {{
        font-size: 14px;
        font-weight: 500;
        color: #94A3B8;
        letter-spacing: 0.05em;
        margin-top: 6px;
        opacity: 0;
        animation: titleWordRevealSlow 0.9s cubic-bezier(0.16, 1, 0.3, 1) 3.60s forwards;
    }}
    .keywords-line span {{
        color: #CBD5E1;
    }}

    /* ================= CARTE FORMULAIRE CENTRÉE, ÉLARGIE & 100% OPAQUE ================= */
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: #0D1526 !important;
        background-color: #0D1526 !important;
        border: 1px solid #1E293B !important;
        border-radius: 16px !important;
        padding: 26px 32px !important;
        box-shadow: 0 24px 50px rgba(0, 0, 0, 0.75) !important;
        max-width: 520px !important;
        width: 100% !important;
        margin: 0 auto !important;
    }}

    /* Bascule Connexion / Inscription */
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stRadio"] div[role="radiogroup"] {{
        display: flex !important;
        flex-direction: row !important;
        background: #060B14 !important;
        border: 1px solid #1E293B !important;
        border-radius: 8px !important;
        padding: 3px !important;
        gap: 3px !important;
        margin-bottom: 16px !important;
    }}
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stRadio"] div[role="radiogroup"] label {{
        flex: 1 !important;
        width: auto !important;
        justify-content: center !important;
        margin: 0 !important;
        padding: 8px 14px !important;
        border-radius: 6px !important;
        border: none !important;
        background: transparent !important;
        transition: all 0.2s ease !important;
    }}
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
        background: rgba(16, 185, 129, 0.22) !important;
        border: 1px solid rgba(16, 185, 129, 0.50) !important;
    }}
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stRadio"] div[role="radiogroup"] label p {{
        font-size: 13.5px !important;
        color: #94A3B8 !important;
    }}
    div[data-testid="stColumn"]:nth-child(2) div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
        color: #34D399 !important;
        font-weight: 600 !important;
    }}

    /* Champs de saisie */
    div[data-testid="stTextInput"] div[data-baseweb="input"] {{
        background: #060B14 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }}
    div[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {{
        border-color: #10B981 !important;
        box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.25) !important;
    }}

    /* ================= VRAI LIEN VERT "MOT DE PASSE OUBLIÉ" ================= */
    div.st-key-l_forgot button {{
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        color: #10B981 !important;
        font-size: 13px !important;
        font-weight: 500 !important;
        text-decoration: underline !important;
        justify-content: flex-end !important;
        width: 100% !important;
        min-height: auto !important;
        line-height: 1.5 !important;
        margin-top: 3px !important;
    }}
    div.st-key-l_forgot button:hover {{
        color: #34D399 !important;
        background: transparent !important;
    }}

    /* Bouton principal vert */
    button[kind="primary"] {{
        background: linear-gradient(135deg, #10B981 0%, #059669 100%) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 18px rgba(16, 185, 129, 0.25) !important;
    }}

    /* Séparateur OU propre */
    .divider-container {{
        display: flex;
        align-items: center;
        text-align: center;
        margin: 18px 0 14px 0;
        color: #64748B;
        font-size: 11px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        font-weight: 700;
    }}
    .divider-container::before, .divider-container::after {{
        content: '';
        flex: 1;
        border-bottom: 1px solid #334155;
    }}
    .divider-container:not(:empty)::before {{ margin-right: 1.2em; }}
    .divider-container:not(:empty)::after {{ margin-left: 1.2em; }}

    /* Responsive */
    @media (max-width: 650px) {{
        .hero-title {{ font-size: 38px; }}
        div[data-testid="stColumn"]:nth-child(2) div[data-testid="stVerticalBlockBorderWrapper"] {{
            max-width: 100% !important;
            padding: 20px 18px !important;
        }}
    }}
    </style>
    """
    st.markdown("\n".join(ligne.lstrip() for ligne in css_accueil.splitlines() if ligne.strip()), unsafe_allow_html=True)

    # ================= EN-TÊTE CENTRÉ : LOGO OPTION A + TITRE PROGRESSIF =================
    html_hero = """
    <div class="hero-container">
        <!-- Logo Option A : Viseur de scan stylisé + code-barres en vert émeraude -->
        <div style="display:inline-flex; align-items:center; gap:9px; margin-bottom:8px;">
            <svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M4 10V6C4 4.89543 4.89543 4 6 4H10" stroke="#10B981" stroke-width="2.5" stroke-linecap="round"/>
                <path d="M22 4H26C27.1046 4 28 4.89543 28 6V10" stroke="#10B981" stroke-width="2.5" stroke-linecap="round"/>
                <path d="M4 22V26C4 27.1046 4.89543 28 6 28H10" stroke="#10B981" stroke-width="2.5" stroke-linecap="round"/>
                <path d="M22 28H26C27.1046 28 28 27.1046 28 26V22" stroke="#10B981" stroke-width="2.5" stroke-linecap="round"/>
                <path d="M10 11V21M13 11V21M16 11V21M19 11V21M22 11V21" stroke="#10B981" stroke-width="2" stroke-linecap="round"/>
                <line x1="7" y1="16" x2="25" y2="16" stroke="#34D399" stroke-width="1.8" stroke-dasharray="2 2"/>
            </svg>
            <span style="font-size:16.5px; font-weight:700; color:#F8FAFC; letter-spacing:-0.01em;">NutriScan AI</span>
        </div>

        <h1 class="hero-title">
            <span class="anim-word w-scannez">Scannez.</span>
            <span class="anim-word w-comprenez">Comprenez.</span>
            <span class="anim-word w-choisissez">Choisissez</span>
            <span class="anim-word w-mieux">mieux.</span>
        </h1>

        <div class="keywords-line">
            <span>OCR</span> &nbsp;·&nbsp;
            <span>Classification</span> &nbsp;·&nbsp;
            <span>Estimation de prix</span> &nbsp;·&nbsp;
            <span>Assistant RAG</span>
        </div>
    </div>
    """
    st.markdown("\n".join(ligne.lstrip() for ligne in html_hero.splitlines() if ligne.strip()), unsafe_allow_html=True)

    # ================= FORMULAIRE CENTRÉ & ÉLARGIE (520px) =================
    _, col_form, _ = st.columns([1, 1.6, 1])

    with col_form:
        with st.container(border=True):
            html_form_titre = """
            <div style="margin-bottom: 14px;">
                <div style="font-size: 18.5px; font-weight: 700; color: #F8FAFC; letter-spacing: -0.01em;">Accès à votre espace</div>
                <div style="font-size: 13px; color: #CBD5E1; margin-top: 2px;">Retrouvez vos scans, favoris et bilans nutritionnels.</div>
            </div>
            """
            st.markdown("\n".join(ligne.lstrip() for ligne in html_form_titre.splitlines() if ligne.strip()), unsafe_allow_html=True)

            mode_auth = st.radio(
                "Mode",
                ["Connexion", "Créer un compte"],
                horizontal=True,
                label_visibility="collapsed",
                key="auth_mode_toggle",
            )

            if mode_auth == "Connexion":
                email_login = st.text_input("Adresse email", placeholder="ex: user@gmail.com", key="l_email")
                mdp_login = st.text_input("Mot de passe", type="password", placeholder="Votre mot de passe", key="l_mdp")

                c_opt1, c_opt2 = st.columns([1.1, 1])
                with c_opt1:
                    se_souvenir = st.checkbox("Se souvenir de moi", value=True, key="l_remember")
                with c_opt2:
                    if st.button("Mot de passe oublié ?", key="l_forgot"):
                        st.info("Contactez l'administrateur (`admin@nutriscan.ai`) pour réinitialiser l'accès.")

                if st.button("Se connecter", width="stretch", type="primary", key="btn_login_submit"):
                    with st.spinner("Connexion en cours..."):
                        user = authentifier_utilisateur(email_login, mdp_login)
                    if user:
                        reinitialiser_session_complete()
                        st.session_state["user_connecte"] = user
                        st.session_state["profil"] = user["profil"]
                        st.session_state["session_demarree"] = True
                        st.session_state["messages"].append({
                            "role": "assistant",
                            "type": "text",
                            "content": f"Session ouverte. Bienvenue, **{user['nom']}**. Profil de santé synchronisé.",
                        })
                        st.rerun()
                    else:
                        st.error("Identifiants incorrects ou compte inactif.")

            else:
                nom_reg = st.text_input("Nom & Prénom", placeholder="ex: Karim Benjelloun", key="r_nom")
                email_reg = st.text_input("Adresse email", placeholder="ex: karim@gmail.com", key="r_email")
                mdp_reg = st.text_input("Mot de passe", type="password", placeholder="Minimum 4 caractères", key="r_mdp")
                mdp_reg_conf = st.text_input("Confirmer le mot de passe", type="password", placeholder="Répétez le mot de passe", key="r_mdp_conf")

                if st.button("Créer mon compte", width="stretch", type="primary", key="btn_reg_submit"):
                    if mdp_reg != mdp_reg_conf:
                        st.error("Les deux mots de passe ne correspondent pas.")
                    else:
                        with st.spinner("Création du compte..."):
                            succes, msg = inscrire_utilisateur(email_reg, mdp_reg, nom_reg)
                        if succes:
                            st.success("Compte créé avec succès ! Connectez-vous sur l'onglet Connexion.")
                        else:
                            st.error(msg)

            st.markdown('<div class="divider-container">ou</div>', unsafe_allow_html=True)

            if st.button("Continuer en Session invité", width="stretch", key="btn_guest_access"):
                st.session_state["session_demarree"] = True
                st.rerun()
            st.markdown(
                "<div style='text-align:center; font-size:12px; color:#94A3B8; margin-top:8px;'>Accès limité (sans historique persistant ni favoris)</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            "<div style='text-align:center; font-size:12px; color:#94A3B8; margin-top:16px; letter-spacing:0.02em;'>Projet PFA · EMSI 2026-2027</div>",
            unsafe_allow_html=True,
        )

    st.stop()


# ================= NAVIGATION ESPACE ADMINISTRATEUR (RBAC STRICT — 3 MODULES) =================
user_actuel = st.session_state.get("user_connecte")
if user_actuel and user_actuel.get("role") == "ADMIN":
    with st.sidebar:
        st.markdown("""
        <div style="padding: 10px 4px 18px 4px;">
            <div style="display: flex; align-items: center; gap: 10px;">
                <div style="width: 28px; height: 28px; border-radius: 6px; background: linear-gradient(135deg, #10b981 0%, #047857 100%); display: flex; align-items: center; justify-content: center; box-shadow: 0 0 12px rgba(16,185,129,0.35);">
                    <span style="color: white; font-weight: 800; font-size: 14px;">N</span>
                </div>
                <div>
                    <div style="font-weight: 700; font-size: 15px; color: #f8fafc; letter-spacing: -0.02em;">NutriScan Admin</div>
                    <div style="font-size: 10px; font-weight: 600; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase;">Console Desktop</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 0 0 16px 0;'>", unsafe_allow_html=True)

        module_selectionne = st.radio(
            "Navigation :",
            [
                "Dashboard Global & MLOps",
                "Catalogue & Qualité Données",
                "Contrôle d'Accès & Droits",
            ],
            label_visibility="collapsed",
        )

        st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)
        st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 0 0 16px 0;'>", unsafe_allow_html=True)

        if st.button("Terminer la session", width="stretch"):
            reinitialiser_session_complete()
            st.rerun()

    # Vérification RBAC explicite avant tout chargement admin
    if user_actuel.get("role") != "ADMIN":
        st.error("Accès refusé : privilèges administrateur requis.")
        st.stop()

    try:
        if module_selectionne == "Dashboard Global & MLOps":
            from src.admin_supervision import afficher_module_supervision
            afficher_module_supervision()
        elif module_selectionne == "Catalogue & Qualité Données":
            from src.admin_catalogue import afficher_module_catalogue
            afficher_module_catalogue()
        elif module_selectionne == "Contrôle d'Accès & Droits":
            from src.admin_utilisateurs import afficher_module_utilisateurs
            afficher_module_utilisateurs()
    except ImportError as err:
        st.error(f"Erreur de chargement du module « {module_selectionne} » : {err}")

    st.stop()


# ================= SIDEBAR UTILISATEUR =================
code_secours = ""
with st.sidebar:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
        <div style="width: 24px; height: 24px; border-radius: 5px; background: #10b981; display: flex; align-items: center; justify-content: center;">
            <span style="color: white; font-weight: 700; font-size: 12px;">N</span>
        </div>
        <div style="font-weight: 700; font-size: 15px; color: #f8fafc;">NutriScan AI</div>
    </div>
    """, unsafe_allow_html=True)

    vue_utilisateur = st.radio(
        "Espace :",
        ["Assistant & Scan", "Historique & Comparaisons", "Mes Favoris"],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 12px 0;'>", unsafe_allow_html=True)

    if st.session_state.get("user_connecte"):
        user = st.session_state["user_connecte"]
        st.markdown(f"""
        <div style="background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 10px 12px; margin-bottom: 12px;">
            <div style="font-size: 13px; font-weight: 600; color: #f8fafc;">{user['nom']}</div>
            <div style="font-size: 11px; color: #64748b;">{user['email']}</div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Fermer la session", width="stretch"):
            reinitialiser_session_complete()
            st.rerun()
    else:
        st.caption("Mode Invité Actif")
        if st.button("S'identifier / Créer compte", width="stretch"):
            st.session_state["session_demarree"] = False
            st.rerun()

    # Télémétrie OMS Journalière
    if st.session_state.get("user_connecte"):
        u_id = st.session_state["user_connecte"]["id"]
        bilan_j = recuperer_bilan_journalier(u_id)
        if bilan_j["nb_scans"] > 0:
            st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 16px 0;'>", unsafe_allow_html=True)
            st.markdown("<div style='font-size: 11px; font-weight: 700; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase;'>Impact Journalier (OMS)</div>", unsafe_allow_html=True)
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07); border-radius:8px; padding:10px 12px; margin-top:6px;">
                    <div>
                        <div style="font-size:10px; color:#64748b; text-transform:uppercase;">🍬 Sucres</div>
                        <div style="font-size:16px; font-weight:700; color:#f8fafc;">{bilan_j['total_sucre']:.1f} g</div>
                    </div>
                    <div>
                        <div style="font-size:10px; color:#64748b; text-transform:uppercase;">🧂 Sel</div>
                        <div style="font-size:16px; font-weight:700; color:#f8fafc;">{bilan_j['total_sel']:.2f} g</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if bilan_j["total_sucre"] > 25.0:
                st.warning("Seuil OMS dépassé en sucre (> 25g/j)")
            if bilan_j["total_sel"] > 5.0:
                st.warning("Seuil OMS dépassé en sel (> 5g/j)")

    # Profil Clinique & Santé
    st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 16px 0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-size: 11px; font-weight: 700; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase;'>Contraintes & Pathologies</div>", unsafe_allow_html=True)
    p = st.session_state["profil"]
    if p.get("profil_configure"):
        if p.get("regime", "Aucun") != "Aucun":
            st.write(f"• Régime : **{p['regime']}**")
        if p.get("sans_porc"):
            st.write("• Sans porc (Halal)")
        if p.get("sans_alcool"):
            st.write("• Sans alcool")
        if p.get("peu_de_sucre"):
            st.write("• Contrôle glucidique (Diabète)")
        if p.get("peu_de_sel"):
            st.write("• Contrôle sodium (Hypertension)")
        if p.get("peu_de_gras"):
            st.write("• Contrôle lipidique")
        for s in p.get("profils_sante", []):
            st.write(f"• Suivi : **{s}**")
        for a in p.get("allergenes", []):
            st.write(f"• Allergène : **{a}**")
    else:
        st.caption("Aucune restriction active. Décrivez vos besoins dans le chat.")

    # Duel / Comparaison
    if st.session_state.get("mode_comparaison"):
        st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 16px 0;'>", unsafe_allow_html=True)
        st.info("Mode Comparateur Actif. Transmettez les étiquettes successives.")
        if st.button("Interrompre l'arbitrage", width="stretch"):
            st.session_state["mode_comparaison"] = None
            st.session_state["produit_duel_1"] = None
            st.rerun()

    if len(st.session_state["historique_produits"]) >= 2 and not st.session_state.get("mode_comparaison"):
        st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 16px 0;'>", unsafe_allow_html=True)
        if st.button("Arbitrer les 2 derniers produits", width="stretch"):
            p1 = st.session_state["historique_produits"][-1]
            p2 = st.session_state["historique_produits"][-2]
            bilan = arbitrer_achat_produits(p1, p2, st.session_state["profil"])
            comparaison_txt = generer_texte_comparaison_humain(bilan)
            enregistrer_duel_en_base(p1, p2, bilan, comparaison_txt)
            st.session_state["messages"].append({"role": "assistant", "type": "text", "content": comparaison_txt})
            st.rerun()

    st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 16px 0;'>", unsafe_allow_html=True)
    with st.expander("Paramètres avancés"):
        code_secours = st.text_input("Code EAN manuel :", placeholder="ex: 6111242100992")

    if st.button("Réinitialiser l'espace", width="stretch"):
        st.session_state["messages"] = []
        st.session_state["historique_produits"] = []
        st.session_state["dernier_produit"] = None
        st.session_state["mode_comparaison"] = None
        st.session_state["produit_duel_1"] = None
        st.session_state["last_camera_hash"] = None
        st.rerun()


# =====================================================================
# VUE 2 : MON HISTORIQUE FILTRABLE & COMPARAISONS
# =====================================================================
if vue_utilisateur == "Historique & Comparaisons":
    st.markdown("### Historique Personnel des Scans & Arbitrages")

    if not st.session_state.get("user_connecte"):
        st.info("Connectez-vous pour consulter, filtrer et gérer votre historique persistant.")
        st.stop()

    u_id = st.session_state["user_connecte"]["id"]
    tous_scans = recuperer_historique_utilisateur(u_id, limite=200)

    tab_hist, tab_comp = st.tabs(["Scans enregistrés", "Comparaisons sauvegardées"])

    with tab_hist:
        c_f1, c_f2, c_f3, c_f4 = st.columns([3, 2, 2, 2])
        with c_f1:
            rech_hist = st.text_input("Rechercher (nom ou code EAN) :", placeholder="ex: Sidi Ali, 611...")
        with c_f2:
            familles_dispo = ["Toutes"] + sorted({s["classe"] for s in tous_scans if s.get("classe")})
            fam_hist = st.selectbox("Famille :", familles_dispo)
        with c_f3:
            date_deb = st.date_input("Du :", value=None)
        with c_f4:
            date_fin = st.date_input("Au :", value=None)

        dt_deb = datetime.combine(date_deb, time.min) if date_deb else None
        dt_fin = datetime.combine(date_fin, time.max) if date_fin else None

        scans_filtres = recuperer_historique_utilisateur(
            u_id,
            limite=200,
            recherche=rech_hist,
            famille=fam_hist,
            date_debut=dt_deb,
            date_fin=dt_fin,
        )

        st.caption(f"{len(scans_filtres)} scan(s) correspondant(s)")

        if not scans_filtres:
            st.info("Aucun scan trouvé avec ces critères.")
        else:
            for item in scans_filtres:
                with st.container():
                    col_img, col_info, col_nutr, col_act = st.columns([1.2, 3.8, 3.2, 2.3])
                    with col_img:
                        img_p = item.get("image_path")
                        if img_p and Path(img_p).exists():
                            st.image(img_p, width=78)
                        else:
                            st.caption("Sans photo")
                    with col_info:
                        st.markdown(f"**{item['nom']}**")
                        st.caption(
                            f"{item['date']} • `{item['classe']}` • "
                            f"Source : `{item['source']}` • EAN : `{item['code_barres'] or '—'}`"
                        )
                        nouveau_nom_s = st.text_input(
                            "Nom", value=item["nom"], label_visibility="collapsed",
                            key=f"rename_inp_{item['id']}", placeholder="Renommer ce produit..."
                        )
                    with col_nutr:
                        kcal_txt = f"{item['kcal']:.0f} kcal" if item["kcal"] is not None else "—"
                        suc_txt = f"{item['sucre']:.1f}g sucre" if item["sucre"] is not None else "— sucre"
                        sel_txt = f"{item['sel']:.2f}g sel" if item["sel"] is not None else "— sel"
                        prix_txt = f"{item['prix_est']:.2f} MAD" if item["prix_est"] is not None else "—"
                        st.write(f"{kcal_txt} | {suc_txt} | {sel_txt}")
                        st.caption(f"Prix estimé : {prix_txt} • Confiance : {item['confiance'] or '—'}%")
                    with col_act:
                        if st.button("Renommer", key=f"rename_btn_{item['id']}", width="stretch"):
                            ok_r, msg_r = renommer_scan_utilisateur(u_id, item["id"], nouveau_nom_s)
                            if ok_r:
                                st.success(msg_r)
                                st.rerun()
                            else:
                                st.error(msg_r)
                        if st.button("Supprimer", key=f"del_scan_{item['id']}", width="stretch"):
                            ok, msg_del = supprimer_scan_utilisateur(u_id, item["id"])
                            if ok:
                                st.success(msg_del)
                                st.rerun()
                            else:
                                st.error(msg_del)
                    st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 8px 0;'>", unsafe_allow_html=True)

    with tab_comp:
        comps = recuperer_comparaisons_utilisateur(u_id, limite=30)
        if not comps:
            st.info("Aucune comparaison enregistrée pour le moment.")
        else:
            for c in comps:
                with st.expander(f"Arbitrage du {c['date']} (Scores : {c['score_a'] or '—'} vs {c['score_b'] or '—'})", expanded=False):
                    st.markdown(c["verdict"])

    st.stop()


# =====================================================================
# VUE 3 : MES FAVORIS
# =====================================================================
if vue_utilisateur == "Mes Favoris":
    st.markdown("### Mes Produits Favoris")

    if not st.session_state.get("user_connecte"):
        st.info("Connectez-vous pour enregistrer et consulter vos produits favoris.")
        st.stop()

    u_id = st.session_state["user_connecte"]["id"]
    favoris = recuperer_favoris_utilisateur(u_id)

    if not favoris:
        st.info("Aucun favori enregistré. Scannez un produit puis cliquez sur « Ajouter aux Favoris ».")
    else:
        for fav in favoris:
            c_f1, c_f2, c_f3 = st.columns([4, 4, 2])
            with c_f1:
                st.markdown(f"**{fav['nom']}**")
                st.caption(f"EAN : `{fav['code_ean']}` • {fav['famille']} • Nutri-Score : `{fav['nutriscore']}`")
            with c_f2:
                st.write(f"Note : {fav['note'] or 'Aucune note'}")
                st.caption(f"Ajouté le {fav['date_ajout']}")
            with c_f3:
                if st.button("Retirer", key=f"del_fav_{fav['id']}", width="stretch"):
                    ok, msg_f = supprimer_favori(u_id, fav["id"])
                    if ok:
                        st.rerun()
                    else:
                        st.error(msg_f)
            st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.06); margin: 8px 0;'>", unsafe_allow_html=True)

    st.stop()


# =====================================================================
# VUE 1 : ASSISTANT & SCAN MULTIMODAL (CAMÉRA TÉLÉPHONE + CHAT)
# =====================================================================
with st.expander("Scanner avec la caméra du téléphone (Mobile)", expanded=False):
    st.caption("Cadrez le tableau nutritionnel ou le code-barres à plat, sous un bon éclairage, puis capturez l'image.")
    photo_camera = st.camera_input("Capture caméra directe", key="camera_mobile_input")

if photo_camera is not None:
    octets_cam = photo_camera.getvalue()
    hash_cam = hashlib.md5(octets_cam).hexdigest()
    if hash_cam != st.session_state.get("last_camera_hash"):
        st.session_state["last_camera_hash"] = hash_cam
        st.session_state["messages"].append({
            "role": "user",
            "content": "Capture caméra téléphone transmise pour analyse.",
            "image": octets_cam,
        })
        executer_pipeline_scan_image(octets_cam, code_secours=code_secours)


# Affichage du flux conversationnel
for i, msg in enumerate(st.session_state["messages"]):
    with st.chat_message(msg["role"]):

        if msg.get("type") == "accueil":
            st.markdown(msg["content"])

        elif msg["role"] == "user":
            if msg.get("image"):
                st.image(msg["image"], width=260, caption="Capture transmise pour inférence")
            if msg.get("content"):
                st.markdown(msg["content"])

        elif msg.get("type") == "analyse":
            res = msg["data"]
            nom = (res.get("off") or {}).get("nom") or res.get("nom") or "Produit scanné"
            cb_produit = res.get("code_barres") or (res.get("off") or {}).get("code") or ""
            texte_ocr_brut = str(res.get("texte") or (res.get("document_universel") or {}).get("raw_text") or "")
            nova_group = (res.get("off") or {}).get("nova") or (res.get("off") or {}).get("nova_group")

            energie, gras, sucre, prot, sel = extraire_nutriments(res)
            nb_manquants = sum(
                1 for v in [energie, gras, sucre, prot, sel]
                if v is None or (isinstance(v, float) and math.isnan(v))
            )

            # Adaptation 2 : Seuil d'abstention ML (< 55% ou >= 3 nutriments manquants)
            famille_ia = "Non classé"
            conf_ml = None
            explication_ia = None
            if modele_famille_ml:
                try:
                    df_features = pd.DataFrame(
                        [[energie, gras, sucre, prot, sel]],
                        columns=["energy_kcal", "fat_100g", "sugars_100g", "proteins_100g", "salt_100g"],
                    )
                    explication_ia = expliquer_prediction_famille(modele_famille_ml, df_features)
                    if explication_ia and explication_ia.get("disponible"):
                        famille_ia = explication_ia.get("classe", "Non classé")
                        conf_ml = float(explication_ia.get("confiance", 0.0))
                    else:
                        famille_ia = modele_famille_ml.predict(df_features)[0]
                except Exception:
                    pass

            cat_fiable = (conf_ml is not None and conf_ml >= 55.0 and nb_manquants < 3)

            # Adaptation 1 : Sécurité Allergènes
            score_gen = res["eval_generale"]
            score_comp = appliquer_securite_allergenes(res, st.session_state["profil"], res["eval_compatibilite"])

            st.markdown(f"### {nom}")

            info_origine = verifier_origine_maroc(cb_produit)
            if info_origine["est_marocain"]:
                st.success(f"🇲🇦 **{info_origine['titre']}** — {info_origine['message']}")

            if cat_fiable:
                st.caption(f"🏷️ Catégorie : **{famille_ia}** (fiabilité {conf_ml:.0f}%)")
            else:
                st.caption("🏷️ Catégorie : **À confirmer** *(certains nutriments n'ont pas été lus sur la photo)*")

            # Adaptation 3 : Verdict immédiat en 3 secondes (sans jargon)
            if score_comp.get("alerte") or score_comp.get("score", 100) < 40:
                st.error(f"⛔ **Verdict : À éviter pour votre profil** — {score_comp.get('alerte') or 'Incompatible avec vos contraintes.'}")
            elif score_comp.get("verif_incomplete"):
                contraintes_txt = ", ".join(score_comp.get("contraintes_non_verifiees", []))
                st.warning(
                    f"⚠️ **Vérification incomplète** — La liste des ingrédients n'est pas visible sur cette photo. "
                    f"Prenez aussi en photo les ingrédients pour vérifier : **{contraintes_txt}**."
                )
            elif score_gen.get("score", 50) >= 70 and score_comp.get("score", 100) >= 75:
                st.success("✅ **Verdict : Bon choix** — Adapté à votre profil et équilibre nutritionnel correct.")
            else:
                st.warning("⚠️ **Verdict : À consommer avec modération** — Apport calorique, sucré ou salé élevé.")

            # Adaptation 4 : Calcul par Portion réelle
            options_portions = {
                "1 portion snack / biscuits (30g)": (0.30, "30g"),
                "1 yaourt / pot (125g)": (1.25, "125g"),
                "1 verre / boisson (200ml)": (2.00, "200ml"),
                "Référence étiquette (100g)": (1.00, "100g"),
            }
            idx_defaut = 2 if (cat_fiable and famille_ia == "Boissons") else (0 if nb_manquants < 5 else 3)
            choix_portion = st.selectbox(
                "Afficher les valeurs pour :",
                list(options_portions.keys()),
                index=idx_defaut,
                key=f"portion_sel_{i}",
            )
            facteur, label_portion = options_portions[choix_portion]

            def _val_portion(val):
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    return None
                return val * facteur

            def _fmt(val, unite="g"):
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    return "—"
                return f"{val:.0f} {unite}" if unite == "kcal" else f"{val:.1f} {unite}"

            e_p, g_p, s_p, pr_p, sel_p = map(_val_portion, [energie, gras, sucre, prot, sel])

            c_m1, c_m2, c_m3, c_m4, c_m5 = st.columns(5)
            c_m1.metric(f"🔥 Calories ({label_portion})", _fmt(e_p, "kcal"))
            c_m2.metric("🧈 Graisses", _fmt(g_p, "g"))
            c_m3.metric("🍬 Sucres", _fmt(s_p, "g"))
            c_m4.metric("💪 Protéines", _fmt(pr_p, "g"))
            c_m5.metric("🧂 Sel", _fmt(sel_p, "g"))
            if label_portion != "100g":
                st.caption(f"Valeurs pour 100g : {_fmt(energie, 'kcal')} | {_fmt(gras)} graisses | {_fmt(sucre)} sucres | {_fmt(prot)} protéines | {_fmt(sel)} sel")

            c_eq1, c_eq2, c_eq3 = st.columns(3)
            with c_eq1:
                if s_p is not None:
                    nb_morceaux = s_p / 5.0
                    cubes = "⬜" * max(1, min(8, int(round(nb_morceaux)))) if nb_morceaux >= 0.5 else "🟢"
                    st.info(f"🍬 **Sucre ({label_portion}) :** {cubes} ~**{nb_morceaux:.1f} morceau(x)** ({s_p:.1f}g).")
                else:
                    st.info("🍬 **Sucre :** non lu sur la photo.")
            with c_eq2:
                if sel_p is not None:
                    pct_oms = (sel_p / 5.0) * 100
                    st.info(f"🧂 **Sel ({label_portion}) :** **{pct_oms:.0f}%** du max conseillé par jour (5g).")
                else:
                    st.info("🧂 **Sel :** non lu sur la photo.")
            with c_eq3:
                if e_p is not None and e_p > 0:
                    min_marche = int(round(e_p / 4.5))
                    h_m, m_m = divmod(min_marche, 60)
                    duree_txt = f"{h_m}h{m_m:02d}" if h_m > 0 else f"{m_m} min"
                    st.info(f"🚶‍♂️ **Pour brûler {label_portion} :** ~**{duree_txt} de marche** ({e_p:.0f} kcal).")
                else:
                    st.info("🚶‍♂️ **Calories :** non lues sur la photo.")

            c_d1, c_d2 = st.columns(2)
            with c_d1:
                st.plotly_chart(
                    creer_donut_score(score_gen["score"], "Qualité Nutritionnelle", score_gen.get("couleur", "#566573")),
                    width="stretch",
                    key=f"d1_{i}",
                )
            with c_d2:
                titre_comp = "Compatibilité (Partielle)" if score_comp.get("verif_incomplete") else "Compatibilité Santé"
                st.plotly_chart(
                    creer_donut_score(score_comp["score"], titre_comp, score_comp.get("couleur", "#566573")),
                    width="stretch",
                    key=f"d2_{i}",
                )

            for pos in score_comp.get("positives", []):
                st.success(pos)
            for neg in score_comp.get("negatives", []):
                st.warning(neg)

            if st.session_state.get("user_connecte"):
                ean_fav = cb_produit or f"OCR-{res.get('scan_id') or i}"
                if st.button("⭐ Ajouter aux favoris", key=f"btn_fav_{i}"):
                    ok_fav, msg_fav = ajouter_favori(
                        user_id=st.session_state["user_connecte"]["id"],
                        code_ean=ean_fav,
                        nom_produit=nom,
                        note="",
                    )
                    if ok_fav:
                        st.toast(f"⭐ {nom} ajouté aux favoris !")
                        st.success(msg_fav)
                    else:
                        st.error(msg_fav)

            produit_identifie = bool((res.get("off") or {}).get("nom") not in [None, "", "inconnu"])
            if produit_identifie or nb_manquants <= 3:
                donnees_prix = recuperer_prix_api({
                    "code": cb_produit, "energie_kcal": energie, "fat_100g": gras, "sugars_100g": sucre, "proteins_100g": prot
                })
                if donnees_prix and donnees_prix.get("disponible"):
                    p_est = donnees_prix.get("prix_estime") or donnees_prix.get("prix", 0.0)
                    st.info(
                        f"💰 **Prix estimé :** **{p_est:.2f} MAD** "
                        f"(fourchette : {donnees_prix.get('prix_min', p_est * 0.9):.2f} – {donnees_prix.get('prix_max', p_est * 1.1):.2f} MAD)"
                    )
            else:
                st.caption("💰 **Prix estimé :** Indisponible (données nutritionnelles ou code-barres insuffisants).")

            alertes_greenwashing = detecter_greenwashing(texte_ocr_brut, sucre, gras, energie, nova_group)
            if alertes_greenwashing:
                with st.expander(f"🔎 Allégations marketing à vérifier ({len(alertes_greenwashing)})", expanded=True):
                    for a_gw in alertes_greenwashing:
                        st.markdown(f"**« {a_gw['allegation']} »** — {a_gw['verdict']}")

            texte_humain = generer_bilan_pedagogique_humain(nom, energie, gras, sucre, sel, prot, st.session_state["profil"])
            with st.expander("📋 Explication simple", expanded=False):
                if score_comp.get("verif_incomplete"):
                    texte_humain = texte_humain.replace(
                        "✅ Aucun facteur d'incompatibilité critique identifié avec votre profil actuel.",
                        f"⚠️ Vérification incomplète : la liste des ingrédients est absente de la photo (impossible de vérifier : {', '.join(score_comp.get('contraintes_non_verifiees', []))}).",
                    )
                st.markdown(texte_humain)

            t_alts, t_recettes, t_bilan = st.tabs(["🔄 Alternatives plus saines", "🥗 Idées recettes", "📊 Points forts / faibles"])
            with t_alts:
                alts = res.get("alternatives", [])
                if alts:
                    cols_a = st.columns(len(alts))
                    for idx_a, a in enumerate(alts):
                        with cols_a[idx_a]:
                            st.info(f"**{a['nom']}**\n\nScore : **{a['score_general']}/100**")
                else:
                    st.caption("Aucune alternative disponible.")
            with t_recettes:
                recettes = suggerer_recettes_saines(res, st.session_state["profil"])
                if recettes:
                    for rec in recettes:
                        with st.expander(rec.get("titre", "Recette"), expanded=True):
                            st.write(rec.get("description", ""))
                            st.caption(rec.get("atout_sante", ""))
            with t_bilan:
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    for pt in score_gen.get("points_positifs", []):
                        st.write(f"✅ {pt}")
                with col_v2:
                    for pt in score_gen.get("points_vigilance", []):
                        st.write(f"⚠️ {pt}")

            with st.expander("🔬 Détails scientifiques & IA (Mode Expert)", expanded=False):
                if explication_ia and explication_ia.get("disponible"):
                    st.markdown(f"**Facteurs ML :** {explication_ia['phrase_xai']}")
                    c_xai1, c_xai2 = st.columns(2)
                    with c_xai1:
                        st.plotly_chart(explication_ia["fig_proba"], width="stretch", key=f"xai_p_{i}")
                    with c_xai2:
                        st.plotly_chart(explication_ia["fig_contrib"], width="stretch", key=f"xai_c_{i}")
                st.json(res.get("document_universel", {}))
                st.table(res.get("ecarts", []))

            st.caption(DISCLAIMER)
        else:
            st.markdown(msg["content"])


# ================= SAISIE UNIFIÉE (RACINE) =================
prompt = st.chat_input(
    "Interrogez le système, décrivez une contrainte de santé ou soumettez une étiquette...",
    accept_file=True,
    file_type=["jpg", "png", "jpeg"],
)

if prompt:
    texte_u = prompt.text if hasattr(prompt, "text") else (prompt.get("text", "") if isinstance(prompt, dict) else str(prompt))
    fichiers = getattr(prompt, "files", []) or (prompt.get("files") if isinstance(prompt, dict) else [])
    fichier = fichiers[0] if fichiers else None
    octets = fichier.getvalue() if fichier else None

    if texte_u.strip() or fichier:
        st.session_state["messages"].append({
            "role": "user",
            "content": texte_u if texte_u.strip() else "Document optique transmis pour analyse.",
            "image": octets,
        })

    if fichier:
        executer_pipeline_scan_image(octets, code_secours=code_secours)

    elif texte_u:
        t_clean = texte_u.strip()
        t_lower = t_clean.lower()

        if any(p in t_lower for p in ["comparer 2 produits", "comparer deux produits", "mode duel", "arbitrer"]):
            st.session_state["mode_comparaison"] = "attente_p1"
            st.session_state["produit_duel_1"] = None
            st.session_state["messages"].append({
                "role": "assistant", "type": "text", "content": "Mode arbitrage actif. Transmettez la première étiquette."
            })
            st.rerun()

        elif re.search(r"\b(e\d{3,4}[a-z]?)\b", t_lower):
            code_additif = re.search(r"\b(e\d{3,4}[a-z]?)\b", t_lower).group(1).upper()
            with st.spinner("Interrogation du corpus réglementaire ANSES/EFSA..."):
                info_rag = expliquer_additif_rag(code_additif)
                rep_rag = f"**Fiche Réglementaire {code_additif}**\n\n{info_rag['explication']}\n\n*Organisme de référence : {info_rag['source']}*"
                logger_rag(question=t_clean, score_similarite=0.95, source_trouvee=info_rag["source"], reponse_succes=True)
            st.session_state["messages"].append({"role": "assistant", "type": "text", "content": rep_rag})
            st.rerun()

        else:
            nouveau_profil, elements = parser_profil_naturel(t_clean, st.session_state["profil"])
            if elements and elements != ["Standard"]:
                st.session_state["profil"] = nouveau_profil
                recap = ", ".join(elements)

                if st.session_state.get("user_connecte"):
                    u_id = st.session_state["user_connecte"]["id"]
                    sauvegarder_preferences_utilisateur(u_id, nouveau_profil)
                    st.session_state["user_connecte"]["profil"] = nouveau_profil
                    recap += " *(Synchronisé en base persistante)*"

                st.session_state["messages"].append({
                    "role": "assistant", "type": "text", "content": f"Paramètres de santé actualisés : **{recap}**."
                })
                st.rerun()

            else:
                with st.chat_message("assistant"):
                    prod_actuel = st.session_state["historique_produits"][-1] if st.session_state["historique_produits"] else None
                    prod_prec = st.session_state["historique_produits"][-2] if len(st.session_state["historique_produits"]) >= 2 else None
                    if not prod_actuel:
                        from src.scripts.rag_s6 import chercher as rag_chercher
                        res_rag = rag_chercher(t_clean)
                        if not res_rag or (isinstance(res_rag, dict) and res_rag.get("statut") == "Sources insuffisantes"):
                            rep = "Sources insuffisantes"
                            logger_rag(question=t_clean, score_similarite=0.0, source_trouvee="Hors domaine", reponse_succes=False)
                        elif isinstance(res_rag, dict) and res_rag.get("reponse"):
                            rep = res_rag["reponse"]
                            logger_rag(question=t_clean, score_similarite=res_rag.get("score", 0.5), source_trouvee=res_rag.get("source", "RAG"), reponse_succes=True)
                        elif isinstance(res_rag, list) and len(res_rag) > 0 and float(res_rag[0].get("score", 0)) >= 0.35:
                            top = res_rag[0]
                            rep = f"{top.get('texte', '')}\n\n*Source : {top.get('source', 'Corpus ANSES/EFSA')} (Score : {top.get('score', 0):.2f})*"
                            logger_rag(question=t_clean, score_similarite=top.get("score"), source_trouvee=top.get("source"), reponse_succes=True)
                        else:
                            rep = "Sources insuffisantes"
                            logger_rag(question=t_clean, score_similarite=0.0, source_trouvee="Hors domaine", reponse_succes=False)
                    else:
                        rep = repondre_chat_avec_contexte(t_clean, prod_actuel, prod_prec, st.session_state["profil"])
                        logger_rag(question=t_clean, score_similarite=0.82, source_trouvee="Assistant IA Contextuel", reponse_succes=True)

                st.session_state["messages"].append({"role": "assistant", "type": "text", "content": rep})
                st.rerun()
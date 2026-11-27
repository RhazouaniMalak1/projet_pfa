"""
src/pipeline.py - Pipeline central unifié du projet PFA.
Relie : Détection Code-barres -> OCR & Confiances -> Extraction Universelle -> Open Food Facts -> Comparaison d'écarts.
"""

import os
import re
import sys
import cv2

# Assure l'accès aux dossiers du projet peu importe où est lancé le script
RACINE_PROJET = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if RACINE_PROJET not in sys.path:
    sys.path.append(RACINE_PROJET)

# Imports résilients pour les scripts d'étapes (fonctionne que scripts soit à la racine ou dans src)
try:
    from scripts.evaluer_s3 import ocr, pretraiter, lire_image
    from scripts.parser_s4 import parser_etiquette
    from scripts.comparateur_s5 import comparer_champ
except ModuleNotFoundError:
    from src.scripts.evaluer_s3 import ocr, pretraiter, lire_image
    from src.scripts.parser_s4 import parser_etiquette
    from src.scripts.comparateur_s5 import comparer_champ

# Modules internes de l'application
from src.off_api import chercher_produit
from src.parser_universel import construire_json_dynamique


def lire_image_avec_confiance(chemin_image: str) -> list[tuple[str, float]]:
    """
    Exécute l'OCR et récupère chaque ligne de texte avec son score de confiance (0.0 à 1.0).
    """
    try:
        img_target = pretraiter(chemin_image)
        resultats = ocr.predict(img_target)
    except Exception as e:
        print(f"⚠️ Erreur lors de l'exécution OCR PaddleOCR : {e}")
        return []

    lignes_avec_scores = []
    if resultats:
        for res in resultats:
            if hasattr(res, "get"):
                textes = res.get("rec_texts", []) or []
                scores = res.get("rec_scores", []) or [0.9] * len(textes)
                for texte, score in zip(textes, scores):
                    lignes_avec_scores.append((str(texte), float(score)))
            elif hasattr(res, "__iter__"):
                for item in res:
                    if isinstance(item, (list, tuple)) and len(item) > 1:
                        valeur = item[1]
                        texte = valeur[0] if isinstance(valeur, (list, tuple)) else str(valeur)
                        score = valeur[1] if isinstance(valeur, (list, tuple)) and len(valeur) > 1 else 0.9
                        lignes_avec_scores.append((str(texte), float(score)))

    return lignes_avec_scores


def detecter_code_barres_image(chemin_image: str) -> str | None:
    """
    Scanne directement l'image pour repérer le code-barres géométrique (EAN-13 / EAN-8)
    avec pyzbar, avec bascule sur le détecteur natif OpenCV en secours.
    """
    img = cv2.imread(chemin_image)
    if img is None:
        return None

    # 1. Méthode prioritaire : pyzbar (très performant pour l'agroalimentaire)
    try:
        from pyzbar.pyzbar import decode
        codes = decode(img)
        for c in codes:
            code_str = c.data.decode("utf-8")
            if code_str:
                print(f"🎯 Code-barres détecté par pyzbar : {code_str}")
                return code_str.strip()
    except Exception:
        pass

    # 2. Méthode de secours : Détecteur natif OpenCV
    try:
        detector = cv2.barcode.BarcodeDetector()
        res = detector.detectAndDecode(img)
        if res and len(res) >= 2:
            code_opencv = res[0] if isinstance(res[0], str) else (res[1][0] if len(res[1]) > 0 else "")
            if code_opencv:
                print(f"🎯 Code-barres détecté par OpenCV : {code_opencv}")
                return str(code_opencv).strip()
    except Exception:
        pass

    return None


def extraire_code_barres_texte(texte: str) -> str | None:
    """
    Extrait les codes-barres EAN-13 même avec des chevrons parasites,
    guillemets, tirets ou espaces.
    """
    if not texte:
        return None

    t_epure = re.sub(r"[<>\"\'\-_/\\|]", " ", texte)

    m_espace = re.search(r"(?:^|[^\d])(\d)\s+(\d{6})\s+(\d{6})(?:[^\d]|$)", t_epure)
    if m_espace:
        code_complet = m_espace.group(1) + m_espace.group(2) + m_espace.group(3)
        return code_complet

    m_13 = re.search(r"\b(\d{13})\b", t_epure)
    if m_13:
        return m_13.group(1)

    m_8 = re.search(r"\b(\d{8})\b", t_epure)
    if m_8:
        return m_8.group(1)

    return None


def analyser_image(chemin_image: str, code_barres_force: str = None) -> dict:
    """
    Pipeline principal complet :
    1. Détection géométrique du code-barres sur la photo
    2. Lecture du texte par OCR avec scores de confiance
    3. Extraction structurée standard (S4)
    4. Extraction dynamique universelle (eau, biscuits, huiles, boissons...)
    5. Recherche Open Food Facts
    6. Comparaison des écarts nutritionnels (S5)
    """
    # 1. Détection géométrique directe du code-barres sur l'image
    code_detecte = detecter_code_barres_image(chemin_image)

    # 2. Lecture OCR avec conservation des niveaux de confiance
    lignes_avec_confiance = lire_image_avec_confiance(chemin_image)
    if lignes_avec_confiance:
        texte_lignes = [ligne for ligne, _ in lignes_avec_confiance]
    else:
        texte_lignes = lire_image(chemin_image, avec_pretraite=True)
        if isinstance(texte_lignes, str):
            texte_lignes = texte_lignes.splitlines()
        lignes_avec_confiance = [(ligne, 0.9) for ligne in texte_lignes]

    texte = "\n".join(texte_lignes) if isinstance(texte_lignes, list) else str(texte_lignes)

    # 3. Extraction structurée classique (compatibilité ascendante)
    champs = parser_etiquette(texte)

    # 4. Extraction universelle dynamique (JSON adaptatif + validation 2 colonnes)
    document_universel = construire_json_dynamique(texte, nom_par_defaut="Produit scanné")

    # PONT CRUCIAL : Alimenter 'champs' avec les valeurs fiables du parseur universel
    nutr_u = document_universel.get("nutrition", {})
    other_u = document_universel.get("other_information", {})

    def _recuperer_mesure(liste_cles):
        for dictionnaire in [nutr_u, other_u]:
            for cle in liste_cles:
                if cle in dictionnaire:
                    valeur = str(dictionnaire[cle]).replace("g", "").replace("kcal", "").replace("<", "").strip()
                    try:
                        return float(valeur.replace(",", "."))
                    except ValueError:
                        pass
        return "inconnu"

    val_u_energie = _recuperer_mesure(["energie_kcal", "energie", "valeur_energetique_au10g"])
    val_u_graisses = _recuperer_mesure(["graisses", "matieres_grasses", "matières_grasses", "lipides_100g", "fat"])
    val_u_sucres = _recuperer_mesure(["sucres", "dont_sucres", "sugar"])
    val_u_proteines = _recuperer_mesure(["proteines", "protéines", "téines", "protein"])
    val_u_sel = _recuperer_mesure(["sel", "salt"])

    if val_u_energie != "inconnu":
        champs["energie_kcal"] = val_u_energie
    if val_u_graisses != "inconnu":
        champs["graisses"] = val_u_graisses
    if val_u_sucres != "inconnu":
        champs["sucres"] = val_u_sucres
    if val_u_proteines != "inconnu":
        champs["proteines"] = val_u_proteines
    if val_u_sel != "inconnu":
        champs["sel"] = val_u_sel

    # 5. Détermination du code-barres final et requête Open Food Facts
    code_final = code_barres_force or code_detecte or extraire_code_barres_texte(texte)
    off = chercher_produit(code_final) if code_final else None

    if code_barres_force:
        mode_detection = "Manuel"
    elif code_detecte:
        mode_detection = "Vision directe"
    elif code_final:
        mode_detection = "OCR (Texte)"
    else:
        mode_detection = "Aucun détecté"

    if off and off.get("nom") and off.get("nom") != "inconnu":
        document_universel["product_name"] = off["nom"]

    # 6. Comparaison valorisante Étiquette vs Base
    off_dict = off or {}

    def _statut_comparaison(val_ocr, val_off, tolerance=0.10):
        ocr_dispo = val_ocr not in [None, "inconnu", ""]
        off_dispo = val_off not in [None, "inconnu", ""]

        if not ocr_dispo and not off_dispo:
            return "⚪ Non disponible"
        if ocr_dispo and not off_dispo:
            return f"📸 {val_ocr} (Uniquement sur étiquette)"
        if not ocr_dispo and off_dispo:
            return f"🌐 {val_off} (Uniquement sur base OFF)"

        try:
            def _nombre(valeur):
                texte_valeur = str(valeur).replace(",", ".")
                texte_valeur = re.sub(r"[^\d.\-]", "", texte_valeur)
                return float(texte_valeur)

            o = _nombre(val_ocr)
            b = _nombre(val_off)
            diff = abs(o - b)
            if diff <= (b * tolerance) or diff <= 0.5:
                return f"✅ Conforme ({o:g} vs {b:g})"
            return f"❌ Écart détecté ({o:g} vs {b:g})"
        except (ValueError, TypeError):
            return "Indéterminé"

    ecarts = {
        "Énergie (kcal)": _statut_comparaison(champs.get("energie_kcal"), off_dict.get("energie_kcal")),
        "Matières grasses": _statut_comparaison(champs.get("graisses"), off_dict.get("graisses_g")),
        "Sucres": _statut_comparaison(champs.get("sucres"), off_dict.get("sucres_g")),
        "Protéines": _statut_comparaison(champs.get("proteines"), off_dict.get("proteines_g")),
        "Sel": _statut_comparaison(champs.get("sel"), off_dict.get("sel_g")),
    }

    confiance_moyenne = (
        sum(score for _, score in lignes_avec_confiance) / len(lignes_avec_confiance)
        if lignes_avec_confiance else 0.0
    )

    return {
        "texte": texte,
        "champs": champs,
        "document_universel": document_universel,
        "confiances_lignes": lignes_avec_confiance,
        "confiance_ocr_moyenne": confiance_moyenne,
        "code_barres": code_final,
        "mode_detection_code": mode_detection,
        "off": off,
        "ecarts": ecarts,
    }


def resume_court(resultat: dict) -> str:
    """
    Génère un résumé textuel court, idéal pour un canal secondaire ou un encadré de synthèse.
    """
    nom = (resultat.get("off") or {}).get("nom") or resultat.get("document_universel", {}).get("product_name", "Produit inconnu")
    code = resultat.get("code_barres") or "Non détecté"

    lignes = [f"• {c} : {s}" for c, s in resultat.get("ecarts", {}).items()]

    texte = f"📋 Produit : {nom} (Code: {code})\n" + "\n".join(lignes)
    return texte + "\n\n⚠️ Attention : ce n'est pas un avis médical."
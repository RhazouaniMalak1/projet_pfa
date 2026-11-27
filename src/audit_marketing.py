"""
src/audit_marketing.py - Module d'Audit Marketing & Traçabilité Géographique.
1. Détection du Greenwashing et des allégations trompeuses (NLP + Nutrition).
2. Traçabilité GS1 et valorisation des produits Made in Morocco (Préfixe 611).
"""

import re
import math
import unicodedata


def verifier_origine_maroc(code_barres: str) -> dict:
    """
    Identifie l'origine du produit selon les préfixes officiels GS1.
    Valorise particulièrement le préfixe 611 (Maroc).
    """
    if not code_barres:
        return {"est_marocain": False, "pays": "Inconnu", "badge": None}

    # Nettoyage des chiffres uniquement
    cb = re.sub(r"\D", "", str(code_barres))

    # Préfixe officiel GS1 Maroc : 611
    if cb.startswith("611"):
        return {
            "est_marocain": True,
            "pays": "Maroc",
            "prefixe": "611",
            "titre": "🇲🇦 Produit National Marocain (GS1 Maroc 611)",
            "message": "Enregistré au Maroc. Soutient l'industrie locale et réduit l'empreinte carbone liée au transport international (Circuit court)."
        }

    # Préfixes internationaux courants pour information
    prefixes_monde = {
        ("300", "379"): ("France", "🇫🇷"),
        ("840", "849"): ("Espagne", "🇪🇸"),
        ("800", "839"): ("Italie", "🇮🇹"),
        ("760", "769"): ("Suisse", "🇨🇭"),
        ("400", "440"): ("Allemagne", "🇩🇪"),
        ("500", "509"): ("Royaume-Uni", "🇬🇧"),
        ("619", "619"): ("Tunisie", "🇹🇳"),
        ("613", "613"): ("Algérie", "🇩🇿"),
        ("622", "622"): ("Égypte", "🇪🇬")
    }

    pays_detecte = "International"
    drapeau = "🌍"
    if len(cb) >= 3:
        pref3 = cb[:3]
        for (debut, fin), (pays, drap) in prefixes_monde.items():
            if debut <= pref3 <= fin:
                pays_detecte = pays
                drapeau = drap
                break

    return {
        "est_marocain": False,
        "pays": pays_detecte,
        "prefixe": cb[:3] if len(cb) >= 3 else "N/A",
        "titre": f"{drapeau} Produit Importé ({pays_detecte})",
        "message": f"Code-barres enregistré sous le préfixe {pays_detecte}. Empreinte logistique internationale."
    }


def detecter_greenwashing(texte_ocr: str, sucre: float, gras: float, energie: float, nova: str = None) -> list[dict]:
    """
    Confronte les slogans marketing lus par l'OCR aux réalités chimiques du produit.
    Retourne la liste des allégations trompeuses identifiées.
    """
    if not texte_ocr:
        return []

    # Normalisation sans accents pour le matching NLP
    t_clean = unicodedata.normalize('NFKD', str(texte_ocr).lower()).encode('ASCII', 'ignore').decode('utf-8')
    alertes = []

    def _valide(v):
        return v is not None and not (isinstance(v, float) and math.isnan(v))

    # --- 1. Piège : « Sans sucre » / « Sans sucres ajoutés » ---
    if any(m in t_clean for m in ["sans sucre", "sans sucres", "zero sucre", "0% sucre", "no sugar", "sans saccharose"]):
        if _valide(sucre) and sucre > 5.0:
            alertes.append({
                "type": "sucre",
                "gravite": "Haute",
                "allegation": "Sans sucre / Sans sucres ajoutés",
                "verdict": f"⚠️ **Allégation trompeuse :** L'emballage promet une absence de sucre, or l'analyse nutritionnelle révèle **{sucre:.1f}g de sucres pour 100g** (concentrés de jus, mélasse ou hydrolyse)."
            })

    # --- 2. Piège : « Allégé en gras / 0% MG » mais bourré de sucre ---
    if any(m in t_clean for m in ["0% mg", "0% matiere grasse", "allege en gras", "light", "faible en gras", "sans gras"]):
        if _valide(sucre) and sucre > 12.0:
            alertes.append({
                "type": "gras_sucre",
                "gravite": "Moyenne",
                "allegation": "Allégé en matières grasses / 0% MG",
                "verdict": f"⚠️ **Compensation par le sucre :** Le gras a été réduit mais masqué par une dose importante de sucres (**{sucre:.1f}g / 100g**) pour préserver la texture et l'appétence."
            })

    # --- 3. Piège : « 100% Naturel / Authentique » pour un aliment ultra-transformé ---
    if any(m in t_clean for m in ["100% naturel", "tout naturel", "pur et naturel", "recette authentique", "comme a la maison", "artisanal"]):
        nova_str = str(nova).upper() if nova else ""
        a_des_additifs = bool(re.search(r"\b(e\d{3,4}[a-z]?)\b", t_clean))
        if "4" in nova_str or a_des_additifs:
            alertes.append({
                "type": "naturel",
                "gravite": "Haute",
                "allegation": "100% Naturel / Recette Traditionnelle",
                "verdict": "⚠️ **Faux produit naturel :** L'emballage revendique la naturalité alors que la formule contient des **additifs chimiques de synthèse ou relève de la catégorie NOVA 4 (aliment ultra-transformé)**."
            })

    # --- 4. Piège : « Énergie & Vitalité » qui n'est qu'un shoot de sucre rapide ---
    if any(m in t_clean for m in ["vitalite", "energie durable", "coup de fouet", "plein d'energie", "force"]):
        if _valide(sucre) and sucre >= 20.0:
            alertes.append({
                "type": "energie",
                "gravite": "Moyenne",
                "allegation": "Énergie & Vitalité",
                "verdict": f"⚠️ **Énergie de mauvaise qualité :** La promesse d'énergie provient quasi-exclusivement d'une surcharge de sucres simples (**{sucre:.1f}g**), induisant un pic glycémique suivi d'une fringale."
            })

    # --- 5. Piège : « Riche en fruits » avec sirops industriels ---
    if any(m in t_clean for m in ["riche en fruits", "aux vrais fruits", "concentre de fruits"]):
        if _valide(sucre) and sucre > 25.0 and any(s in t_clean for s in ["sirop", "glucose", "fructose"]):
            alertes.append({
                "type": "fruits",
                "gravite": "Moyenne",
                "allegation": "Riche en vrais fruits",
                "verdict": f"⚠️ **Illusion fruitière :** La part de fruits frais est minime face à une base industrielle de sirops de glucose-fructose concentrés (**{sucre:.1f}g de sucres**)."
            })

    return alertes
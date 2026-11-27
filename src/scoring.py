"""
src/scoring.py - Moteur de scoring nutritionnel, seuils et compatibilité profil complet.
Détecte les 14 allergènes majeurs (FR/EN/AR/tags OFF) et tous les problèmes de santé.
"""

import re
import math
import unicodedata
import numpy as np

from src.profils_sante import evaluer_profils_sante


def _sans_accents(texte: str) -> str:
    return unicodedata.normalize("NFKD", str(texte or "")).encode("ASCII", "ignore").decode("utf-8").lower()


def _extraire_valeur_numerique(valeur):
    """Convertit en float propre et élimine rigoureusement les NaN."""
    if valeur in [None, "inconnu", "none", "n/a", "", "nan", np.nan]:
        return None
    try:
        if isinstance(valeur, float) and math.isnan(valeur):
            return None
        val_str = str(valeur).replace("g", "").replace("kcal", "").replace(",", ".").strip()
        val = float(val_str)
        return None if math.isnan(val) else val
    except (ValueError, TypeError):
        return None


# --- LISTES DES TERMES PROHIBÉS (PORC, ALCOOL, RÉGIMES) ---
TERMES_PORC = [
    "porc", "porcin", "porcine", "lardon", "lardons", "jambon", "saindoux",
    "bacon", "pork", "lard", "pork gelatin", "gelatine de porc", "gélatine de porc",
    "gélatine porcine", "gelatine porcine", "خنزير", "شحم الخنزير", "جيلاتين خنزير",
]

TERMES_ALCOOL = [
    "alcool", "alcohol", "éthanol", "ethanol", "liqueur", "rhum", "rum",
    "bière", "beer", "vin", "wine", "kirsch", "cognac", "whisky", "whiskey",
    "vodka", "armagnac", "cidre", "amaretto", "arôme alcoolisé", "arome alcoolise",
    "spiritueux", "كحول", "خمر", "نبيذ", "جعة",
]

# --- 14 ALLERGÈNES OFFICIELS (FR + EN + AR + TAGS OFF + DÉRIVÉS CACHÉS) ---
ALLERGENES_LEXIQUE = {
    "gluten": {
        "mots": [
            "gluten", "en:gluten", "ble", "wheat", "froment", "farine de ble", "wheat flour",
            "seigle", "rye", "orge", "barley", "malt", "avoine", "oat", "oats",
            "epeautre", "spelt", "kamut", "triticale", "semoule", "couscous", "boulgour",
            "chapelure", "biscotte", "pates alimentaires", "oreo", "غلوتين", "قمح", "شعير",
        ],
        "regex_specifiques": [
            r"\bfarine(?!\s+de\s+(?:mais|riz|sarrasin|pois|amande|coco|manioc|chataigne|lentille|lupin|soja))\b",
        ],
        "exceptions_sans": ["sans gluten", "gluten free", "gluten-free"],
    },
    "lait": {
        "mots": [
            "lait", "en:milk", "lactose", "milk", "dairy", "lactoserum", "whey",
            "caseine", "caseinate", "fromage", "cheese", "yaourt", "yogurt", "yoghurt",
            "creme fraiche", "creme de lait", "milk powder", "poudre de lait", "skimmed milk",
            "petit-lait", "laitier", "حليب", "لاكتوز", "جبن", "زبدة",
        ],
        "regex_specifiques": [
            r"\bbeurre(?!\s+de\s+(?:cacao|karite|cacahuete|noisette|amande))\b",
            r"\bbutter(?!\s*(?:cocoa|peanut|almond|shea))\b",
            r"(?<!cocoa\s)\bcream\b",
        ],
        "faux_positifs": ["lait de coco", "lait d'amande", "lait de soja", "lait d'avoine", "lait de riz", "beurre de cacao", "cocoa butter"],
        "exceptions_sans": ["sans lactose", "lactose-free", "lactose free", "100% vegetal", "vegan"],
    },
    "oeuf": {
        "mots": [
            "oeuf", "oeufs", "egg", "eggs", "en:eggs", "albumine", "ovalbumine",
            "lysozyme", "blanc d'oeuf", "jaune d'oeuf", "mayonnaise", "بيض",
        ],
    },
    "arachide": {
        "mots": [
            "arachide", "arachides", "cacahuete", "cacahuetes", "peanut", "peanuts",
            "en:peanuts", "beurre de cacahuete", "peanut butter", "فول سوداني", "كاوكاو",
        ],
    },
    "fruits a coque": {
        "mots": [
            "fruits a coque", "en:nuts", "noisette", "noisettes", "hazelnut", "hazelnuts",
            "amande", "amandes", "almond", "almonds", "noix de cajou", "cajou", "cashew",
            "pistache", "pistaches", "pistachio", "pecan", "macadamia", "noix du bresil",
            "walnut", "walnuts", "pignon de pin", "praline", "pralin", "مكسرات", "لوز", "جوز", "بندق",
        ],
        "regex_specifiques": [
            r"\bnoix(?!\s+de\s+(?:coco|muscade))\b",
        ],
    },
    "soja": {
        "mots": [
            "soja", "soy", "soya", "soybean", "soybeans", "en:soybeans",
            "tofu", "edamame", "lecithine de soja", "soy lecithin", "صويا",
        ],
    },
    "poisson": {
        "mots": [
            "poisson", "poissons", "fish", "en:fish", "thon", "tuna", "saumon", "salmon",
            "sardine", "maquereau", "cabillaud", "morue", "anchois", "surimi", "سمك", "تونة",
        ],
    },
    "crustaces": {
        "mots": [
            "crustace", "crustaces", "crustaceans", "en:crustaceans", "crevette",
            "shrimp", "prawn", "crabe", "crab", "homard", "lobster", "langoustine", "قشريات", "جمبري",
        ],
    },
    "mollusques": {
        "mots": [
            "mollusque", "mollusques", "molluscs", "en:molluscs", "moule", "mussel",
            "huitre", "oyster", "calamar", "calmar", "squid", "poulpe", "octopus", "seiche", "رخويات",
        ],
    },
    "sesame": {
        "mots": [
            "sesame", "en:sesame-seeds", "graines de sesame", "sesame seeds",
            "tahini", "tahin", "halva", "سمسم", "زنجلان",
        ],
    },
    "moutarde": {
        "mots": ["moutarde", "mustard", "en:mustard", "graine de moutarde", "خردل"],
    },
    "celeri": {
        "mots": ["celeri", "celery", "en:celery", "celeri-rave", "كرفس"],
    },
    "lupin": {
        "mots": ["lupin", "lupine", "en:lupin", "farine de lupin", "ترمس"],
    },
    "sulfites": {
        "mots": [
            "sulfite", "sulfites", "sulphite", "sulphites", "anhydride sulfureux",
            "en:sulphur-dioxide-and-sulphites", "metabisulfite", "bisulfite",
            "e220", "e221", "e222", "e223", "e224", "e226", "e227", "e228",
        ],
    },
}

ALLERGENES_SYNONYMES_NOM = {
    "lactose": "lait",
    "coeliaque": "gluten",
    "celiaque": "gluten",
    "ble": "gluten",
    "cacahuete": "arachide",
    "noix": "fruits a coque",
    "fruits à coque": "fruits a coque",
    "amande": "fruits a coque",
    "noisette": "fruits a coque",
    "oeufs": "oeuf",
    "poissons": "poisson",
    "crustacés": "crustaces",
    "sésame": "sesame",
    "céleri": "celeri",
    "anhydride sulfureux": "sulfites",
}


def verifier_allergene(nom_allergene: str, texte_principal: str, texte_traces: str = "") -> dict:
    """
    Vérifie si un allergène (ou ses dérivés FR/EN/AR/tags) est présent de façon confirmée ou en traces.
    Retourne {'statut': 'AUCUN'|'TRACES'|'CONFIRME', 'terme': str|None}.
    """
    cle = _sans_accents(nom_allergene).strip()
    cle = ALLERGENES_SYNONYMES_NOM.get(cle, cle)
    regle = ALLERGENES_LEXIQUE.get(cle, {"mots": [cle]})

    t_main = _sans_accents(texte_principal)
    t_traces = _sans_accents(texte_traces)

    # Retirer les faux positifs connus (ex: beurre de cacao pour le lait)
    for fp in regle.get("faux_positifs", []):
        t_main = t_main.replace(_sans_accents(fp), " ")
        t_traces = t_traces.replace(_sans_accents(fp), " ")

    # Exceptions explicites (ex: "sans gluten") uniquement si pas d'ingrédient interdit explicite
    exceptions = [_sans_accents(e) for e in regle.get("exceptions_sans", [])]
    if any(ex in t_main for ex in exceptions) and not any(
        w in t_main for w in ["farine de ble", "wheat flour", "seigle", "orge", "malt", "oreo"]
    ):
        return {"statut": "AUCUN", "terme": None}

    def _chercher_dans(txt: str) -> str | None:
        if not txt.strip():
            return None
        for mot in regle.get("mots", []):
            m_sa = _sans_accents(mot)
            if ":" in m_sa:
                if m_sa in txt:
                    return mot
            elif re.search(r"(?:^|\b)" + re.escape(m_sa) + r"(?:\b|$)", txt):
                return mot
        for pat in regle.get("regex_specifiques", []):
            m_reg = re.search(pat, txt)
            if m_reg:
                return m_reg.group(0)
        return None

    terme_confirme = _chercher_dans(t_main)
    if terme_confirme:
        return {"statut": "CONFIRME", "terme": terme_confirme}

    terme_trace = _chercher_dans(t_traces)
    if terme_trace:
        return {"statut": "TRACES", "terme": terme_trace}

    return {"statut": "AUCUN", "terme": None}


def verifier_presence_porc(texte_ingredients: str, nom_produit: str = "") -> dict:
    texte = _sans_accents(f"{texte_ingredients} {nom_produit}")

    for terme in TERMES_PORC:
        if _sans_accents(terme) in texte:
            return {
                "statut": "CONFIRME",
                "terme": terme,
                "message": f"Présence de porc confirmée ({terme})",
            }

    contient_gelatine = any(g in texte for g in ["gelatine", "gelatin", "e441"])
    est_confiserie = any(c in texte for c in ["marshmallow", "guimauve", "bonbon", "gummy", "candy", "sweet"])

    if contient_gelatine or est_confiserie:
        certifie_sans_porc = any(v in texte for v in [
            "boeuf", "bovine", "beef", "poisson", "fish", "vegetale", "halal", "kosher", "agar", "pectine",
        ])
        if not certifie_sans_porc:
            return {
                "statut": "SUSPECT",
                "terme": "gélatine",
                "message": "Gélatine d'origine non précisée (suspicion de porc)",
            }

    return {"statut": "AUCUN", "terme": None, "message": "Aucun dérivé de porc détecté"}


def verifier_presence_alcool(texte_ingredients: str, nutriments: dict = None) -> dict:
    texte = _sans_accents(texte_ingredients)
    nutr = nutriments or {}

    degre_alcool = _extraire_valeur_numerique(nutr.get("alcohol_100g") or nutr.get("alcohol"))
    if degre_alcool is not None and degre_alcool > 0:
        return {"statut": "CONFIRME", "message": f"Contient de l'alcool ({degre_alcool:g}% vol)"}

    if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|pourcent)\s*(?:vol(?:ume)?\.?|alc(?:ool)?\.?)\b", texte):
        return {"statut": "CONFIRME", "message": "Contient de l'alcool (volume alcoolique détecté)"}

    for terme in TERMES_ALCOOL:
        t_sa = _sans_accents(terme)
        if t_sa == "alcool" and "vinaigre d'alcool" in texte:
            continue
        if t_sa == "vin" and "vinaigre" in texte:
            continue
        if re.search(r"(?:^|\b)" + re.escape(t_sa) + r"(?:\b|$)", texte):
            return {"statut": "CONFIRME", "message": f"Présence d'alcool détectée ({terme.capitalize()})"}

    return {"statut": "AUCUN", "message": "Sans alcool détecté"}


def analyser_seuils_nutriments(nutriments: dict) -> dict:
    if not isinstance(nutriments, dict):
        nutriments = {}

    points_positifs = []
    alertes = []

    sucre = _extraire_valeur_numerique(nutriments.get("sucres") or nutriments.get("sugars_100g") or nutriments.get("sucres_g"))
    if sucre is not None:
        if sucre <= 5.0:
            points_positifs.append(f"Faible en sucres ({sucre:.1f}g/100g)")
        elif sucre > 12.5:
            alertes.append(f"Riche en sucres ({sucre:.1f}g/100g)")

    sel = _extraire_valeur_numerique(nutriments.get("sel") or nutriments.get("salt_100g") or nutriments.get("sel_g"))
    if sel is not None:
        if sel <= 0.3:
            points_positifs.append(f"Faible teneur en sel ({sel:.2f}g/100g)")
        elif sel > 1.2:
            alertes.append(f"Teneur élevée en sel ({sel:.2f}g/100g)")

    gras = _extraire_valeur_numerique(nutriments.get("graisses") or nutriments.get("fat_100g") or nutriments.get("graisses_g"))
    if gras is not None:
        if gras <= 3.0:
            points_positifs.append(f"Faible teneur en matières grasses ({gras:.1f}g/100g)")
        elif gras > 17.5:
            alertes.append(f"Riche en matières grasses ({gras:.1f}g/100g)")

    prot = _extraire_valeur_numerique(nutriments.get("proteines") or nutriments.get("proteins_100g") or nutriments.get("proteines_g"))
    if prot is not None and prot >= 10.0:
        points_positifs.append(f"Bonne source de protéines ({prot:.1f}g/100g)")

    return {"points_positifs": points_positifs, "alertes": alertes}


def calculer_score_general(nutriments: dict, nutriscore: str = "INCONNU", nova: str = "INCONNU", *args, **kwargs) -> dict:
    score = 50.0
    pts_pos = []
    pts_vig = []

    scores_ns = {"A": 30, "B": 20, "C": 0, "D": -15, "E": -30}
    ns_propre = str(nutriscore).upper().strip()
    a_nutriscore = ns_propre in scores_ns
    if a_nutriscore:
        bonus = scores_ns[ns_propre]
        score += bonus
        if bonus > 0:
            pts_pos.append(f"Nutri-Score officiel {ns_propre}")
        elif bonus < 0:
            pts_vig.append(f"Nutri-Score officiel {ns_propre}")

    nova_str = str(nova).strip()
    if nova_str == "1":
        score += 15
        pts_pos.append("Aliment brut ou peu transformé (NOVA 1)")
    elif nova_str == "4":
        score -= 20
        pts_vig.append("Produit ultra-transformé (NOVA 4)")

    seuils = analyser_seuils_nutriments(nutriments)
    pts_pos.extend(seuils["points_positifs"])
    pts_vig.extend(seuils["alertes"])

    # Ajustement par nutriments réels (évite que tous les produits sans Nutri-Score restent à 50/100)
    sucre = _extraire_valeur_numerique((nutriments or {}).get("sucres") or (nutriments or {}).get("sugars_100g"))
    sel = _extraire_valeur_numerique((nutriments or {}).get("sel") or (nutriments or {}).get("salt_100g"))
    gras = _extraire_valeur_numerique((nutriments or {}).get("graisses") or (nutriments or {}).get("fat_100g"))
    energie = _extraire_valeur_numerique((nutriments or {}).get("energie_kcal") or (nutriments or {}).get("energy_kcal"))
    prot = _extraire_valeur_numerique((nutriments or {}).get("proteines") or (nutriments or {}).get("proteins_100g"))

    delta_nutr = 0.0
    if not a_nutriscore:
        if sucre is not None:
            delta_nutr += 10 if sucre <= 5 else (-12 if sucre > 20 else (-5 if sucre > 10 else 2))
        if gras is not None:
            delta_nutr += 8 if gras <= 3 else (-12 if gras > 20 else (-4 if gras > 12 else 0))
        if sel is not None:
            delta_nutr += 8 if sel <= 0.3 else (-10 if sel > 1.5 else 0)
        if energie is not None:
            delta_nutr += 8 if energie <= 60 else (-10 if energie > 420 else 0)
        if prot is not None and prot >= 8.0:
            delta_nutr += 6
    else:
        # Léger ajustement complémentaire sur les excès même si Nutri-Score présent
        if sucre is not None and sucre > 30:
            delta_nutr -= 8
        if gras is not None and gras > 25:
            delta_nutr -= 6

    score += delta_nutr
    score_final = max(5, min(100, int(round(score))))
    couleur = "#2ECC71" if score_final >= 70 else ("#F39C12" if score_final >= 45 else "#E74C3C")

    return {
        "score": score_final,
        "couleur": couleur,
        "points_positifs": pts_pos,
        "points_vigilance": pts_vig,
        "facteurs": pts_pos + pts_vig,
    }


def calculer_score_compatibilite(produit: dict, profil: dict) -> dict:
    """
    Évalue l'adéquation clinique complète :
    - 14 allergènes majeurs (ingrédients, tags OFF, nom, et traces)
    - Porc / Halal, Alcool, Régimes Végan / Végétarien
    - Pathologies : Diabète, Hypertension, Cholestérol, Surpoids/Obésité, Maladie Rénale, Femme enceinte, Enfants
    """
    score = 100
    alerte = None
    positives = []
    negatives = []

    if not isinstance(produit, dict):
        return {"score": 100, "couleur": "#2ECC71", "alerte": None, "positives": [], "negatives": []}

    profil = profil or {}
    profils_sante = profil.get("profils_sante", []) if isinstance(profil, dict) else []
    eval_clinique = evaluer_profils_sante(produit, profils_sante)

    if eval_clinique.get("alerte_bloquante"):
        return {
            "score": 0,
            "couleur": "#E74C3C",
            "alerte": f"🚨 {eval_clinique['alerte_bloquante']}",
            "positives": eval_clinique.get("positives", []),
            "negatives": eval_clinique.get("negatives", []),
        }

    score -= eval_clinique.get("malus", 0)
    score += eval_clinique.get("bonus", 0)
    positives.extend(eval_clinique.get("positives", []))
    negatives.extend(eval_clinique.get("negatives", []))

    # --- 1. EXTRACTION HYBRIDE DES NUTRIMENTS & TEXTES ---
    champs_ocr = produit.get("champs", {}) or {}
    off_obj = produit.get("off", {}) or {}
    off_nutr = off_obj.get("nutriments", {}) or off_obj.get("nutrition", {}) or off_obj

    def _recuperer_valeur(cles):
        for c in cles:
            v = _extraire_valeur_numerique(champs_ocr.get(c))
            if v is not None:
                return v
        for c in cles:
            v = _extraire_valeur_numerique(off_nutr.get(c))
            if v is not None:
                return v
        return None

    energie = _recuperer_valeur(["energie_kcal", "energy_kcal", "energy-kcal_100g"])
    sucre = _recuperer_valeur(["sucres", "sugars_100g", "sucres_g", "sugar"])
    sel = _recuperer_valeur(["sel", "salt_100g", "sel_g", "salt"])
    gras = _recuperer_valeur(["graisses", "fat_100g", "graisses_g", "fat"])
    sat = _recuperer_valeur(["acides_gras_satures", "saturated-fat_100g", "saturated_fat"])
    prot = _recuperer_valeur(["proteines", "proteins_100g", "proteines_g"])

    ingr_off = off_obj.get("ingredients_text") or off_obj.get("ingredients") or ""
    allerg_off = off_obj.get("allergenes") or off_obj.get("allergens") or off_obj.get("allergens_tags") or ""
    traces_off = off_obj.get("traces") or off_obj.get("traces_tags") or ""
    ingr_ocr = produit.get("texte") or champs_ocr.get("ingredients") or ""
    nom_prod = produit.get("nom") or off_obj.get("nom") or ""

    def _to_str(val):
        if isinstance(val, (list, tuple)):
            return " ".join(str(x) for x in val)
        return str(val or "")

    texte_principal = " ".join([_to_str(ingr_off), _to_str(allerg_off), _to_str(ingr_ocr), _to_str(nom_prod)])
    texte_traces = _to_str(traces_off)
    # Extraire aussi les mentions "peut contenir / traces de" dans le texte d'ingrédients
    m_traces_txt = re.search(r"(?:peut contenir|traces\s*(?:eventuelles\s*)?de|may contain)(.*)", _sans_accents(texte_principal))
    if m_traces_txt:
        texte_traces = f"{texte_traces} {m_traces_txt.group(1)}"
        texte_principal_sans_traces = _sans_accents(texte_principal)[:m_traces_txt.start()]
    else:
        texte_principal_sans_traces = texte_principal

    # --- 2. PORC, ALCOOL & RÉGIMES VÉGAN / VÉGÉTARIEN ---
    if profil.get("sans_porc", False):
        verif_porc = verifier_presence_porc(texte_principal, nom_prod)
        if verif_porc["statut"] == "CONFIRME":
            return {"score": 0, "couleur": "#E74C3C", "alerte": f"🚨 {verif_porc['message'].upper()}", "positives": [], "negatives": [verif_porc["message"]]}
        elif verif_porc["statut"] == "SUSPECT":
            score = min(score, 30)
            alerte = f"⚠️ {verif_porc['message']}"
            negatives.append(f"⚠️ {verif_porc['message']}")
        else:
            positives.append("Aucun dérivé de porc détecté")

    if profil.get("sans_alcool", False):
        verif_alc = verifier_presence_alcool(texte_principal, {"alcohol": off_nutr.get("alcohol")})
        if verif_alc["statut"] == "CONFIRME":
            return {"score": 0, "couleur": "#E74C3C", "alerte": f"🚨 {verif_alc['message'].upper()}", "positives": [], "negatives": [verif_alc["message"]]}
        positives.append("Sans alcool")

    regime = profil.get("regime", "Aucun")
    t_reg = _sans_accents(texte_principal)
    if regime in ("Végétarien", "Végan"):
        termes_viande = ["viande", "boeuf", "poulet", "dinde", "canard", "porc", "jambon", "poisson", "thon", "saumon", "gelatine", "meat", "beef", "chicken", "fish"]
        trouve_v = next((t for t in termes_viande if re.search(r"\b" + re.escape(t) + r"\b", t_reg)), None)
        if trouve_v:
            return {"score": 0, "couleur": "#E74C3C", "alerte": f"Incompatible régime {regime} : contient {trouve_v}", "positives": [], "negatives": [f"Ingrédient animal détecté ({trouve_v})"]}
        if regime == "Végan":
            for al_animal in ["Lait", "Oeuf"]:
                v_an = verifier_allergene(al_animal, texte_principal_sans_traces)
                if v_an["statut"] == "CONFIRME":
                    return {"score": 0, "couleur": "#E74C3C", "alerte": f"Incompatible régime Végan : contient {v_an['terme']}", "positives": [], "negatives": [f"Produit d'origine animale ({v_an['terme']})"]}
            if re.search(r"\bmiel\b|\bhoney\b", t_reg):
                return {"score": 0, "couleur": "#E74C3C", "alerte": "Incompatible régime Végan : contient du miel", "positives": [], "negatives": ["Miel détecté"]}

    # --- 3. VÉRIFICATION DES 14 ALLERGÈNES (FR + EN + AR + TAGS + TRACES) ---
    for allergene in profil.get("allergenes", []):
        res_al = verifier_allergene(allergene, texte_principal_sans_traces, texte_traces)
        if res_al["statut"] == "CONFIRME":
            return {
                "score": 0,
                "couleur": "#E74C3C",
                "alerte": f"Incompatible : présence de {allergene.upper()} détectée ({res_al['terme']})",
                "positives": [],
                "negatives": [f"Allergène {allergene} détecté ({res_al['terme']})"],
            }
        elif res_al["statut"] == "TRACES":
            score = min(score, 25)
            alerte = alerte or f"⚠️ Risque de traces de {allergene.upper()} ({res_al['terme']})"
            negatives.append(f"⚠️ Traces éventuelles de {allergene} signalées")

    # --- 4. PROBLÈMES DE SANTÉ DÉTAILLÉS ---
    ps_lower = " ".join(_sans_accents(s) for s in profils_sante)

    # A. Diabète / Contrôle glycémique
    if "diabet" in ps_lower or profil.get("peu_de_sucre"):
        if sucre is not None:
            if sucre > 10.0:
                score -= min(80, int((sucre - 5.0) * 2.5))
                negatives.append(f"Teneur en sucre excessive ({sucre:.1f}g/100g) pour un profil diabétique")
                if sucre > 25.0:
                    alerte = alerte or f"⚠️ Déconseillé aux diabétiques ({sucre:.1f}g de sucres pour 100g)"
            elif sucre <= 5.0:
                positives.append(f"Faible en sucre ({sucre:.1f}g/100g)")
            else:
                negatives.append(f"Teneur modérée en sucre ({sucre:.1f}g/100g)")
        if any(s in t_reg for s in ["sirop de glucose", "glucose-fructose", "sucre inverti"]):
            score -= 15
            negatives.append("Contient des sucres rapides à index glycémique élevé (sirop glucose-fructose)")

    # B. Hypertension / Cardiaque / Régime sans sel
    if profil.get("peu_de_sel") or any(k in ps_lower for k in ["hypertension", "tension", "cardiaque", "coeur"]):
        if sel is not None:
            if sel >= 0.8:
                score -= min(55, int((sel - 0.8) * 35) + 20)
                negatives.append(f"Teneur en sel élevée ({sel:.2f}g/100g)")
                if sel >= 1.5:
                    alerte = alerte or f"⚠️ Trop salé pour l'hypertension ({sel:.2f}g/100g)"
            elif sel <= 0.3:
                positives.append(f"Faible en sel ({sel:.2f}g/100g)")
        if any(m in t_reg for m in ["e621", "glutamate", "e250", "nitrite"]):
            score -= 15
            negatives.append("Contient des additifs sodiques ou nitrites à limiter")

    # C. Cholestérol / Lipides
    if profil.get("peu_de_gras") or any(k in ps_lower for k in ["cholesterol", "triglyceride", "cardiovasculaire"]):
        if gras is not None:
            if gras > 17.5:
                score -= 30
                negatives.append(f"Très riche en matières grasses ({gras:.1f}g/100g)")
            elif gras > 12.0:
                score -= 15
                negatives.append(f"Teneur notable en graisses ({gras:.1f}g/100g)")
            else:
                positives.append(f"Teneur modérée en graisses ({gras:.1f}g/100g)")
        if sat is not None and sat > 5.0:
            score -= 20
            negatives.append(f"Riche en acides gras saturés ({sat:.1f}g/100g)")
        if any(g in t_reg for g in ["huile de palme", "palm oil", "hydrogenee", "hydrogenated"]):
            score -= 15
            negatives.append("Contient des graisses saturées/hydrogénées (huile de palme)")

    # D. Surpoids / Obésité / Perte de poids
    if any(k in ps_lower for k in ["obesit", "surpoids", "maigrir", "regime minceur", "perte de poids"]):
        if energie is not None and energie > 400:
            score -= 25
            negatives.append(f"Densité calorique élevée ({energie:.0f} kcal/100g)")
        if sucre is not None and sucre > 15:
            score -= 20
            negatives.append(f"Apport élevé en sucres simples ({sucre:.1f}g/100g)")

    # E. Maladie rénale / Insuffisance rénale
    if any(k in ps_lower for k in ["renal", "rein"]):
        if sel is not None and sel > 0.6:
            score -= 35
            negatives.append(f"Sodium excessif pour un suivi rénal ({sel:.2f}g/100g)")
        if prot is not None and prot > 20.0:
            score -= 20
            negatives.append(f"Apport protéique élevé ({prot:.1f}g/100g)")
        if any(p in t_reg for p in ["e338", "e339", "e340", "e341", "e450", "e451", "e452", "phosphate"]):
            score -= 20
            negatives.append("Contient des additifs phosphatés à éviter en cas d'insuffisance rénale")

    # F. Femme enceinte
    if any(k in ps_lower for k in ["enceinte", "grossesse"]):
        verif_alc_enc = verifier_presence_alcool(texte_principal, {"alcohol": off_nutr.get("alcohol")})
        if verif_alc_enc["statut"] == "CONFIRME":
            return {"score": 0, "couleur": "#E74C3C", "alerte": "🚨 ALCOOL STRICTEMENT DÉCONSEILLÉ (Grossesse)", "positives": [], "negatives": ["Présence d'alcool"]}
        if any(c in t_reg for c in ["cafeine", "caffeine", "taurine", "lait cru", "raw milk", "e951", "aspartame"]):
            score -= 25
            negatives.append("Ingrédient à limiter pendant la grossesse (caféine / lait cru / édulcorants)")

    # G. Enfants
    if any(k in ps_lower for k in ["enfant", "pediatri"]):
        colorants_azo = ["e102", "e104", "e110", "e122", "e124", "e129"]
        if any(c in t_reg for c in colorants_azo):
            score -= 30
            negatives.append("Contient des colorants azoïques susceptibles d'affecter l'attention des enfants")
        if any(c in t_reg for c in ["cafeine", "caffeine", "taurine"]):
            return {"score": 0, "couleur": "#E74C3C", "alerte": "🚨 Stimulants (caféine/taurine) inadaptés aux enfants", "positives": [], "negatives": ["Stimulant détecté"]}

    score_final = max(0, min(100, int(score)))
    couleur = "#2ECC71" if score_final >= 75 else ("#F39C12" if score_final >= 50 else "#E74C3C")

    return {
        "score": score_final,
        "couleur": couleur,
        "alerte": alerte,
        "positives": list(dict.fromkeys(positives)),
        "negatives": list(dict.fromkeys(negatives)),
    }
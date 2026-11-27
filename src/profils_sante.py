"""
src/profils_sante.py - Règles d'experts pour les profils santé étendus.
"""

COLORANTS_ENFANTS_DANGEREUX = ["E102", "E104", "E110", "E122", "E124", "E129"]

EDULCORANTS = [
    "E950", "E951", "E952", "E954", "E955", "E961", "E962",
    "aspartame", "acésulfame", "acesulfame", "sucralose", "saccharine",
    "cyclamate",
]


def evaluer_profils_sante(produit: dict, profils_actifs: list[str]) -> dict:
    if not profils_actifs or "Aucun" in profils_actifs:
        return {"malus": 0, "bonus": 0, "alerte_bloquante": None, "positives": [], "negatives": []}

    champs = produit.get("champs") or {}
    off = produit.get("off") or {}
    nutr_off = off.get("nutriments") or off or {}
    nutr_univ = (produit.get("document_universel") or {}).get("nutrition", {})

    def _recup(liste_cles):
        for source in [champs, nutr_off, nutr_univ, off]:
            if not isinstance(source, dict):
                continue
            for cle in liste_cles:
                val = source.get(cle)
                if val not in [None, "inconnu", "None", ""]:
                    try:
                        propre = str(val).replace("g", "").replace("kcal", "").replace("<", "").replace(">", "").strip()
                        return float(propre.replace(",", "."))
                    except (TypeError, ValueError):
                        pass
        return None

    sel = _recup(["sel", "sel_g", "salt", "salt_100g", "sodium"])
    sucre = _recup(["sucres", "sucres_g", "sugar", "sugars_100g", "dont_sucres"])
    gras_sat = _recup(["acides_gras_saturés", "acides_gras_satures", "saturated-fat_100g", "satures"])
    proteines = _recup(["proteines", "proteines_g", "protein", "proteins_100g"])

    ingr = (
        str(produit.get("ingredients") or "")
        + " " + str(off.get("ingredients") or "")
        + " " + str(produit.get("texte") or "")
    ).lower()
    nom = str(produit.get("nom") or off.get("nom") or "").lower()

    malus = 0
    bonus = 0
    alerte_bloquante = None
    positives = []
    negatives = []

    if "Hypertension" in profils_actifs:
        if sel is not None:
            if sel > 1.5:
                malus += 70
                alerte_bloquante = f"DANGER HYPERTENSION : Teneur excessive en sel ({sel:.2f}g/100g)"
                negatives.append(f"Taux de sel critique pour la tension ({sel:.2f}g/100g)")
            elif sel >= 0.8:
                malus += 50
                negatives.append(f"Teneur élevée en sel ({sel:.2f}g/100g) : déconseillé en cas d'hypertension")
            elif 0 < sel <= 0.3:
                bonus += 10
                positives.append(f"Faible en sel ({sel:.2f}g/100g) : idéal pour la tension")
        if "e621" in ingr or "glutamate" in ingr:
            malus += 15
            negatives.append("Contient du glutamate (exhausteur riche en sodium)")

    if "Cholestérol" in profils_actifs:
        if gras_sat is not None:
            if gras_sat > 5.0:
                malus += 50
                negatives.append(f"Trop riche en graisses saturées ({gras_sat:.1f}g/100g)")
            elif gras_sat > 2.5:
                malus += 25
                negatives.append(f"Teneur notable en graisses saturées ({gras_sat:.1f}g/100g)")
            elif 0 < gras_sat <= 1.0:
                positives.append("Très pauvre en acides gras saturés")
        if any(h in ingr for h in ["huile de palme", "palm oil", "graisse hydrogénée"]):
            malus += 30
            negatives.append("Contient de l'huile de palme ou graisses hydrogénées")

    if "Grossesse" in profils_actifs:
        degre_alc = _recup(["alcohol", "alcohol_100g"])
        if (degre_alc and degre_alc > 0) or any(a in ingr for a in ["alcool", "rhum", "vin", "bière", "liqueur"]):
            if "vinaigre d'alcool" not in ingr:
                return {
                    "malus": 100,
                    "bonus": 0,
                    "alerte_bloquante": "INTERDIT PENDANT LA GROSSESSE : Contient de l'alcool",
                    "positives": [],
                    "negatives": ["Présence d'alcool"],
                }
        if any(m in ingr or m in nom for m in ["lait cru", "au lait cru", "raw milk", "non pasteurisé"]):
            alerte_bloquante = "RISQUE GROSSESSE : Lait cru détecté (risque de listériose)"
            negatives.append("Lait cru non pasteurisé")

    if "Enfants" in profils_actifs:
        if any(c in ingr or c in nom for c in ["taurine", "caféine", "caffeine", "energy drink"]):
            return {
                "malus": 100,
                "bonus": 0,
                "alerte_bloquante": "DÉCONSEILLÉ AUX ENFANTS : Caféine / Stimulants",
                "positives": [],
                "negatives": ["Boisson énergisante"],
            }
        colorants_trouves = [c for c in COLORANTS_ENFANTS_DANGEREUX if c.lower() in ingr]
        if colorants_trouves:
            malus += 40
            negatives.append(f"Contient des colorants déconseillés aux enfants ({', '.join(colorants_trouves)})")
        edul_trouves = [e for e in EDULCORANTS if e.lower() in ingr]
        if edul_trouves:
            malus += 30
            negatives.append("Présence d'édulcorants intenses artificiels déconseillés pour les enfants")
        if sucre is not None and sucre > 15.0:
            malus += 35
            negatives.append(f"Trop sucré pour un enfant ({sucre:.1f}g/100g)")

    if "Sportifs" in profils_actifs:
        if proteines is not None and proteines >= 10.0:
            bonus += 20
            positives.append(f"Riche en protéines ({proteines:.1f}g/100g)")

    return {
        "malus": malus,
        "bonus": bonus,
        "alerte_bloquante": alerte_bloquante,
        "positives": positives,
        "negatives": negatives,
    }

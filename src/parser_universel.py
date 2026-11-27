import re
import unicodedata

GROUPES_METRIQUES = {
    "nutrition": [
        "energie", "energy", "calories", "kcal", "kj",
        "graisse", "matiere", "matière", "fat", "lipide", "sature", "saturated",
        "glucide", "carbohydrate", "sucre", "sugar",
        "proteine", "protein", "pitias", "sel", "salt", "sodium", "fibre", "fiber",
    ],
    "minerals": [
        "calcium", "magnesium", "magnésium", "potassium",
        "fer", "iron", "zinc", "bicarbonate", "sulfate", "nitrate",
        "chlorure", "fluorure", "phosphore",
    ],
    "vitamins": ["vitamine", "vitamin", "acide folique", "biotine", "niacine"],
    "other_information": [
        "ph", "residu sec", "résidu sec", "acidite", "acidité",
        "alcool", "alcohol", "caffeine", "caféine", "taurine",
    ],
}


def _sans_accents(texte: str) -> str:
    return unicodedata.normalize("NFKD", texte).encode("ASCII", "ignore").decode("utf-8").lower()


def nettoyer_texte(texte: str) -> str:
    texte = texte.replace("’", "'").replace("œ", "oe")
    return re.sub(r"\s+", " ", texte).strip()


def extraire_liste_mots(texte: str, declencheurs: list[str]) -> list[str]:
    pattern = r"(?:" + "|".join(declencheurs) + r")\s*[:\.]?\s*(.*?)(?=(?:ingr[ée]dients?|allerg[èe]nes?|traces?|valeurs?|conservation|service|fabriqu[ée]|$))"
    match = re.search(pattern, texte, re.IGNORECASE)
    if not match:
        return []
    elements = re.split(r"[,;\•\*\-\–\n]+", match.group(1).strip())
    resultats = []
    for el in elements:
        mot = el.strip().strip(".:()[]")
        if len(mot) > 1 and not re.match(r"^\d+$", mot):
            resultats.append(mot.capitalize())
    return resultats


def classifier_cle(nom_mesure: str) -> str:
    nom_lower = _sans_accents(nom_mesure)
    for groupe, mots in GROUPES_METRIQUES.items():
        if any(_sans_accents(mot) in nom_lower for mot in mots):
            return groupe
    return "other_information"


def extraire_metriques_universelles(texte: str) -> dict:
    """
    Parseur robuste avec désaccentuation, gestion des artefacts OCR (Pitias/Se),
    sélection fiable du 100g vs portion (ex: 476 kcal vs 52 kcal) et validation croisée 2 colonnes.
    """
    groupes = {"nutrition": {}, "minerals": {}, "vitamins": {}, "other_information": {}}

    texte_clean = texte.replace('"', "").replace("'", "").replace("€", "").replace("$", "")
    lignes_brutes = [l.strip() for l in texte_clean.splitlines() if l.strip()]

    # Exclure les lignes de référence adulte-type (8400 kJ / 2000 kcal)
    lignes = [
        l for l in lignes_brutes
        if not any(mot in _sans_accents(l) for mot in [
            "adulte-type", "adulte type", "apport de reference", "reference intake", "average adult", "de lence"
        ])
    ]
    texte_filtre = "\n".join(lignes)

    # Détecter si une colonne portion (ex: "POUR 30g" ou "(11 g)") est présente
    ratio_portion = None
    m_port = re.search(r"(?:pour|per|\()\s*(\d{1,2})\s*g\b", _sans_accents(texte_filtre))
    if m_port:
        g_port = int(m_port.group(1))
        if 5 <= g_port <= 80:
            ratio_portion = g_port / 100.0

    # 1. Extraction prioritaire de l'énergie en kcal (prend la valeur pour 100g = la plus élevée <= 950)
    tous_kcal = [
        float(x.replace(",", "."))
        for x in re.findall(r"(\d+(?:[\.,]\d+)?)\s*kcal\b", texte_filtre, re.IGNORECASE)
        if 0 <= float(x.replace(",", ".")) <= 950
    ]
    if tous_kcal:
        groupes["nutrition"]["energie_kcal"] = f"{max(tous_kcal):.0f} kcal"

    CIBLES = [
        ("energie_kcal", ["energie", "energy", "kcal", "valeur energetique"]),
        ("acides_gras_satures", ["dont acides gras satures", "acides gras satures", "of which saturates", "dont saturees", "dont satures", "saturees", "satures", "saturated", "saturates"]),
        ("graisses", ["matieres grasses", "matiere grasse", "graisses", "graisse", "lipides", "fat"]),
        ("sucres", ["dont sucres", "of which sugars", "sucres", "sucre", "sugars", "sugar"]),
        ("glucides", ["glucides", "glocides", "carbohydrate", "carbohydrates", "carbs"]),
        ("fibres", ["fibres alimentaires", "fibres", "fibre", "fiber"]),
        ("proteines", ["proteines", "proteine", "proleines", "pitias", "prtias", "protein"]),
        ("sel", ["sel", "se", "salt", "sodium"]),
    ]

    def _identifier_cible(lig_sa: str) -> str | None:
        if any(h in lig_sa for h in ["pour 100", "pour 30", "par 100", "valeurs nutritionnelles", "nutrition information", "moyennes"]):
            return None
        for nom_std, alias in CIBLES:
            for a in alias:
                if re.search(r"(?:^|\b)" + re.escape(a) + r"(?:\b|$)", lig_sa):
                    return nom_std
        return None

    def _extraire_candidat(chaine: str, est_energie: bool = False) -> tuple[float, bool, bool] | None:
        """Retourne (valeur, a_un_point_decimal, a_unite_g) ou None."""
        c = _sans_accents(chaine).replace(",", ".")
        if any(h in c for h in ["pour 100", "pour 30", "par 100", "100g", "30g"]) and not re.search(r"(matieres|sucres|glucides|fibres|sel|proteines|fat|sugar|protein|salt)", c):
            return None
        if re.fullmatch(r"\s*\d+(?:\.\d+)?\s*%\s*", c):
            return None
        c_sans_pct = re.sub(r"\d+(?:\.\d+)?\s*%", " ", c)

        if est_energie:
            mk = re.search(r"(\d+(?:\.\d+)?)\s*kcal", c_sans_pct)
            if mk:
                v = float(mk.group(1))
                return (v, "." in mk.group(1), True) if 0 <= v <= 950 else None
            return None

        m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg\b", c_sans_pct)
        if m_mg:
            v = round(float(m_mg.group(1)) / 1000.0, 3)
            return (v, True, True) if 0 <= v <= 100 else None

        m_g = re.search(r"(\d+(?:\.\d+)?)\s*g\b", c_sans_pct)
        if m_g:
            v = float(m_g.group(1))
            return (v, "." in m_g.group(1), True) if 0 <= v <= 100 else None

        m = re.search(r"\b(\d+(?:\.\d+)?)\b", c_sans_pct)
        if m:
            v = float(m.group(1))
            if 0 <= v <= 100:
                return (v, "." in m.group(1), False)
        return None

    def _resoudre_deux_colonnes(cand1, cand2):
        """Corrige les virgules perdues par l'OCR grâce au ratio portion (ex: 30g/100g = 0.30)."""
        v1, dec1, ug1 = cand1
        if not cand2 or ratio_portion is None:
            return v1
        v2, dec2, _ = cand2

        # Cas 1 : v1 a un point et 'g' (ex: 6.1g) mais v2 n'a pas de point (18g pour 1.8g) -> v1 est exact
        if dec1 and ug1 and not dec2 and abs(v1 * ratio_portion - (v2 / 10.0)) <= max(0.15, 0.12 * v1 * ratio_portion):
            return v1

        # Cas 2 : v1 a perdu sa virgule (ex: 23g vs 0.7g, 42g vs 1.3g)
        if not dec1 and dec2 and abs((v1 / 10.0) * ratio_portion - v2) <= max(0.15, 0.15 * v2):
            return round(v1 / 10.0, 2)

        # Cas 3 : v1 a perdu un zéro / décalage x10 (ex: 3.00 vs 9.0g)
        if v2 > v1 and dec2 and (v1 * 10.0) <= 100.0 and abs((v1 * 10.0) * ratio_portion - v2) <= max(0.3, 0.12 * v2):
            return round(v1 * 10.0, 2)

        return v1

    for i, lig in enumerate(lignes):
        cible = _identifier_cible(_sans_accents(lig))
        if not cible or cible in groupes["nutrition"]:
            continue

        est_e = (cible == "energie_kcal")
        candidats = []

        c_ligne = _extraire_candidat(lig, est_energie=est_e)
        if c_ligne:
            candidats.append(c_ligne)

        for lig_suiv in lignes[i + 1:i + 5]:
            if _identifier_cible(_sans_accents(lig_suiv)) is not None:
                break
            c_s = _extraire_candidat(lig_suiv, est_energie=est_e)
            if c_s:
                candidats.append(c_s)
            if len(candidats) >= 2:
                break

        if candidats:
            val_finale = candidats[0][0] if est_e else _resoudre_deux_colonnes(candidats[0], candidats[1] if len(candidats) > 1 else None)
            unite = "kcal" if est_e else "g"
            groupes["nutrition"][cible] = f"{val_finale} {unite}"

    return groupes


def extraire_additifs(texte: str) -> list[str]:
    codes = re.findall(r"\b(E\s*\d{3,4}[a-z]?)\b", texte, re.IGNORECASE)
    return sorted(list(set(c.replace(" ", "").upper() for c in codes)))


def construire_json_dynamique(texte_ocr: str, nom_par_defaut: str = "Produit scanné") -> dict:
    # Conserver les retours à la ligne pour que l'analyseur ligne par ligne fonctionne
    texte_lignes_propres = "\n".join(
        re.sub(r"[ \t]+", " ", l.replace("’", "'").replace("œ", "oe")).strip()
        for l in texte_ocr.splitlines() if l.strip()
    )
    texte_plat = nettoyer_texte(texte_ocr)
    ingredients = extraire_liste_mots(texte_plat, ["ingr[ée]dients?", "composition"])
    allergenes = extraire_liste_mots(texte_plat, ["allerg[èe]nes?", "contient", "allergens?"])
    additifs = extraire_additifs(texte_plat)
    metriques = extraire_metriques_universelles(texte_lignes_propres)

    doc = {"product_name": nom_par_defaut, "nutrition": metriques["nutrition"]}
    if metriques["minerals"]:
        doc["minerals"] = metriques["minerals"]
    if metriques["vitamins"]:
        doc["vitamins"] = metriques["vitamins"]
    if ingredients:
        doc["ingredients"] = ingredients
    if allergenes:
        doc["allergens"] = allergenes
    if additifs:
        doc["additives"] = additifs
    if metriques["other_information"]:
        doc["other_information"] = metriques["other_information"]
    doc["raw_ocr_text"] = texte_ocr.strip()
    return doc
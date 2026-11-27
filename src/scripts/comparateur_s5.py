import difflib

# =====================================================================
# PARTIE 1 : F5 - DÉTECTION D'ÉCARTS (OCR vs OPEN FOOD FACTS)
# =====================================================================

def comparer_champ(val_ocr, val_off, tolerance=0.05):
    """
    Compare deux valeurs numériques selon le guide S5.
    Statuts possibles : 'identique', 'écart', 'absent', 'incertain'
    tolerance = 0.05 (soit 5% d'écart toléré)
    """
    if val_ocr == "inconnu" or val_off == "inconnu" or val_ocr is None or val_off is None:
        return "absent"  # Donnée manquante d'un côté ou de l'autre
        
    try:
        a, b = float(val_ocr), float(val_off)
    except (TypeError, ValueError):
        return "incertain"  # Pas un nombre valide
        
    if b == 0:
        return "identique" if a == 0 else "écart"
        
    # Calcul du pourcentage de différence
    difference_relative = abs(a - b) / abs(b)
    return "identique" if difference_relative <= tolerance else "écart"

def comparer_texte(texte_ocr, texte_off, seuil=0.8):
    """
    Compare deux textes (ex: liste d'ingrédients) avec difflib.
    Renvoie le pourcentage de ressemblance et le statut.
    """
    if texte_ocr == "inconnu" or texte_off == "inconnu" or not texte_ocr or not texte_off:
        return 0.0, "absent"
        
    ratio = difflib.SequenceMatcher(None, str(texte_ocr).lower(), str(texte_off).lower()).ratio()
    statut = "identique" if ratio >= seuil else "écart"
    return round(ratio, 2), statut

def verifier_conformite_produit(donnees_ocr: dict, donnees_off: dict, tolerance=0.05):
    """
    Génère le rapport complet d'écarts entre la photo et la base de données.
    """
    champs_a_tester = [
        ("energie_kcal", "energie_kcal"),
        ("graisses", "graisses_g"),
        ("sucres", "sucres_g"),
        ("proteines", "proteines_g"),
        ("sel", "sel_g")
    ]
    
    rapport = {}
    for cle_ocr, cle_off in champs_a_tester:
        v_ocr = donnees_ocr.get(cle_ocr, "inconnu")
        v_off = donnees_off.get(cle_off, "inconnu")
        
        statut = comparer_champ(v_ocr, v_off, tolerance)
        rapport[cle_ocr] = {
            "valeur_ocr": v_ocr,
            "valeur_off": v_off,
            "statut": statut
        }
        
    # Comparaison des ingrédients
    ratio, statut_ing = comparer_texte(
        donnees_ocr.get("ingredients", "inconnu"),
        donnees_off.get("ingredients", "inconnu")
    )
    rapport["ingredients"] = {
        "ressemblance": f"{ratio * 100:.0f}%",
        "statut": statut_ing
    }
    
    return rapport

# =====================================================================
# PARTIE 2 : F6 - COMPARAISON PRODUIT A vs PRODUIT B
# =====================================================================

def comparer_produits(prod_a, prod_b, preferences):
    """
    Compare deux produits selon les choix santé de l'utilisateur.
    Exemple de préférences :
    preferences = {
        "sucres_g": (3, "moins"),     # Poids 3, on préfère MOINS de sucre
        "proteines_g": (2, "plus"),   # Poids 2, on préfère PLUS de protéines
        "sel_g": (1, "moins")         # Poids 1, on préfère MOINS de sel
    }
    """
    pts_a = pts_b = 0
    details = []

    for critere, (poids, sens) in preferences.items():
        va = prod_a.get(critere, "inconnu")
        vb = prod_b.get(critere, "inconnu")

        # Règle d'or du cahier des charges : les inconnus ne sont jamais pénalisés
        if va == "inconnu" or vb == "inconnu":
            details.append((critere, "inconnu", "Pas de points attribués"))
            continue

        try:
            va, vb = float(va), float(vb)
        except ValueError:
            details.append((critere, "incertain", "Format invalide"))
            continue

        if va == vb:
            details.append((critere, "égalité", f"{va} vs {vb}"))
            continue

        a_gagne = (va < vb) if sens == "moins" else (va > vb)

        if a_gagne:
            pts_a += poids
            details.append((critere, f"Avantage {prod_a.get('nom', 'A')}", f"{va} vs {vb}"))
        else:
            pts_b += poids
            details.append((critere, f"Avantage {prod_b.get('nom', 'B')}", f"{vb} vs {va}"))

    return pts_a, pts_b, details

# =====================================================================
# DÉMONSTRATION EN DIRECT
# =====================================================================
if __name__ == "__main__":
    from scripts.parser_s4 import parser_etiquette
    from off_api import chercher_produit

    print("=" * 65)
    print("TEST 1 (F5) : DÉTECTION D'ÉCARTS SUR PRINCE DE LU (OCR vs BASE OFF)")
    print("=" * 65)

    # Données lues par ton OCR sur Prince de LU
    texte_prince_ocr = """
    Energie 467 kcal
    Matières grasses 17 g
    dont sucres 32 g
    Protéines 6,3 g
    Sel 0,49 g
    """
    ocr_prince = parser_etiquette(texte_prince_ocr)
    off_prince = chercher_produit("7622210449283")  # Récupéré en cache ou API

    rapport = verifier_conformite_produit(ocr_prince, off_prince)
    for champ, info in rapport.items():
        if champ == "ingredients":
            print(f"👉 {champ:15} | Similitude: {info['ressemblance']} | Statut: {info['statut']}")
        else:
            print(f"👉 {champ:15} | OCR: {str(info['valeur_ocr']):<6} | OFF: {str(info['valeur_off']):<6} | Statut: {info['statut']}")

    print("\n" + "=" * 65)
    print("TEST 2 (F6) : COMPARATEUR SANTÉ ENTRE DEUX PRODUITS")
    print("=" * 65)

    # On récupère Nutella et Prince depuis Open Food Facts
    produit_a = off_prince
    produit_b = chercher_produit("3017620422003")  # Nutella

    # Préférences d'un utilisateur soucieux de sa santé :
    mes_preferences = {
        "sucres_g": (3, "moins"),     # Priorité maximale : moins de sucre
        "proteines_g": (2, "plus"),   # Priorité moyenne : plus de protéines
        "graisses_g": (1, "moins")    # Moins de gras
    }

    score_a, score_b, details = comparer_produits(produit_a, produit_b, mes_preferences)

    print(f"🏆 Produit A : {produit_a['nom']} -> Score : {score_a} points")
    print(f"🏆 Produit B : {produit_b['nom']} -> Score : {score_b} points\n")
    print("Détails des rounds :")
    for critere, vainqueur, valeurs in details:
        print(f"  • {critere:<12} : {vainqueur} ({valeurs})")
        
    gagnant = produit_a['nom'] if score_a > score_b else produit_b['nom']
    print(f"\n👉 Recommandation finale de l'assistant : Choisir **{gagnant}** !")
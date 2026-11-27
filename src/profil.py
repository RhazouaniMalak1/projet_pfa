import unicodedata

def normaliser_texte(texte: str) -> str:
    """Nettoie le texte pour la recherche de mots-clés"""
    t = unicodedata.normalize('NFKD', str(texte)).encode('ASCII', 'ignore').decode('utf-8')
    return t.lower()

# Mots-clés associés aux allergènes majeurs
DICT_ALLERGENES = {
    "gluten": ["ble", "gluten", "orge", "seigle", "avoine", "cereale", "farine"],
    "lait": ["lait", "lactosérum", "lactose", "beurre", "creme", "fromage"],
    "arachide": ["arachide", "cacahuete"],
    "fruits a coque": ["amande", "noisette", "noix", "pistache", "cajou"],
    "soja": ["soja", "lecithine de soja"],
    "oeuf": ["oeuf", "albumine", "jaune d'oeuf"],
    "poisson": ["poisson", "saumon", "thon", "cabillaud"],
}

# Mots-clés interdits selon le régime
REGIMES_INTERDITS = {
    "Végétarien": ["viande", "boeuf", "porc", "poulet", "volaille", "gelatine", "poisson", "canard"],
    "Végan": ["viande", "boeuf", "porc", "poulet", "gelatine", "poisson", "lait", "oeuf", "miel", "fromage", "beurre"],
}

def verifier_compatibilite_profil(produit: dict, profil_utilisateur: dict) -> list:
    """
    Vérifie la compatibilité d'un produit avec le profil de l'utilisateur.
    Respecte scrupuleusement la règle : 'Inconnu n'est pas absent'.
    """
    alertes = []
    
    # 1. Récupération des ingrédients
    ingredients_bruts = produit.get("ingredients") or (produit.get("off") or {}).get("ingredients")
    
    # RÈGLE D'OR : Ingrédients inconnus -> Alerte de sécurité
    if not ingredients_bruts or ingredients_bruts == "inconnu":
        alertes.append({
            "type": "warning",
            "titre": "⚠️ Ingrédients inconnus",
            "message": "Impossible de vérifier les allergènes et le régime. Absence NON garantie."
        })
    else:
        ingredients_propres = normaliser_texte(ingredients_bruts)
        
        # A. Vérification des ALLERGÈNES cochés par l'utilisateur
        for allergene in profil_utilisateur.get("allergenes", []):
            nom_cle = normaliser_texte(allergene)
            mots_surveilles = DICT_ALLERGENES.get(nom_cle, [nom_cle])
            
            trouve = any(mot in ingredients_propres for mot in mots_surveilles)
            if trouve:
                alertes.append({
                    "type": "danger",
                    "titre": f"🚨 ALLERGÈNE DÉTECTÉ : {allergene.upper()}",
                    "message": f"Ce produit contient ou peut contenir du {allergene}."
                })

        # B. Vérification du RÉGIME (Végétarien, Végan...)
        regime = profil_utilisateur.get("regime", "Aucun")
        if regime in REGIMES_INTERDITS:
            mots_interdits = REGIMES_INTERDITS[regime]
            interdits_trouves = [m for m in mots_interdits if m in ingredients_propres]
            if interdits_trouves:
                alertes.append({
                    "type": "danger",
                    "titre": f"❌ Non compatible avec le régime {regime}",
                    "message": f"Présence détectée de : {', '.join(interdits_trouves)}."
                })

    # C. Vérification des PRIORITÉS SANTÉ (Sucre, Sel, Gras)
    champs = produit.get("champs", {})
    off = produit.get("off", {}) or {}
    
    # Sucres
    sucre_val = champs.get("sucres") if champs.get("sucres") != "inconnu" else off.get("sucres_g")
    if profil_utilisateur.get("peu_de_sucre"):
        if sucre_val == "inconnu" or sucre_val is None:
            alertes.append({
                "type": "warning",
                "titre": "⚠️ Sucre inconnu",
                "message": "Teneur en sucre non renseignée."
            })
        elif float(sucre_val) > 15.0:  # Seuil officiel produit très sucré (>15g/100g)
            alertes.append({
                "type": "warning",
                "titre": "🍭 Teneur élevée en sucres",
                "message": f"Ce produit contient {sucre_val}g de sucre pour 100g (votre objectif : peu de sucre)."
            })

    # Sel
    sel_val = champs.get("sel") if champs.get("sel") != "inconnu" else off.get("sel_g")
    if profil_utilisateur.get("peu_de_sel"):
        if sel_val == "inconnu" or sel_val is None:
            alertes.append({
                "type": "warning",
                "titre": "⚠️ Sel inconnu",
                "message": "Teneur en sel non renseignée."
            })
        elif float(sel_val) > 1.0:  # Seuil produit très salé (>1g/100g)
            alertes.append({
                "type": "warning",
                "titre": "🧂 Teneur élevée en sel",
                "message": f"Ce produit contient {sel_val}g de sel pour 100g (votre objectif : peu de sel)."
            })

    # Si aucune alerte n'a été levée
    if not alertes:
        alertes.append({
            "type": "success",
            "titre": "✅ Produit compatible avec votre profil",
            "message": "Aucun allergène surveillé détecté et conforme à vos priorités."
        })
        
    return alertes
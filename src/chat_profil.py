import unicodedata


def extraire_profil_depuis_message(message_utilisateur: str, profil_actuel: dict) -> tuple[dict, str]:
    """
    NLP : Analyse le message en langage naturel de l'utilisateur
    pour extraire ses allergies, régimes et priorités.
    """
    msg = unicodedata.normalize("NFKD", message_utilisateur).encode("ASCII", "ignore").decode("utf-8").lower()

    nouveau_profil = profil_actuel.copy()
    nouveau_profil["allergenes"] = list(profil_actuel.get("allergenes", []))
    changement = []

    mots_allergenes = {
        "gluten": ["gluten", "ble", "farine"],
        "lait": ["lait", "lactose", "fromage", "produits laitiers"],
        "arachide": ["arachide", "cacahuete"],
        "soja": ["soja"],
        "oeuf": ["oeuf", "oeufs"],
        "fruits a coque": ["noix", "noisette", "amande"]
    }
    for nom_all, variantes in mots_allergenes.items():
        if any(v in msg for v in variantes):
            allergene = nom_all.capitalize()
            if allergene not in nouveau_profil["allergenes"]:
                nouveau_profil["allergenes"].append(allergene)
                changement.append(f"allergie au {nom_all}")

    if any(m in msg for m in ["vegetarien", "sans viande", "pas de viande", "vege"]):
        nouveau_profil["regime"] = "Végétarien"
        changement.append("régime végétarien")
    elif any(m in msg for m in ["vegan", "vegetalien"]):
        nouveau_profil["regime"] = "Végan"
        changement.append("régime végan")

    if any(m in msg for m in ["sucre", "pas de sucre", "peu de sucre", "diabete", "sans sucre"]):
        nouveau_profil["peu_de_sucre"] = True
        changement.append("limiter le sucre")

    if any(m in msg for m in ["sel", "pas de sel", "peu de sel", "hypertension"]):
        nouveau_profil["peu_de_sel"] = True
        changement.append("limiter le sel")

    if any(m in msg for m in ["gras", "graisse", "cholesterol", "leger"]):
        nouveau_profil["peu_de_gras"] = True
        changement.append("limiter les graisses")

    if changement:
        reponse_assistant = f"C'est bien note ! J'ai mis a jour vos preferences : **{', '.join(changement)}**. Vous pouvez maintenant scanner vos produits en toute securite."
    else:
        reponse_assistant = "Je n'ai pas bien detecte de regime ou d'allergie. Vous pouvez me dire par exemple : *'Je suis allergique au gluten et je cherche des produits sans sucre'*."

    return nouveau_profil, reponse_assistant

import re


def detecter_additifs(texte_ingredients: str) -> list:
    """
    Regex spécialisée pour repérer les codes d'additifs européens :
    Format : E suivi d'un espace/tiret facultatif et de 3 à 4 chiffres (ex: E322, E-330, e500a)
    """
    if not texte_ingredients or texte_ingredients == "inconnu":
        return []

    motif = r"\b[eE][-\s]?([1-9]\d{2,3}[a-z]?)\b"
    trouvailles = re.findall(motif, str(texte_ingredients))

    # Nettoyer et normaliser en majuscules (ex: 'E322') sans doublons
    additifs_uniques = list(set([f"E{code.upper()}" for code in trouvailles]))
    return sorted(additifs_uniques)

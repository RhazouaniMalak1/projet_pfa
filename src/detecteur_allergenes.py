"""
src/detecteur_allergenes.py - Détection experte des allergènes cachés et des traces.
"""

import re


ALLERGENES_CACHES = {
    "Lait": [
        "lait", "lactose", "caséine", "caseine", "caséinate", "caseinate",
        "lactosérum", "lactoserum", "petit-lait", "beurre", "crème", "creme",
        "lactalbumine", "fromage", "yaourt", "babeurre", "ghee",
    ],
    "Gluten": [
        "gluten", "blé", "ble", "froment", "seigle", "orge", "avoine",
        "épeautre", "epeautre", "kamut", "malt", "chapelure", "semoule de blé",
        "amidon modifié de blé", "triticale",
    ],
    "Soja": [
        "soja", "soya", "lécithine de soja", "lecitine de soja", "tofu",
        "edamame", "miso", "protéine de soja", "shoyu", "tamari",
    ],
    "Oeuf": [
        "oeuf", "œuf", "albumine", "ovalbumine", "lysozyme", "e1105",
        "lécithine d'oeuf", "jaune d'oeuf", "blanc d'oeuf", "globuline",
    ],
    "Arachide": [
        "arachide", "cacahuète", "cacahuete", "huile d'arachide", "beurre de cacahuète",
    ],
    "Fruits à coque": [
        "amande", "noisette", "noix", "cajou", "pécan", "pecan", "macadamia",
        "pistache", "pignon", "praliné",
    ],
}


def analyser_allergenes_avances(texte_complet: str, allergenes_utilisateur: list[str]) -> dict:
    texte = str(texte_complet or "").lower()
    alertes_directes = []
    alertes_traces = []

    pattern_traces = (
        r"(?:peut\s+contenir|traces?\s+(?:éventuelles?\s+)?d[e\']|"
        r"fabriqu[ée]\s+dans\s+un\s+atelier)\s*[:\.]?\s*([^.\n]+)"
    )
    matches_traces = re.findall(pattern_traces, texte)
    texte_zone_traces = " ".join(matches_traces)

    for allergene in allergenes_utilisateur or []:
        termes = ALLERGENES_CACHES.get(allergene, [allergene.lower()])

        trouve_trace = False
        for terme in termes:
            if terme in texte_zone_traces:
                alertes_traces.append(
                    f"Traces possibles de **{allergene}** (mentionné : *{terme}*)"
                )
                trouve_trace = True
                break

        if not trouve_trace:
            for terme in termes:
                if terme in texte and terme not in texte_zone_traces:
                    alertes_directes.append(
                        f"Présence confirmée de **{allergene}** "
                        f"(détecté via l'ingrédient : *{terme}*)"
                    )
                    break

    return {
        "directs": alertes_directes,
        "traces": alertes_traces,
        "bloquant": len(alertes_directes) > 0,
    }

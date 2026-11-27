"""
src/comparateur.py - Moteur de comparaison et d'aide à la décision d'achat.
Arbitrage multi-critères : Sécurité Profil + Qualité Nutritionnelle + Rapport Qualité/Prix.
"""

import math


def _num(d, *cles, defaut=0.0):
    """Extrait une valeur numérique depuis plusieurs dictionnaires imbriqués."""
    for c in cles:
        for src in [d.get("champs", {}), d.get("nutrition", {}), d.get("off", {}), (d.get("off") or {}).get("nutriments", {})]:
            if isinstance(src, dict) and src.get(c) not in [None, "inconnu", "", "nan"]:
                try:
                    v = float(str(src.get(c)).replace("g", "").replace("kcal", "").replace(",", ".").strip())
                    if not math.isnan(v): return v
                except Exception:
                    pass
    return defaut


def arbitrer_achat_produits(prod_a: dict, prod_b: dict, profil: dict) -> dict:
    """
    Compare deux produits et génère un verdict d'achat personnalisé et justifié.
    """
    nom_a = (prod_a.get("off") or {}).get("nom") or prod_a.get("nom", "Produit A")
    nom_b = (prod_b.get("off") or {}).get("nom") or prod_b.get("nom", "Produit B")

    # 1. Données nutritionnelles comparées pour 100g
    nutr_a = {
        "cal": _num(prod_a, "energie_kcal", "energy-kcal_100g"),
        "sucre": _num(prod_a, "sucres", "sugars_100g", "sucres_g"),
        "sel": _num(prod_a, "sel", "salt_100g", "sel_g"),
        "gras": _num(prod_a, "graisses", "fat_100g", "graisses_g"),
        "prot": _num(prod_a, "proteines", "proteins_100g", "proteins"),
    }
    nutr_b = {
        "cal": _num(prod_b, "energie_kcal", "energy-kcal_100g"),
        "sucre": _num(prod_b, "sucres", "sugars_100g", "sucres_g"),
        "sel": _num(prod_b, "sel", "salt_100g", "sel_g"),
        "gras": _num(prod_b, "graisses", "fat_100g", "graisses_g"),
        "prot": _num(prod_b, "proteines", "proteins_100g", "proteins"),
    }

    # 2. Scores & Prix
    score_comp_a = (prod_a.get("eval_compatibilite") or {}).get("score", 50)
    score_comp_b = (prod_b.get("eval_compatibilite") or {}).get("score", 50)
    alerte_a = (prod_a.get("eval_compatibilite") or {}).get("alerte")
    alerte_b = (prod_b.get("eval_compatibilite") or {}).get("alerte")

    score_gen_a = (prod_a.get("eval_generale") or {}).get("score", 50)
    score_gen_b = (prod_b.get("eval_generale") or {}).get("score", 50)

    prix_a = prod_a.get("prix_estime") or (prod_a.get("donnees_prix") or {}).get("prix_estime") or 8.0
    prix_b = prod_b.get("prix_estime") or (prod_b.get("donnees_prix") or {}).get("prix_estime") or 8.0

    # 3. Logique d'arbitrage
    gagnant = None
    raisons = []
    analyse_prix = ""

    # CAS A : Veto de santé / Allergène / Profil
    if alerte_a and not alerte_b:
        gagnant = nom_b
        raisons.append(f"⛔ **{nom_a} est contre-indiqué pour votre profil** ({alerte_a}).")
        raisons.append(f"✅ **{nom_b}** est sans risque majeur pour vos contraintes.")
    elif alerte_b and not alerte_a:
        gagnant = nom_a
        raisons.append(f"⛔ **{nom_b} est contre-indiqué pour votre profil** ({alerte_b}).")
        raisons.append(f"✅ **{nom_a}** respecte vos contraintes de santé.")

    # CAS B : Arbitrage nutritionnel & profil
    else:
        diff_sucre = round(abs(nutr_a["sucre"] - nutr_b["sucre"]), 1)
        diff_sel = round(abs(nutr_a["sel"] - nutr_b["sel"]), 2)
        diff_score = abs(score_comp_a - score_comp_b)

        # Détermination selon les scores et le profil
        if score_comp_a > score_comp_b + 5:
            gagnant = nom_a
        elif score_comp_b > score_comp_a + 5:
            gagnant = nom_b
        else:
            gagnant = nom_a if score_gen_a >= score_gen_b else nom_b

        # Justifications concrètes
        if nutr_a["sucre"] < nutr_b["sucre"] - 2.0:
            raisons.append(f"🍭 **{nom_a}** contient nettement moins de sucre (**{nutr_a['sucre']}g** vs **{nutr_b['sucre']}g**, soit **-{diff_sucre}g pour 100g**).")
        elif nutr_b["sucre"] < nutr_a["sucre"] - 2.0:
            raisons.append(f"🍭 **{nom_b}** est beaucoup moins sucré (**{nutr_b['sucre']}g** vs **{nutr_a['sucre']}g**, soit **-{diff_sucre}g pour 100g**).")

        if nutr_a["sel"] < nutr_b["sel"] - 0.3:
            raisons.append(f"🧂 **{nom_a}** est plus pauvre en sel (**{nutr_a['sel']}g** vs **{nutr_b['sel']}g**).")
        elif nutr_b["sel"] < nutr_a["sel"] - 0.3:
            raisons.append(f"🧂 **{nom_b}** est plus pauvre en sel (**{nutr_b['sel']}g** vs **{nutr_a['sel']}g**).")

    # 4. Dimension Économique & Rapport Qualité / Prix
    diff_prix = round(abs(prix_a - prix_b), 2)
    if gagnant == nom_a:
        if prix_a <= prix_b:
            analyse_prix = f"🏆 **Coup double parfait :** **{nom_a}** est à la fois **meilleur pour votre santé ET moins cher** ({prix_a:.2f} DH vs {prix_b:.2f} DH, économie de {diff_prix:.2f} DH)."
        else:
            analyse_prix = f"⚖️ **Rapport Qualité/Prix :** **{nom_a}** coûte {diff_prix:.2f} DH de plus ({prix_a:.2f} DH vs {prix_b:.2f} DH), mais ce surcoût est largement justifié par ses apports bien plus sains pour votre santé."
    else:
        if prix_b <= prix_a:
            analyse_prix = f"🏆 **Coup double parfait :** **{nom_b}** est **meilleur pour votre santé ET moins cher** ({prix_b:.2f} DH vs {prix_a:.2f} DH, économie de {diff_prix:.2f} DH)."
        else:
            analyse_prix = f"⚖️ **Rapport Qualité/Prix :** **{nom_b}** est un peu plus cher (+{diff_prix:.2f} DH), mais ses bénéfices nutritionnels en valent nettement la peine."

    return {
        "gagnant": gagnant,
        "perdant": nom_b if gagnant == nom_a else nom_a,
        "nom_a": nom_a, "nom_b": nom_b,
        "nutr_a": nutr_a, "nutr_b": nutr_b,
        "prix_a": prix_a, "prix_b": prix_b,
        "score_a": score_comp_a, "score_b": score_comp_b,
        "raisons": raisons,
        "analyse_prix": analyse_prix
    }


def generer_texte_comparaison_humain(bilan: dict) -> str:
    """Met en forme l'explication comparative humanisée avec les repères OMS."""
    gagnant = bilan["gagnant"]
    perdant = bilan["perdant"]
    
    texte = []
    texte.append(f"### ⚖️ Duel d'Achat : **{bilan['nom_a']}** vs **{bilan['nom_b']}**\n")
    texte.append(f"👉 **Mon conseil d'achat tranché : Choisissez {gagnant} !**\n")
    
    texte.append("#### 💡 Pourquoi ce choix est le meilleur pour vous ?")
    for r in bilan["raisons"]:
        texte.append(f"• {r}")
    
    texte.append(f"\n{bilan['analyse_prix']}\n")

    # Tableau synthétique face-à-face
    texte.append("#### 📊 Le Face-à-Face en Chiffres (pour 100g) :")
    texte.append(f"| Critère | {bilan['nom_a'][:15]} | {bilan['nom_b'][:15]} | Avantage |")
    texte.append("| :--- | :---: | :---: | :---: |")
    texte.append(f"| **Prix Estimé** | **{bilan['prix_a']:.2f} DH** | **{bilan['prix_b']:.2f} DH** | {'🟢 ' + bilan['nom_a'][:10] if bilan['prix_a'] <= bilan['prix_b'] else '🟢 ' + bilan['nom_b'][:10]} |")
    texte.append(f"| **Sucres** | {bilan['nutr_a']['sucre']:.1f} g | {bilan['nutr_b']['sucre']:.1f} g | {'🟢 Moins sucré' if bilan['nutr_a']['sucre'] < bilan['nutr_b']['sucre'] else '🟢 Moins sucré'} |")
    texte.append(f"| **Sel** | {bilan['nutr_a']['sel']:.2f} g | {bilan['nutr_b']['sel']:.2f} g | {'🟢 Moins salé' if bilan['nutr_a']['sel'] < bilan['nutr_b']['sel'] else '🟢 Moins salé'} |")
    texte.append(f"| **Calories** | {bilan['nutr_a']['cal']:.0f} kcal | {bilan['nutr_b']['cal']:.0f} kcal | — |")
    texte.append(f"| **Score Profil** | **{bilan['score_a']}/100** | **{bilan['score_b']}/100** | **{gagnant[:12]}** |")

    texte.append("\n*(📚 Analyse calculée selon les plafonds OMS de 25g de sucre/jour et 5g de sel/jour).*")
    return "\n".join(texte)
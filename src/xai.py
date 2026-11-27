"""
src/xai.py - Module d'Explicabilité de l'IA (XAI - Explainable AI).
Permet d'expliquer les prédictions du Random Forest : probabilités et contributions des features.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def expliquer_prediction_famille(modele, df_features: pd.DataFrame) -> dict:
    """
    Décompose la prédiction du Random Forest pour un aliment donné :
    1. Calcule la distribution des probabilités sur les classes candidates.
    2. Mesure l'impact relatif (contribution) de chaque nutriment sur la décision.
    """
    if modele is None:
        return {"disponible": False}

    # Remplacement sécurisé des NaN par 0 pour le modèle
    df_clean = df_features.fillna(0.0)

    try:
        # 1. Classe prédite et distribution des probabilités
        classes = modele.classes_
        probas = modele.predict_proba(df_clean)[0]

        # Top 4 des classes les plus probables
        top_indices = np.argsort(probas)[::-1][:4]
        top_classes = [(classes[i], probas[i] * 100) for i in top_indices if probas[i] > 0.01]

        classe_gagnante = top_classes[0][0]
        confiance_gagnante = top_classes[0][1]

        # 2. Contribution locale des features (Poids relatif de chaque nutriment)
        # On extrait l'estimateur de base (Random Forest) si pipeline
        rf = modele.steps[-1][1] if hasattr(modele, "steps") else modele

        # Calcul de l'impact relatif : valeur réelle * importance globale de la feature
        importances_globales = getattr(rf, "feature_importances_", np.ones(df_clean.shape[1]))
        valeurs = df_clean.iloc[0].values

        # Normalisation pour obtenir des pourcentages de contribution locale
        poids_bruts = np.abs(valeurs * importances_globales)
        somme_poids = np.sum(poids_bruts)
        if somme_poids > 0:
            contributions = (poids_bruts / somme_poids) * 100
        else:
            contributions = np.ones(len(valeurs)) * 20.0

        noms_lisibles = {
            "energy_kcal": "⚡ Calories",
            "fat_100g": "🧈 Graisses",
            "sugars_100g": "🍭 Sucres",
            "proteins_100g": "🥩 Protéines",
            "salt_100g": "🧂 Sel"
        }
        features_nom = [noms_lisibles.get(c, c) for c in df_clean.columns]

        # Nutriment qui a eu le plus gros impact
        idx_max = np.argmax(contributions)
        facteur_cle = features_nom[idx_max]
        val_cle = valeurs[idx_max]

        # Phrase de synthèse humaine
        phrase_xai = (
            f"L'IA a classé ce produit en **{classe_gagnante}** avec un niveau de confiance de **{confiance_gagnante:.1f}%**. "
            f"Cette décision a été déterminée en priorité par **{facteur_cle} ({val_cle:.1f})**, "
            f"pesant pour **{contributions[idx_max]:.1f}%** dans le choix de l'algorithme."
        )

        # 3. Graphique Plotly : Probabilités des catégories
        noms_top = [c[0] for c in top_classes][::-1]
        scores_top = [c[1] for c in top_classes][::-1]

        fig_proba = go.Figure(go.Bar(
            x=scores_top,
            y=noms_top,
            orientation='h',
            marker=dict(
                color=scores_top,
                colorscale='Tealgrn',
                showscale=False
            ),
            text=[f"{s:.1f}%" for s in scores_top],
            textposition='inside'
        ))
        fig_proba.update_layout(
            title="🎯 Distribution de Confiance de l'IA (Top Catégories)",
            xaxis_title="Probabilité (%)",
            height=240,
            margin=dict(l=10, r=10, t=35, b=10)
        )

        # 4. Graphique Plotly : Poids des nutriments dans la décision
        fig_contrib = go.Figure(go.Bar(
            x=features_nom,
            y=contributions,
            marker_color=['#16a085' if i == idx_max else '#85929e' for i in range(len(contributions))],
            text=[f"{c:.0f}%" for c in contributions],
            textposition='auto'
        ))
        fig_contrib.update_layout(
            title=f"🔬 Poids des Nutriments dans la Classification",
            yaxis_title="Influence relative (%)",
            height=240,
            margin=dict(l=10, r=10, t=35, b=10)
        )

        return {
            "disponible": True,
            "classe": classe_gagnante,
            "confiance": confiance_gagnante,
            "facteur_cle": facteur_cle,
            "phrase_xai": phrase_xai,
            "fig_proba": fig_proba,
            "fig_contrib": fig_contrib
        }

    except Exception as e:
        return {"disponible": False, "erreur": str(e)}
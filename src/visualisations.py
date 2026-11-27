"""
src/visualisations.py - Visualisations interactives et accessibles.
"""

import plotly.graph_objects as go
import pandas as pd

def creer_donut_score(score: int, titre: str, couleur: str | None = None):
    """Génère un donut chart épuré avec score centré."""
    if couleur is None:
        if score is None:
            couleur = "#566573"
        elif score >= 80:
            couleur = "#27AE60"
        elif score >= 60:
            couleur = "#F1C40F"
        elif score >= 40:
            couleur = "#E67E22"
        else:
            couleur = "#E74C3C"
    if score is None:
        valeurs = [100]
        couleurs = ["#566573"]
        texte_centre = "N/A"
    else:
        valeurs = [score, 100 - score]
        couleurs = [couleur, "#2C3E50"]
        texte_centre = f"{score}%"

    fig = go.Figure(data=[go.Pie(
        values=valeurs,
        hole=0.75,
        marker_colors=couleurs,
        textinfo='none',
        hoverinfo='none',
        sort=False
    )])

    fig.update_layout(
        title={
            'text': f"<b>{titre}</b>",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 14, 'color': '#FAFAFA'}
        },
        annotations=[{
            'text': f"<b>{texte_centre}</b>",
            'x': 0.5, 'y': 0.5,
            'font_size': 26,
            'font_color': '#FAFAFA',
            'showarrow': False
        }],
        showlegend=False,
        margin=dict(t=30, b=10, l=10, r=10),
        height=180,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    return fig


def creer_barchart_comparatif(produits: list[dict]):
    """Compare graphiquement les macronutriments de 2 ou 3 produits."""
    categories = ['Sucres', 'Graisses', 'Protéines', 'Sel (x10)']
    fig = go.Figure()

    for p in produits:
        nom = p.get('nom', 'Inconnu')[:18]
        # Multiplicateur x10 sur le sel pour lisibilité sur la même échelle
        sel_val = (p.get('sel') or 0.0) * 10.0
        valeurs = [
            p.get('sucres') or 0.0,
            p.get('graisses') or 0.0,
            p.get('proteines') or 0.0,
            sel_val
        ]
        fig.add_trace(go.Bar(
            name=nom,
            x=categories,
            y=valeurs,
            text=[f"{v:.1f}g" for v in valeurs],
            textposition='auto'
        ))

    fig.update_layout(
        barmode='group',
        title="<b>Comparatif nutritionnel (g pour 100g)</b>",
        height=320,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#FAFAFA'),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig
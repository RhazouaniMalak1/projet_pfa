"""
src/export_pdf.py - Génération de rapport PDF téléchargeable via fpdf2.
"""

import io

from fpdf import FPDF


def _latin1(text):
    replacements = {
        "\u0153": "oe", "\u0152": "Oe", "\u2019": "'", "\u2013": "-",
        "\u2014": "-", "\u2026": "...", "\u20ac": "EUR",
    }
    for source, target in replacements.items():
        text = str(text).replace(source, target)
    return text.encode("latin-1", "replace").decode("latin-1")


class RapportNutritionnelPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(46, 117, 89)
        self.cell(0, 10, "NutriScan AI - Rapport d'Analyse Nutritionnelle", ln=True, align="C")
        self.set_font("Helvetica", "I", 9)
        self.set_text_color(128, 128, 128)
        self.cell(0, 5, "Document genere automatiquement a des fins informatives", ln=True, align="C")
        self.ln(8)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(
            0,
            10,
            "Information indicative selon donnees disponibles - Ne constitue pas un avis medical.",
            align="C",
        )


def generer_pdf_produit(produit: dict, profil: dict) -> bytes:
    pdf = RapportNutritionnelPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    nom = (produit.get("off") or {}).get("nom") or produit.get("nom", "Produit inconnu")
    code = produit.get("code_barres") or (produit.get("off") or {}).get("code_barres") or "Non renseigne"

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 8, _latin1(f"Produit analyse : {nom}"), ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _latin1(f"Code EAN : {code}"), ln=True)
    pdf.ln(4)

    score_sante = produit.get("eval_generale", {}).get("score", "N/A")
    score_profil = produit.get("eval_compatibilite", {}).get("score", "N/A")

    pdf.set_fill_color(240, 243, 244)
    pdf.rect(10, pdf.get_y(), 190, 18, "F")
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(95, 9, f"Score Sante Global : {score_sante}/100", align="C")
    pdf.cell(95, 9, f"Adequation Profil : {score_profil}/100", ln=True, align="C")
    pdf.ln(12)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Valeurs nutritionnelles pour 100g :", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(220, 230, 242)
    pdf.cell(90, 7, "Nutriment", border=1, fill=True)
    pdf.cell(100, 7, "Quantite", border=1, fill=True, ln=True)

    pdf.set_font("Helvetica", "", 9)
    champs = produit.get("champs") or {}
    off_data = produit.get("off") or {}
    nutriments = [
        ("Energie", f"{champs.get('energie_kcal') if champs.get('energie_kcal') not in (None, 'inconnu') else off_data.get('energie_kcal', 'N/A')} kcal"),
        ("Matieres grasses", f"{champs.get('graisses') if champs.get('graisses') not in (None, 'inconnu') else off_data.get('graisses_g', 'N/A')} g"),
        ("Sucres", f"{champs.get('sucres') if champs.get('sucres') not in (None, 'inconnu') else off_data.get('sucres_g', 'N/A')} g"),
        ("Proteines", f"{champs.get('proteines') if champs.get('proteines') not in (None, 'inconnu') else off_data.get('proteines_g', 'N/A')} g"),
        ("Sel", f"{champs.get('sel') if champs.get('sel') not in (None, 'inconnu') else off_data.get('sel_g', 'N/A')} g"),
    ]
    for nom_n, val_n in nutriments:
        pdf.cell(90, 6, nom_n, border=1)
        pdf.cell(100, 6, _latin1(val_n), border=1, ln=True)

    pdf.ln(6)

    alts = produit.get("alternatives", [])
    if alts:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Alternatives saines recommandees dans la meme categorie :", ln=True)
        pdf.set_font("Helvetica", "", 9)
        for alternative in alts:
            pdf.cell(
                0,
                6,
                _latin1(
                    f"- {alternative['nom']} (Nutri-Score: {alternative['nutriscore']} | "
                    f"Score: {alternative['score_general']}/100)"
                ),
                ln=True,
            )

    buffer = io.BytesIO()
    pdf.output(buffer)
    return buffer.getvalue()

import os
import cv2
import unicodedata
import pandas as pd
from paddleocr import PaddleOCR

print("⏳ Chargement du modèle...")
ocr = PaddleOCR(use_textline_orientation=True, lang='fr', enable_mkldnn=False)

def sans_accent(texte):
    """Transforme 'Énergie' en 'energie' pour comparer équitablement"""
    texte = unicodedata.normalize('NFKD', texte).encode('ASCII', 'ignore').decode('utf-8')
    return texte.lower()

def pretraiter(chemin):
    img = cv2.imread(chemin)
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    agrandi = cv2.resize(gris, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    temp_path = "data/images_test/temp.jpg"
    cv2.imwrite(temp_path, agrandi)
    return temp_path

def lire_image(chemin, avec_pretraite=False):
    """
    Computer Vision avancée : Reconstruit les lignes des tableaux
    en alignant les mots qui ont la même coordonnée Y.
    """
    img_target = pretraiter(chemin) if avec_pretraite else chemin
    resultats = ocr.predict(img_target)

    boites_detectees = []
    if resultats:
        for res in resultats:
            if hasattr(res, "get"):
                textes = res.get("rec_texts", []) or []
                polys = res.get("dt_polys", []) or []
                for t, poly in zip(textes, polys):
                    y_c = sum(pt[1] for pt in poly) / 4.0 if len(poly) == 4 else 0
                    x_c = sum(pt[0] for pt in poly) / 4.0 if len(poly) == 4 else 0
                    boites_detectees.append({"texte": str(t), "x": x_c, "y": y_c})
            elif hasattr(res, "__iter__"):
                for box_data in res:
                    if isinstance(box_data, (list, tuple)) and len(box_data) >= 2:
                        poly, text_score = box_data[0], box_data[1]
                        texte = text_score[0] if isinstance(text_score, (list, tuple)) else str(text_score)
                        y_c = sum(pt[1] for pt in poly) / 4.0 if len(poly) == 4 else 0
                        x_c = sum(pt[0] for pt in poly) / 4.0 if len(poly) == 4 else 0
                        boites_detectees.append({"texte": str(texte), "x": x_c, "y": y_c})

    if not boites_detectees:
        return []

    # 1. Trier tous les mots du haut vers le bas
    boites_detectees.sort(key=lambda item: item["y"])

    # 2. Regrouper les mots qui ont la même hauteur Y (+/- 18 pixels d'écart)
    lignes_regroupees = []
    for item in boites_detectees:
        ajoute = False
        for ligne in lignes_regroupees:
            if abs(item["y"] - ligne["y_moyen"]) < 20:
                ligne["mots"].append(item)
                ligne["y_moyen"] = sum(m["y"] for m in ligne["mots"]) / len(ligne["mots"])
                ajoute = True
                break
        if not ajoute:
            lignes_regroupees.append({"y_moyen": item["y"], "mots": [item]})

    # 3. Sur chaque ligne, ordonner les mots de gauche à droite (par X)
    texte_lignes_final = []
    for ligne in lignes_regroupees:
        ligne["mots"].sort(key=lambda m: m["x"])
        texte_lignes_final.append(" ".join(m["texte"] for m in ligne["mots"]))

    return texte_lignes_final

if __name__ == "__main__":
    # Évaluation sur Prince de LU et les autres
    annotations = pd.read_csv("data/annotations.csv")
    bilan = []
    attendus = {
        "energie", "energy",
        "matieres", "grasses", "fat",
        "sucres", "sugars",
        "proteines", "protein",
        "sel", "salt"
    }
    for _, row in annotations.iterrows():
        nom = row["nom_image"]
        chemin = os.path.join("data/images_test", nom)

        if os.path.exists(chemin):
            lignes_brutes = lire_image(chemin, avec_pretraite=False)
            lignes_filtrees = lire_image(chemin, avec_pretraite=True)

            # On nettoie les accents
            mots_bruts = set(sans_accent(" ".join(lignes_brutes)).split())
            mots_filtres = set(sans_accent(" ".join(lignes_filtrees)).split())

            score_avant = (len(attendus & mots_bruts) / len(attendus)) * 100
            score_apres = (len(attendus & mots_filtres) / len(attendus)) * 100

            bilan.append({
                "Image": nom,
                "Produit": row["produit"],
                "Score Sans Filtre": f"{score_avant:.1f}%",
                "Score OpenCV": f"{score_apres:.1f}%"
            })

            if nom == "test2.jpg":
                print("\n📝 Ce que l'IA a lu sur Prince de LU :")
                print(" -> " + " | ".join(lignes_filtrees[:8]))

    print("\n" + "="*60)
    print("📊 RÉSULTATS S3 CORRIGÉS :")
    print("="*60)
    df_bilan = pd.DataFrame(bilan)
    print(df_bilan.to_string(index=False))
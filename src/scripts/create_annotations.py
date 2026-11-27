import pandas as pd
import os

# Création du tableau de référence (les vraies valeurs lues sur les paquets)
donnees_reelles = [
    {
        "nom_image": "test1.jpg",
        "produit": "Nutella",
        "code_barres": "3017620422003",
        "sucre_reel": 56.3,
        "sel_reel": 0.11,
        "proteines_reel": 6.3,
        "graisses_reel": 30.9,
        "energie_reel": 539
    },
    {
        "nom_image": "test2.jpg",
        "produit": "Prince de LU",
        "code_barres": "7622210449283",
        "sucre_reel": 32.0,
        "sel_reel": 0.58,
        "proteines_reel": 6.3,
        "graisses_reel": 17.0,
        "energie_reel": 467
    },
    {
        "nom_image": "test3.jpg",
        "produit": "Coca-Cola",
        "code_barres": "5449000000996",
        "sucre_reel": 10.6,
        "sel_reel": 0.0,
        "proteines_reel": 0.0,
        "graisses_reel": 0.0,
        "energie_reel": 42
    }
]

# Sauvegarde en fichier CSV dans le dossier data/
os.makedirs("data", exist_ok=True)
df = pd.DataFrame(donnees_reelles)
df.to_csv("data/annotations.csv", index=False, encoding="utf-8")

print("✅ Fichier data/annotations.csv créé avec succès !")
print(df)
import os
import requests

os.makedirs("data/images_test", exist_ok=True)

# Liste de codes-barres très connus
produits = {
    "test1.jpg": "3017620422003",  # Nutella
    "test2.jpg": "7622210449283",  # Prince de LU
    "test3.jpg": "5449000000996",  # Coca-Cola
}

headers = {"User-Agent": "PFA_Etudiant_ImageDownloader/1.0"}

print("⏳ Recherche des photos actuelles...")

for nom_fichier, barcode in produits.items():
    api_url = f"https://world.openfoodfacts.org/api/v2/product/{barcode}.json"
    
    try:
        rep = requests.get(api_url, headers=headers, timeout=10).json()
        product = rep.get("product", {})
        
        # On cherche l'URL de la photo de nutrition, ou à défaut la photo principale
        image_url = product.get("image_nutrition_url") or product.get("image_url")
        
        if image_url:
            img_data = requests.get(image_url, headers=headers, timeout=10).content
            chemin = os.path.join("data/images_test", nom_fichier)
            with open(chemin, "wb") as f:
                f.write(img_data)
            print(f"✅ {nom_fichier} téléchargé avec succès depuis : {image_url}")
        else:
            print(f"❌ Aucune image trouvée pour le code {barcode}")
            
    except Exception as e:
        print(f"❌ Erreur pour {barcode} : {e}")

print("\nTerminé ! Va voir dans le dossier data/images_test/")
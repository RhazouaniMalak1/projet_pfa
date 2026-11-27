import cv2

def verifier_flou_image(chemin_image: str, seuil: float = 100.0) -> tuple[bool, float]:
    """
    Calcule la variance du Laplacien (OpenCV) :
    - Plus le score est élevé, plus l'image est nette.
    - Si le score < seuil (ex: 100), l'image est floue.
    """
    img = cv2.imread(chemin_image)
    if img is None:
        return True, 0.0
        
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    score_variance = cv2.Laplacian(gris, cv2.CV_64F).var()
    est_floue = score_variance < seuil
    
    return est_floue, round(score_variance, 1)
"""
src/api.py - Backend REST API complet (FastAPI).
Permet de tester toutes les opérations CRUD (POST, GET, PUT, DELETE) 
directement depuis Swagger UI sur http://localhost:8000/docs.
"""

from fastapi import FastAPI, HTTPException, Depends, status
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from sqlalchemy.orm import Session

# Import des modèles et utilitaires de votre base SQLite
from src.database import (
    SessionLocal, 
    Utilisateur, 
    LogScan, 
    hacher_mot_de_passe
)

app = FastAPI(
    title=" NutriScan AI - API Backend",
    description="Console de test OpenAPI / Swagger pour le CRUD complet (Utilisateurs & Produits).",
    version="1.0.0"
)

# Gestion de la session SQLite
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# =====================================================================
# 1. MODÈLES PYDANTIC (Schémas de validation)
# =====================================================================

# --- Schémas Utilisateurs ---
class UtilisateurCreate(BaseModel):
    email: str = Field(..., example="karim@gmail.com")
    mot_de_passe: str = Field(..., min_length=4, example="Pass1234!")
    nom_complet: str = Field(..., example="Karim Tazi")
    role: str = Field(default="USER", pattern="^(USER|ADMIN)$", example="USER")

class UtilisateurUpdate(BaseModel):
    nom_complet: Optional[str] = Field(None, example="Karim Tazi (Modifié)")
    role: Optional[str] = Field(None, pattern="^(USER|ADMIN)$", example="ADMIN")
    actif: Optional[bool] = Field(None, example=True)

class UtilisateurResponse(BaseModel):
    id: int
    email: str
    nom_complet: Optional[str]
    role: str
    actif: bool
    date_creation: Optional[datetime]

    class Config:
        from_attributes = True


# --- Schémas Produits / Scans ---
class ProduitCreate(BaseModel):
    code_barres: str = Field(..., example="6111242100992")
    nom_produit: str = Field(..., example="Perly Nature")
    classe_ia: Optional[str] = Field(default="Produits Laitiers", example="Produits Laitiers")
    confiance_ia: Optional[float] = Field(default=92.5, example=92.5)
    energie_kcal: Optional[float] = Field(default=97.0, example=97.0)
    sucres_g: Optional[float] = Field(default=9.4, example=9.4)
    sel_g: Optional[float] = Field(default=0.1, example=0.1)
    prix_estime_dh: Optional[float] = Field(default=3.5, example=3.5)

class ProduitUpdate(BaseModel):
    nom_produit: Optional[str] = Field(None, example="Perly Nature Nouveau")
    classe_ia: Optional[str] = Field(None, example="Produits Laitiers")
    energie_kcal: Optional[float] = Field(None, example=95.0)
    sucres_g: Optional[float] = Field(None, example=8.5)
    sel_g: Optional[float] = Field(None, example=0.08)
    prix_estime_dh: Optional[float] = Field(None, example=3.70)
    statut_audit: Optional[str] = Field(None, example="VALIDE_HUMAIN")

class ProduitResponse(BaseModel):
    id: int
    code_barres: Optional[str]
    nom_produit: Optional[str]
    classe_ia: Optional[str]
    confiance_ia: Optional[float]
    energie_kcal: Optional[float]
    sucres_g: Optional[float]
    sel_g: Optional[float]
    prix_estime_dh: Optional[float]
    statut_audit: Optional[str]
    timestamp: Optional[datetime]

    class Config:
        from_attributes = True


# =====================================================================
# 2. CRUD UTILISATEURS (Create, Read, Update, Delete)
# =====================================================================

@app.post("/api/users", response_model=UtilisateurResponse, status_code=status.HTTP_201_CREATED, tags=[" Utilisateurs"])
def create_utilisateur(user: UtilisateurCreate, db: Session = Depends(get_db)):
    """[CREATE] Crée un nouvel utilisateur avec mot de passe haché."""
    existant = db.query(Utilisateur).filter(Utilisateur.email == user.email.lower()).first()
    if existant:
        raise HTTPException(status_code=400, detail="Cet email possède déjà un compte.")
    
    nouvel_u = Utilisateur(
        email=user.email.lower(),
        nom_complet=user.nom_complet,
        mot_de_passe_hash=hacher_mot_de_passe(user.mot_de_passe),
        role=user.role,
        actif=True
    )
    db.add(nouvel_u)
    db.commit()
    db.refresh(nouvel_u)
    return nouvel_u


@app.get("/api/users", response_model=List[UtilisateurResponse], tags=["Utilisateurs"])
def read_all_utilisateurs(db: Session = Depends(get_db)):
    """[READ ALL] Récupère la liste de tous les utilisateurs."""
    return db.query(Utilisateur).all()


@app.get("/api/users/{user_id}", response_model=UtilisateurResponse, tags=[" Utilisateurs"])
def read_one_utilisateur(user_id: int, db: Session = Depends(get_db)):
    """[READ ONE] Récupère un utilisateur précis par son ID."""
    u = db.query(Utilisateur).filter(Utilisateur.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    return u


@app.put("/api/users/{user_id}", response_model=UtilisateurResponse, tags=[" Utilisateurs"])
def update_utilisateur(user_id: int, data: UtilisateurUpdate, db: Session = Depends(get_db)):
    """[UPDATE] Modifie le nom, le rôle ou le statut d'un utilisateur."""
    u = db.query(Utilisateur).filter(Utilisateur.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    
    if data.nom_complet is not None:
        u.nom_complet = data.nom_complet
    if data.role is not None:
        u.role = data.role
    if data.actif is not None:
        u.actif = data.actif
        
    db.commit()
    db.refresh(u)
    return u


@app.delete("/api/users/{user_id}", status_code=status.HTTP_200_OK, tags=[" Utilisateurs"])
def delete_utilisateur(user_id: int, db: Session = Depends(get_db)):
    """[DELETE] Supprime définitivement un utilisateur."""
    u = db.query(Utilisateur).filter(Utilisateur.id == user_id).first()
    if not u:
        raise HTTPException(status_code=404, detail="Utilisateur introuvable.")
    
    if u.email == "admin@nutriscan.ai":
        raise HTTPException(status_code=403, detail="Impossible de supprimer le Super Admin.")
        
    db.delete(u)
    db.commit()
    return {"message": f"Utilisateur {user_id} ({u.email}) supprimé avec succès."}


# =====================================================================
# 3. CRUD PRODUITS / SCANS (Create, Read, Update, Delete)
# =====================================================================

@app.post("/api/products", response_model=ProduitResponse, status_code=status.HTTP_201_CREATED, tags=["📦 Produits / Scans"])
def create_produit(prod: ProduitCreate, db: Session = Depends(get_db)):
    """[CREATE] Ajoute manuellement un produit dans la base."""
    nouveau_p = LogScan(
        code_barres=prod.code_barres,
        nom_produit=prod.nom_produit,
        classe_ia=prod.classe_ia,
        confiance_ia=prod.confiance_ia,
        energie_kcal=prod.energie_kcal,
        sucres_g=prod.sucres_g,
        sel_g=prod.sel_g,
        prix_estime_dh=prod.prix_estime_dh,
        statut_audit="CREATION_MANUELLE"
    )
    db.add(nouveau_p)
    db.commit()
    db.refresh(nouveau_p)
    return nouveau_p


@app.get("/api/products", response_model=List[ProduitResponse], tags=["📦 Produits / Scans"])
def read_all_produits(limite: int = 50, db: Session = Depends(get_db)):
    """[READ ALL] Liste les produits enregistrés dans la base SQLite."""
    return db.query(LogScan).order_by(LogScan.id.desc()).limit(limite).all()


@app.get("/api/products/{product_id}", response_model=ProduitResponse, tags=["📦 Produits / Scans"])
def read_one_produit(product_id: int, db: Session = Depends(get_db)):
    """[READ ONE] Récupère un produit par son ID interne."""
    p = db.query(LogScan).filter(LogScan.id == product_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Produit introuvable.")
    return p


@app.put("/api/products/{product_id}", response_model=ProduitResponse, tags=["📦 Produits / Scans"])
def update_produit(product_id: int, data: ProduitUpdate, db: Session = Depends(get_db)):
    """[UPDATE] Met à jour les valeurs d'un produit (nom, classe, nutriments, statut)."""
    p = db.query(LogScan).filter(LogScan.id == product_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Produit introuvable.")

    if data.nom_produit is not None: p.nom_produit = data.nom_produit
    if data.classe_ia is not None: p.classe_ia = data.classe_ia
    if data.energie_kcal is not None: p.energie_kcal = data.energie_kcal
    if data.sucres_g is not None: p.sucres_g = data.sucres_g
    if data.sel_g is not None: p.sel_g = data.sel_g
    if data.prix_estime_dh is not None: p.prix_estime_dh = data.prix_estime_dh
    if data.statut_audit is not None: p.statut_audit = data.statut_audit

    db.commit()
    db.refresh(p)
    return p


@app.delete("/api/products/{product_id}", status_code=status.HTTP_200_OK, tags=["📦 Produits / Scans"])
def delete_produit(product_id: int, db: Session = Depends(get_db)):
    """[DELETE] Supprime un produit de la base."""
    p = db.query(LogScan).filter(LogScan.id == product_id).first()
    if not p:
        raise HTTPException(status_code=404, detail="Produit introuvable.")
    
    db.delete(p)
    db.commit()
    return {"message": f"Produit {product_id} supprimé avec succès."}
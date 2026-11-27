"""
src/database.py - Schéma relationnel SQLite (9 tables), Authentification, RBAC & Audit.
Tables : users, profiles, products, scans, comparisons, favorites, audit_logs, rag_documents, model_versions (+ logs_rag).
"""

import os
import json
import math
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import bcrypt
import pandas as pd

from sqlalchemy import (
    create_engine, Column, Integer, String, Boolean, DateTime, Float,
    Text, ForeignKey, UniqueConstraint, text
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, synonym

DOSSIER_DATA = Path("data")
DOSSIER_DATA.mkdir(exist_ok=True)
DOSSIER_IMAGES_SCANS = DOSSIER_DATA / "scans_images"
DOSSIER_IMAGES_SCANS.mkdir(parents=True, exist_ok=True)

DB_PATH = DOSSIER_DATA / "nutriscan.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DB_PATH}")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_utc_now() -> datetime:
    """Retourne l'heure UTC naive (format homogène pour SQLite)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


PROFIL_PAR_DEFAUT = {
    "allergenes": [],
    "regime": "Aucun",
    "pathologies": [],
    "portion_habituelle": "100g",
    "sans_porc": False,
    "sans_alcool": False,
    "peu_de_sucre": False,
    "peu_de_sel": False,
    "peu_de_gras": False,
    "profils_sante": [],
    "profil_configure": False,
}


# =====================================================================
# 1. MODÈLES RELATIONNELS (9 TABLES + LOGS RAG)
# =====================================================================

class User(Base):
    """Table 1 : Comptes utilisateurs et administrateurs."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(120), unique=True, index=True, nullable=False)
    nom_complet = Column(String(100), nullable=True)
    mot_de_passe_hache = Column(String(255), nullable=False)
    role = Column(String(20), default="USER", nullable=False)  # 'USER' ou 'ADMIN'
    actif = Column(Boolean, default=True, nullable=False)
    date_creation = Column(DateTime, default=get_utc_now)
    derniere_connexion = Column(DateTime, nullable=True)

    # Synonyme de rétrocompatibilité
    mot_de_passe_hash = synonym("mot_de_passe_hache")

    profile = relationship("Profile", back_populates="user", uselist=False, cascade="all, delete-orphan")
    scans = relationship("Scan", back_populates="user", cascade="all, delete-orphan")
    favorites = relationship("Favorite", back_populates="user", cascade="all, delete-orphan")


class Profile(Base):
    """Table 2 : Profil nutritionnel et contraintes de santé (1-to-1 avec users)."""
    __tablename__ = "profiles"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    allergenes = Column(Text, default="[]")            # JSON list
    regime = Column(String(50), default="Aucun")
    pathologies = Column(Text, default="[]")           # JSON list
    portion_habituelle = Column(String(50), default="100g")

    # Indicateurs structurés pour le moteur de scoring
    sans_porc = Column(Boolean, default=False)
    sans_alcool = Column(Boolean, default=False)
    peu_de_sucre = Column(Boolean, default=False)
    peu_de_sel = Column(Boolean, default=False)
    peu_de_gras = Column(Boolean, default=False)
    profil_configure = Column(Boolean, default=False)

    user = relationship("User", back_populates="profile")


class Product(Base):
    """Table 3 : Catalogue produits officiel synchronisé avec openfoodfacts_clean.csv."""
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    code_ean = Column(String(50), unique=True, index=True, nullable=False)
    nom = Column(String(200), nullable=False)
    marque = Column(String(120), nullable=True)
    famille = Column(String(80), nullable=True)
    energie = Column(Float, nullable=True)       # kcal / 100g
    lipides = Column(Float, nullable=True)       # g / 100g
    sucres = Column(Float, nullable=True)        # g / 100g
    proteines = Column(Float, nullable=True)     # g / 100g
    sel = Column(Float, nullable=True)           # g / 100g
    ingredients = Column(Text, nullable=True)
    additifs = Column(Text, nullable=True)
    nutriscore = Column(String(15), nullable=True)
    image_url = Column(Text, nullable=True)

    scans = relationship("Scan", back_populates="product")
    favorites = relationship("Favorite", back_populates="product", cascade="all, delete-orphan")


class Scan(Base):
    """Table 4 : Historique et supervision des scans OCR/Base."""
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    product_id = Column(Integer, ForeignKey("products.id", ondelete="SET NULL"), nullable=True, index=True)

    code_barres = Column(String(50), nullable=True, index=True)
    nom_produit = Column(String(180), nullable=True)
    classe_ia = Column(String(80), nullable=True)
    image_path = Column(Text, nullable=True)
    source = Column(String(20), default="OCR")   # 'OCR' ou 'base'
    confiance = Column(Float, nullable=True)

    energie_kcal = Column(Float, nullable=True)
    sucres_g = Column(Float, nullable=True)
    sel_g = Column(Float, nullable=True)

    prix_min = Column(Float, nullable=True)
    prix_est = Column(Float, nullable=True)
    prix_max = Column(Float, nullable=True)

    valeurs_corrigees = Column(Text, nullable=True)  # JSON dict des corrections admin
    statut_audit = Column(String(30), default="NON_AUDITE")  # NON_AUDITE, OK, ECHEC, FAIBLE_CONFIANCE, CORRIGE
    date = Column(DateTime, default=get_utc_now, index=True)

    # Synonymes de rétrocompatibilité pour admin_supervision.py
    timestamp = synonym("date")
    confiance_ia = synonym("confiance")
    prix_estime_dh = synonym("prix_est")

    user = relationship("User", back_populates="scans")
    product = relationship("Product", back_populates="scans")


class Comparison(Base):
    """Table 5 : Arbitrages comparatifs persistés entre deux scans."""
    __tablename__ = "comparisons"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True)
    scan_a = Column(Integer, ForeignKey("scans.id", ondelete="SET NULL"), nullable=True)
    scan_b = Column(Integer, ForeignKey("scans.id", ondelete="SET NULL"), nullable=True)
    score_a = Column(Float, nullable=True)
    score_b = Column(Float, nullable=True)
    verdict = Column(Text, nullable=False)
    date = Column(DateTime, default=get_utc_now, index=True)


class Favorite(Base):
    """Table 6 : Produits favoris avec note personnelle de l'utilisateur."""
    __tablename__ = "favorites"
    __table_args__ = (UniqueConstraint("user_id", "product_id", name="uq_user_product_fav"),)

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    product_id = Column(Integer, ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True)
    note = Column(Text, default="")
    date_ajout = Column(DateTime, default=get_utc_now)

    user = relationship("User", back_populates="favorites")
    product = relationship("Product", back_populates="favorites")


class AuditLog(Base):
    """Table 7 : Journal d'audit immuable des actions d'administration et d'accès images."""
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    acteur_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    action = Column(String(80), nullable=False, index=True)
    cible = Column(String(150), nullable=False)
    date = Column(DateTime, default=get_utc_now, index=True)
    ip = Column(String(64), default="local-desktop")


class RagDocument(Base):
    """Table 8 : Corpus réglementaire et scientifique utilisé par le moteur RAG."""
    __tablename__ = "rag_documents"

    id = Column(Integer, primary_key=True, index=True)
    source = Column(String(100), nullable=False)
    titre = Column(String(200), nullable=False)
    texte = Column(Text, nullable=False)
    version = Column(String(30), default="1.0")
    actif = Column(Boolean, default=True, nullable=False)


class ModelVersion(Base):
    """Table 9 : Registre des versions de modèles IA en production."""
    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    nom = Column(String(120), nullable=False)
    version = Column(String(40), nullable=False)
    metriques = Column(Text, default="{}")  # JSON dict
    date = Column(DateTime, default=get_utc_now)
    actif = Column(Boolean, default=True, nullable=False)


class LogRAG(Base):
    """Table annexe : Télémétrie des requêtes RAG."""
    __tablename__ = "logs_rag"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=get_utc_now)
    question = Column(Text, nullable=False)
    score_similarite = Column(Float, nullable=True)
    source_trouvee = Column(String(150), nullable=True)
    reponse_succes = Column(Boolean, default=True)


# Alias de rétrocompatibilité
Utilisateur = User
LogScan = Scan


# =====================================================================
# 2. UTILITAIRES INTERNES, SANITY CHECKS & SÉCURITÉ
# =====================================================================

def _valeur_flottante_sure(val, min_val=None, max_val=None):
    if val is None or (isinstance(val, str) and val.strip().lower() in ["", "nan", "none", "inconnu", "n/a"]):
        return None
    try:
        f = float(str(val).replace(",", ".").strip())
        if math.isnan(f) or math.isinf(f):
            return None
        if min_val is not None and f < min_val:
            return None
        if max_val is not None and f > max_val:
            return None
        return f
    except (ValueError, TypeError):
        return None


def _trouver_fichier_data(nom_fichier: str) -> Path | None:
    for d in [Path("data"), Path("src/scripts/data")]:
        p = d / nom_fichier
        if p.exists():
            return p
    return None


def hacher_mot_de_passe(mdp_clair: str) -> str:
    return bcrypt.hashpw(mdp_clair.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verifier_mot_de_passe(mdp_clair: str, mdp_hache: str) -> bool:
    try:
        return bcrypt.checkpw(mdp_clair.encode("utf-8"), mdp_hache.encode("utf-8"))
    except Exception:
        return False


def verifier_est_admin(acteur: dict | User | None):
    """Garde-fou RBAC strict : bloque tout utilisateur non-ADMIN."""
    if not acteur:
        raise PermissionError("Accès refusé : authentification requise.")
    if isinstance(acteur, dict):
        role = acteur.get("role")
        actif = acteur.get("actif", True)
    else:
        role = getattr(acteur, "role", None)
        actif = getattr(acteur, "actif", True)
    if role != "ADMIN" or not actif:
        raise PermissionError("Accès refusé : privilèges administrateur requis.")


def anonymiser_user_id(user_id: int | None) -> str:
    if not user_id:
        return "INVITE"
    digest = hashlib.sha256(f"nutriscan-salt-{user_id}".encode("utf-8")).hexdigest()[:6].upper()
    return f"USR-{digest}"


def _profile_to_dict(prof: Profile | None) -> dict:
    if not prof:
        return PROFIL_PAR_DEFAUT.copy()
    try:
        allergenes = json.loads(prof.allergenes) if prof.allergenes else []
    except Exception:
        allergenes = []
    try:
        pathologies = json.loads(prof.pathologies) if prof.pathologies else []
    except Exception:
        pathologies = []
    return {
        "allergenes": allergenes,
        "regime": prof.regime or "Aucun",
        "pathologies": pathologies,
        "profils_sante": pathologies,  # Alias attendu par app.py
        "portion_habituelle": prof.portion_habituelle or "100g",
        "sans_porc": bool(prof.sans_porc),
        "sans_alcool": bool(prof.sans_alcool),
        "peu_de_sucre": bool(prof.peu_de_sucre),
        "peu_de_sel": bool(prof.peu_de_sel),
        "peu_de_gras": bool(prof.peu_de_gras),
        "profil_configure": bool(prof.profil_configure),
    }


def _dict_to_profile_fields(profil: dict) -> dict:
    pathologies = profil.get("pathologies") or profil.get("profils_sante") or []
    return {
        "allergenes": json.dumps(profil.get("allergenes", []), ensure_ascii=False),
        "regime": str(profil.get("regime", "Aucun")),
        "pathologies": json.dumps(list(dict.fromkeys(pathologies)), ensure_ascii=False),
        "portion_habituelle": str(profil.get("portion_habituelle", "100g")),
        "sans_porc": bool(profil.get("sans_porc", False)),
        "sans_alcool": bool(profil.get("sans_alcool", False)),
        "peu_de_sucre": bool(profil.get("peu_de_sucre", False)),
        "peu_de_sel": bool(profil.get("peu_de_sel", False)),
        "peu_de_gras": bool(profil.get("peu_de_gras", False)),
        "profil_configure": bool(profil.get("profil_configure", False)),
    }


# =====================================================================
# 3. MIGRATION DOUCE, SEEDING INITIAL & INIT DB
# =====================================================================

def _parse_datetime(val) -> datetime:
    """Convertit une date brute SQLite (str ou datetime) en datetime Python."""
    if val is None:
        return get_utc_now()
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    if isinstance(val, str):
        s = val.strip()
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    return datetime.strptime(s, fmt)
                except ValueError:
                    continue
    return get_utc_now()


def _migrer_anciennes_tables(db):
    """Migre les données d'une ancienne base (utilisateurs, logs_scans) vers le nouveau schéma."""
    with engine.connect() as conn:
        tables_existantes = {
            row[0] for row in conn.execute(text("SELECT name FROM sqlite_master WHERE type='table';")).fetchall()
        }

        id_map = {}
        if "utilisateurs" in tables_existantes:
            anciens_u = conn.execute(text(
                "SELECT id, email, nom_complet, mot_de_passe_hash, role, actif, preferences_json, date_creation FROM utilisateurs"
            )).fetchall()
            for row in anciens_u:
                old_id, email, nom, mdp_h, role, actif, prefs_json, d_crea = row
                existant = db.query(User).filter(User.email == email).first()
                if existant:
                    id_map[old_id] = existant.id
                else:
                    u = User(
                        email=email,
                        nom_complet=nom,
                        mot_de_passe_hache=mdp_h,
                        role=role or "USER",
                        actif=bool(actif),
                        date_creation=_parse_datetime(d_crea),
                    )
                    db.add(u)
                    db.flush()
                    id_map[old_id] = u.id
                    prefs = PROFIL_PAR_DEFAUT.copy()
                    if prefs_json:
                        try:
                            prefs.update(json.loads(prefs_json))
                        except Exception:
                            pass
                    db.add(Profile(user_id=u.id, **_dict_to_profile_fields(prefs)))
            db.commit()

        if "logs_scans" in tables_existantes and db.query(Scan).count() == 0:
            anciens_s = conn.execute(text(
                "SELECT user_id, timestamp, code_barres, nom_produit, classe_ia, confiance_ia, "
                "energie_kcal, sucres_g, sel_g, prix_estime_dh, statut_audit FROM logs_scans"
            )).fetchall()
            for row in anciens_s:
                u_id, ts, cb, nom_p, cls_ia, conf, kcal, suc, sel, prix, statut = row
                mapped_uid = id_map.get(u_id) if u_id is not None else None
                db.add(Scan(
                    user_id=mapped_uid,
                    date=_parse_datetime(ts),
                    code_barres=cb,
                    nom_produit=nom_p,
                    classe_ia=cls_ia,
                    source="OCR",
                    confiance=conf,
                    energie_kcal=kcal,
                    sucres_g=suc,
                    sel_g=sel,
                    prix_est=prix,
                    statut_audit=statut or "NON_AUDITE",
                ))
            db.commit()


def _seeder_produits_depuis_csv(db):
    """Importe openfoodfacts_clean.csv dans la table products si elle est vide (aucune imputation)."""
    if db.query(Product).count() > 0:
        return
    p_csv = _trouver_fichier_data("openfoodfacts_clean.csv")
    if not p_csv:
        return

    try:
        df = pd.read_csv(p_csv)
    except Exception:
        return

    def _get(row, *cles, defaut=None):
        for c in cles:
            if c in row and pd.notna(row[c]):
                val = str(row[c]).strip()
                if val and val.lower() not in ["nan", "none"]:
                    return val
        return defaut

    codes_vus = set()
    for _, row in df.iterrows():
        ean = _get(row, "code", "ean", "code_barres")
        if not ean:
            continue
        ean = ean.replace(".0", "").strip()
        if ean in codes_vus:
            continue
        codes_vus.add(ean)

        nom = _get(row, "product_name", "nom", "name", defaut="Produit sans nom")
        marque = _get(row, "brands", "brands_tags", "marque", "brand")
        famille = _get(row, "famille", "categories", "main_category", defaut="Épicerie & Plats")
        ns = _get(row, "nutriscore_grade", "nutriscore")
        if ns:
            ns = ns.upper()

        prod = Product(
            code_ean=ean[:50],
            nom=nom[:200],
            marque=marque[:120] if marque else None,
            famille=famille[:80] if famille else None,
            energie=_valeur_flottante_sure(row.get("energy_kcal", row.get("energy-kcal_100g")), 0.0, 950.0),
            lipides=_valeur_flottante_sure(row.get("fat_100g", row.get("lipides")), 0.0, 100.0),
            sucres=_valeur_flottante_sure(row.get("sugars_100g", row.get("sucres")), 0.0, 100.0),
            proteines=_valeur_flottante_sure(row.get("proteins_100g", row.get("proteines")), 0.0, 100.0),
            sel=_valeur_flottante_sure(row.get("salt_100g", row.get("sel")), 0.0, 100.0),
            ingredients=_get(row, "ingredients_text", "ingredients"),
            additifs=_get(row, "additives_tags", "additifs"),
            nutriscore=ns[:15] if ns else None,
            image_url=_get(row, "image_url", "image_front_url"),
        )
        db.add(prod)
    db.commit()


def _seeder_rag_et_modeles(db):
    """Initialise rag_documents et model_versions si vides."""
    if db.query(RagDocument).count() == 0:
        docs = [
            RagDocument(
                source="OMS",
                titre="Recommandation apports en sucres libres et sodium",
                texte="L'OMS recommande de limiter l'apport en sucres libres à moins de 25 g/jour (environ 6 cuillères à café) et le sel à moins de 5 g/jour chez l'adulte pour prévenir l'hypertension et les maladies métaboliques.",
                version="2024.1",
                actif=True,
            ),
            RagDocument(
                source="ANSES / EFSA",
                titre="Additifs nitrites et nitrates (E249–E252)",
                texte="L'ANSES et l'EFSA confirment le lien entre l'exposition aux nitrites/nitrates ajoutés (E250 notamment) dans les charcuteries et le risque accru de cancer colorectal ; recommandation de réduction d'exposition.",
                version="2023.2",
                actif=True,
            ),
            RagDocument(
                source="Santé Publique France",
                titre="Algorithme Nutri-Score & Classification NOVA",
                texte="Le Nutri-Score évalue la qualité nutritionnelle pour 100g (énergie, sucres, acides gras saturés, sodium vs fibres, protéines, fruits/légumes). NOVA classe le degré de transformation (1 à 4).",
                version="2024.1",
                actif=True,
            ),
            RagDocument(
                source="DGCCRF",
                titre="Règlement INCO sur l'étiquetage et les allergènes",
                texte="Les 14 allergènes majeurs (gluten, lait, œufs, arachides, soja, fruits à coque, poissons, etc.) doivent être mis en évidence dans la liste des ingrédients.",
                version="2024.1",
                actif=True,
            ),
        ]
        db.add_all(docs)
        db.commit()

    if db.query(ModelVersion).count() == 0:
        modeles = [
            ModelVersion(
                nom="PaddleOCR PP-OCRv6",
                version="3.7-cpu",
                metriques=json.dumps({"precision_benchmark_40": 1.00, "latence_moyenne_s": 1.15}),
                actif=True,
            ),
            ModelVersion(
                nom="RandomForest Familles",
                version="S5-v1.0",
                metriques=json.dumps({"accuracy": 0.89, "macro_f1": 0.86, "n_test": 27}),
                actif=True,
            ),
            ModelVersion(
                nom="RandomForest Prix MAD",
                version="S5-v1.0",
                metriques=json.dumps({"mae_dh": 2.24, "n_arbres": 150}),
                actif=True,
            ),
            ModelVersion(
                nom="RAG MiniLM-L12-v2",
                version="S6-v1.0",
                metriques=json.dumps({"seuil_cosinus": 0.35, "anti_hallucination": True}),
                actif=True,
            ),
        ]
        db.add_all(modeles)
        db.commit()


def initialiser_base_et_admin():
    """Crée les 9 tables, migre l'existant, crée l'admin et peuple les référentiels."""
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        _migrer_anciennes_tables(db)

        admin_existant = db.query(User).filter(User.email == "admin@nutriscan.ai").first()
        if not admin_existant:
            admin = User(
                email="admin@nutriscan.ai",
                nom_complet="Responsable de Données",
                mot_de_passe_hache=hacher_mot_de_passe("Admin1234!"),
                role="ADMIN",
                actif=True,
            )
            db.add(admin)
            db.flush()
            db.add(Profile(user_id=admin.id, **_dict_to_profile_fields(PROFIL_PAR_DEFAUT)))
            db.commit()

        _seeder_produits_depuis_csv(db)
        _seeder_rag_et_modeles(db)
    finally:
        db.close()


# =====================================================================
# 4. AUTHENTIFICATION & PROFIL UTILISATEUR
# =====================================================================

def inscrire_utilisateur(email: str, mot_de_passe: str, nom_complet: str) -> tuple[bool, str]:
    if not email or "@" not in email or not mot_de_passe or len(mot_de_passe) < 4:
        return False, "Veuillez fournir un email valide et un mot de passe d'au moins 4 caractères."

    db = SessionLocal()
    try:
        email_norm = email.strip().lower()
        if db.query(User).filter(User.email == email_norm).first():
            return False, "Cet email possède déjà un compte."

        nouvel_u = User(
            email=email_norm,
            nom_complet=(nom_complet or "").strip() or email_norm.split("@")[0].capitalize(),
            mot_de_passe_hache=hacher_mot_de_passe(mot_de_passe),
            role="USER",
            actif=True,
        )
        db.add(nouvel_u)
        db.flush()
        db.add(Profile(user_id=nouvel_u.id, **_dict_to_profile_fields(PROFIL_PAR_DEFAUT)))
        db.commit()
        return True, "Compte créé avec succès !"
    except Exception as e:
        db.rollback()
        return False, f"Erreur lors de l'inscription : {e}"
    finally:
        db.close()


def authentifier_utilisateur(email: str, mdp_clair: str) -> dict | None:
    if not email or not mdp_clair:
        return None
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email.strip().lower()).first()
        if user and user.actif and verifier_mot_de_passe(mdp_clair, user.mot_de_passe_hache):
            user.derniere_connexion = get_utc_now()
            db.commit()
            prof = db.query(Profile).filter(Profile.user_id == user.id).first()
            return {
                "id": user.id,
                "email": user.email,
                "nom": user.nom_complet,
                "role": user.role,
                "actif": user.actif,
                "profil": _profile_to_dict(prof),
            }
        return None
    finally:
        db.close()


def sauvegarder_preferences_utilisateur(user_id: int, profil: dict):
    if not user_id:
        return
    db = SessionLocal()
    try:
        prof = db.query(Profile).filter(Profile.user_id == user_id).first()
        champs = _dict_to_profile_fields(profil)
        if prof:
            for k, v in champs.items():
                setattr(prof, k, v)
        else:
            db.add(Profile(user_id=user_id, **champs))
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Erreur sauvegarde profil: {e}")
    finally:
        db.close()


# =====================================================================
# 5. AUDIT LOGS (JOURNALISATION SÉCURISÉE)
# =====================================================================

def enregistrer_audit(acteur_id: int | None, action: str, cible: str, ip: str = "local-desktop"):
    db = SessionLocal()
    try:
        db.add(AuditLog(
            acteur_id=acteur_id,
            action=str(action)[:80],
            cible=str(cible)[:150],
            ip=str(ip or "local-desktop")[:64],
            date=get_utc_now(),
        ))
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Erreur enregistrer_audit: {e}")
    finally:
        db.close()


def lister_audit_logs(acteur: dict, action: str | None = None, limite: int = 250) -> list[dict]:
    verifier_est_admin(acteur)
    db = SessionLocal()
    try:
        q = db.query(AuditLog).order_by(AuditLog.date.desc())
        if action and action != "Toutes":
            q = q.filter(AuditLog.action == action)
        logs = q.limit(limite).all()

        users_map = {u.id: u.email for u in db.query(User).all()}
        return [
            {
                "id": l.id,
                "date": l.date.strftime("%d/%m/%Y %H:%M:%S") if l.date else "",
                "acteur": users_map.get(l.acteur_id, f"ID:{l.acteur_id}"),
                "action": l.action,
                "cible": l.cible,
                "ip": l.ip,
            }
            for l in logs
        ]
    finally:
        db.close()


# =====================================================================
# 6. SCANS, HISTORIQUE UTILISATEUR, FAVORIS & COMPARAISONS
# =====================================================================

def logger_scan(
    user_id=None,
    code_barres=None,
    nom_produit=None,
    classe_ia=None,
    confiance_ia=None,
    energie_kcal=None,
    sucres_g=None,
    sel_g=None,
    prix_estime_dh=None,
    image_path=None,
    source="OCR",
    prix_min=None,
    prix_max=None,
    valeurs_corrigees=None,
    statut_audit=None,
) -> int | None:
    """Enregistre un scan dans `scans` (lie au produit si l'EAN existe) et retourne son ID."""
    db = SessionLocal()
    try:
        cb_str = str(code_barres).strip() if code_barres else None
        prod_id = None
        if cb_str:
            prod = db.query(Product).filter(Product.code_ean == cb_str).first()
            if prod:
                prod_id = prod.id

        conf = _valeur_flottante_sure(confiance_ia)
        e_val = _valeur_flottante_sure(energie_kcal, 0.0, 950.0)
        s_val = _valeur_flottante_sure(sucres_g, 0.0, 100.0)
        sel_val = _valeur_flottante_sure(sel_g, 0.0, 100.0)

        if not statut_audit:
            if e_val is None and s_val is None and sel_val is None and source == "OCR":
                statut_audit = "ECHEC"
            elif conf is not None and conf < 65.0:
                statut_audit = "FAIBLE_CONFIANCE"
            else:
                statut_audit = "NON_AUDITE"

        scan = Scan(
            user_id=user_id,
            product_id=prod_id,
            code_barres=cb_str,
            nom_produit=str(nom_produit)[:180] if nom_produit else "Produit Inconnu",
            classe_ia=str(classe_ia)[:80] if classe_ia else None,
            image_path=str(image_path) if image_path else None,
            source=source if source in ["OCR", "base"] else "OCR",
            confiance=conf,
            energie_kcal=e_val,
            sucres_g=s_val,
            sel_g=sel_val,
            prix_min=_valeur_flottante_sure(prix_min),
            prix_est=_valeur_flottante_sure(prix_estime_dh),
            prix_max=_valeur_flottante_sure(prix_max),
            valeurs_corrigees=json.dumps(valeurs_corrigees, ensure_ascii=False) if isinstance(valeurs_corrigees, dict) else valeurs_corrigees,
            statut_audit=statut_audit,
            date=get_utc_now(),
        )
        db.add(scan)
        db.commit()
        db.refresh(scan)
        return scan.id
    except Exception as e:
        db.rollback()
        print(f"Erreur logger_scan: {e}")
        return None
    finally:
        db.close()


def recuperer_historique_utilisateur(
    user_id: int,
    limite: int = 50,
    recherche: str | None = None,
    famille: str | None = None,
    date_debut: datetime | None = None,
    date_fin: datetime | None = None,
) -> list[dict]:
    """Récupère et filtre l'historique d'un utilisateur."""
    if not user_id:
        return []
    db = SessionLocal()
    try:
        q = db.query(Scan).filter(Scan.user_id == user_id)
        if famille and famille != "Toutes":
            q = q.filter(Scan.classe_ia == famille)
        if date_debut:
            q = q.filter(Scan.date >= date_debut)
        if date_fin:
            q = q.filter(Scan.date <= date_fin)

        scans = q.order_by(Scan.date.desc()).limit(limite).all()
        if recherche and recherche.strip():
            t = recherche.strip().lower()
            scans = [
                s for s in scans
                if t in (s.nom_produit or "").lower() or t in (s.code_barres or "").lower()
            ]

        return [
            {
                "id": s.id,
                "product_id": s.product_id,
                "code_barres": s.code_barres or "",
                "date": s.date.strftime("%d/%m/%Y à %H:%M") if s.date else "",
                "date_dt": s.date,
                "nom": s.nom_produit or "Produit",
                "classe": s.classe_ia or "Non classé",
                "source": s.source or "OCR",
                "confiance": s.confiance,
                "kcal": s.energie_kcal,
                "sucre": s.sucres_g,
                "sel": s.sel_g,
                "prix_est": s.prix_est,
                "image_path": s.image_path,
                "statut_audit": s.statut_audit,
            }
            for s in scans
        ]
    finally:
        db.close()


def supprimer_scan_utilisateur(user_id: int, scan_id: int) -> tuple[bool, str]:
    """Permet à un utilisateur de supprimer uniquement son propre scan."""
    if not user_id:
        return False, "Authentification requise."
    db = SessionLocal()
    try:
        scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user_id).first()
        if not scan:
            return False, "Scan introuvable ou non autorisé."
        db.delete(scan)
        db.commit()
        return True, "Scan supprimé de votre historique."
    except Exception as e:
        db.rollback()
        return False, f"Erreur lors de la suppression : {e}"
    finally:
        db.close()


def renommer_scan_utilisateur(user_id: int, scan_id: int, nouveau_nom: str) -> tuple[bool, str]:
    """Permet à un utilisateur de nommer ou renommer son propre scan."""
    if not user_id:
        return False, "Authentification requise."
    nom_propre = (nouveau_nom or "").strip()
    if not nom_propre:
        return False, "Le nom ne peut pas être vide."
    db = SessionLocal()
    try:
        scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user_id).first()
        if not scan:
            return False, "Scan introuvable ou non autorisé."
        scan.nom_produit = nom_propre[:180]
        db.commit()
        return True, "Nom du scan mis à jour."
    except Exception as e:
        db.rollback()
        return False, f"Erreur renommage : {e}"
    finally:
        db.close()


def recuperer_bilan_journalier(user_id: int) -> dict:
    """Calcule le cumul des nutriments scannés sur la journée courante (valeurs manquantes ignorées)."""
    if not user_id:
        return {"total_kcal": 0.0, "total_sucre": 0.0, "total_sel": 0.0, "nb_scans": 0}
    db = SessionLocal()
    try:
        debut_journee = get_utc_now().replace(hour=0, minute=0, second=0, microsecond=0)
        scans_jour = db.query(Scan).filter(Scan.user_id == user_id, Scan.date >= debut_journee).all()
        return {
            "nb_scans": len(scans_jour),
            "total_kcal": sum(s.energie_kcal or 0.0 for s in scans_jour),
            "total_sucre": sum(s.sucres_g or 0.0 for s in scans_jour),
            "total_sel": sum(s.sel_g or 0.0 for s in scans_jour),
        }
    finally:
        db.close()


def ajouter_favori(user_id: int, code_ean: str | None = None, product_id: int | None = None,
                   nom_produit: str = "Produit", note: str = "") -> tuple[bool, str]:
    if not user_id:
        return False, "Connectez-vous pour enregistrer un favori."
    db = SessionLocal()
    try:
        prod = None
        if product_id:
            prod = db.query(Product).filter(Product.id == product_id).first()
        elif code_ean:
            prod = db.query(Product).filter(Product.code_ean == str(code_ean).strip()).first()

        if not prod and code_ean:
            prod = Product(code_ean=str(code_ean).strip(), nom=nom_produit[:200])
            db.add(prod)
            db.flush()

        if not prod:
            return False, "Code EAN requis pour ajouter aux favoris."

        existant = db.query(Favorite).filter(Favorite.user_id == user_id, Favorite.product_id == prod.id).first()
        if existant:
            existant.note = note
            db.commit()
            return True, "Note du favori mise à jour."

        db.add(Favorite(user_id=user_id, product_id=prod.id, note=note))
        db.commit()
        return True, "Produit ajouté aux favoris."
    except Exception as e:
        db.rollback()
        return False, f"Erreur favori : {e}"
    finally:
        db.close()


def recuperer_favoris_utilisateur(user_id: int) -> list[dict]:
    if not user_id:
        return []
    db = SessionLocal()
    try:
        rows = (
            db.query(Favorite, Product)
            .join(Product, Favorite.product_id == Product.id)
            .filter(Favorite.user_id == user_id)
            .order_by(Favorite.date_ajout.desc())
            .all()
        )
        return [
            {
                "id": fav.id,
                "product_id": prod.id,
                "code_ean": prod.code_ean,
                "nom": prod.nom,
                "famille": prod.famille or "Non classé",
                "nutriscore": prod.nutriscore or "Inconnu",
                "note": fav.note or "",
                "date_ajout": fav.date_ajout.strftime("%d/%m/%Y") if fav.date_ajout else "",
            }
            for fav, prod in rows
        ]
    finally:
        db.close()


def supprimer_favori(user_id: int, favori_id: int) -> tuple[bool, str]:
    db = SessionLocal()
    try:
        fav = db.query(Favorite).filter(Favorite.id == favori_id, Favorite.user_id == user_id).first()
        if not fav:
            return False, "Favori introuvable."
        db.delete(fav)
        db.commit()
        return True, "Favori retiré."
    finally:
        db.close()


def enregistrer_comparaison(
    user_id: int | None,
    scan_a_id: int | None,
    scan_b_id: int | None,
    score_a: float | None,
    score_b: float | None,
    verdict: str,
) -> int | None:
    db = SessionLocal()
    try:
        comp = Comparison(
            user_id=user_id,
            scan_a=scan_a_id,
            scan_b=scan_b_id,
            score_a=_valeur_flottante_sure(score_a),
            score_b=_valeur_flottante_sure(score_b),
            verdict=str(verdict),
            date=get_utc_now(),
        )
        db.add(comp)
        db.commit()
        db.refresh(comp)
        return comp.id
    except Exception as e:
        db.rollback()
        print(f"Erreur enregistrer_comparaison: {e}")
        return None
    finally:
        db.close()


def recuperer_comparaisons_utilisateur(user_id: int, limite: int = 20) -> list[dict]:
    if not user_id:
        return []
    db = SessionLocal()
    try:
        comps = db.query(Comparison).filter(Comparison.user_id == user_id).order_by(Comparison.date.desc()).limit(limite).all()
        return [
            {
                "id": c.id,
                "scan_a": c.scan_a,
                "scan_b": c.scan_b,
                "score_a": c.score_a,
                "score_b": c.score_b,
                "verdict": c.verdict,
                "date": c.date.strftime("%d/%m/%Y %H:%M") if c.date else "",
            }
            for c in comps
        ]
    finally:
        db.close()


# =====================================================================
# 7. SUPERVISION ADMIN DES SCANS (ANONYMISÉE + AUDIT IMAGES)
# =====================================================================

def lister_scans_supervision(acteur: dict, filtre_statut: str | None = None, limite: int = 300) -> list[dict]:
    """Retourne la liste globale anonymisée des scans pour le dashboard admin."""
    verifier_est_admin(acteur)
    db = SessionLocal()
    try:
        q = db.query(Scan).order_by(Scan.date.desc())
        if filtre_statut == "ANOMALIES":
            q = q.filter(Scan.statut_audit.in_(["ECHEC", "FAIBLE_CONFIANCE"]))
        elif filtre_statut and filtre_statut != "Tous":
            q = q.filter(Scan.statut_audit == filtre_statut)

        scans = q.limit(limite).all()
        return [
            {
                "id": s.id,
                "utilisateur_anonyme": anonymiser_user_id(s.user_id),
                "date": s.date.strftime("%d/%m/%Y %H:%M") if s.date else "",
                "code_barres": s.code_barres or "—",
                "nom_produit": s.nom_produit or "Produit Inconnu",
                "classe_ia": s.classe_ia or "Non classé",
                "source": s.source or "OCR",
                "confiance": round(s.confiance, 1) if s.confiance is not None else None,
                "energie_kcal": s.energie_kcal,
                "sucres_g": s.sucres_g,
                "sel_g": s.sel_g,
                "prix_est": s.prix_est,
                "statut_audit": s.statut_audit or "NON_AUDITE",
                "a_image": bool(s.image_path and Path(s.image_path).exists()),
            }
            for s in scans
        ]
    finally:
        db.close()


def consulter_image_scan_admin(acteur: dict, scan_id: int, ip: str = "local-desktop") -> dict | None:
    """Accède à l'image d'un scan à des fins de diagnostic et journalise obligatoirement l'accès."""
    verifier_est_admin(acteur)
    enregistrer_audit(
        acteur_id=acteur.get("id"),
        action="VIEW_SCAN_IMAGE",
        cible=f"scan:{scan_id}",
        ip=ip,
    )
    db = SessionLocal()
    try:
        s = db.query(Scan).filter(Scan.id == scan_id).first()
        if not s:
            return None
        return {
            "id": s.id,
            "utilisateur_anonyme": anonymiser_user_id(s.user_id),
            "nom_produit": s.nom_produit,
            "code_barres": s.code_barres,
            "image_path": s.image_path,
            "confiance": s.confiance,
            "energie_kcal": s.energie_kcal,
            "sucres_g": s.sucres_g,
            "sel_g": s.sel_g,
            "valeurs_corrigees": json.loads(s.valeurs_corrigees) if s.valeurs_corrigees else None,
            "statut_audit": s.statut_audit,
        }
    finally:
        db.close()


def corriger_scan_admin(acteur: dict, scan_id: int, corrections: dict, ip: str = "local-desktop") -> tuple[bool, str]:
    """Permet à un admin de corriger les valeurs d'un scan défectueux avec traçabilité."""
    verifier_est_admin(acteur)
    db = SessionLocal()
    try:
        s = db.query(Scan).filter(Scan.id == scan_id).first()
        if not s:
            return False, "Scan introuvable."
        if "nom_produit" in corrections and corrections["nom_produit"]:
            s.nom_produit = str(corrections["nom_produit"])[:180]
        if "energie_kcal" in corrections:
            s.energie_kcal = _valeur_flottante_sure(corrections["energie_kcal"], 0.0, 950.0)
        if "sucres_g" in corrections:
            s.sucres_g = _valeur_flottante_sure(corrections["sucres_g"], 0.0, 100.0)
        if "sel_g" in corrections:
            s.sel_g = _valeur_flottante_sure(corrections["sel_g"], 0.0, 100.0)

        s.valeurs_corrigees = json.dumps(corrections, ensure_ascii=False)
        s.statut_audit = "CORRIGE"
        db.commit()
        enregistrer_audit(acteur.get("id"), "CORRECT_SCAN", f"scan:{scan_id}", ip=ip)
        return True, "Valeurs du scan corrigées et journalisées."
    except Exception as e:
        db.rollback()
        return False, f"Erreur correction scan : {e}"
    finally:
        db.close()


# =====================================================================
# 8. GESTION ADMIN DES UTILISATEURS (CRUD RBAC)
# =====================================================================

def lister_utilisateurs_admin(acteur: dict) -> list[dict]:
    verifier_est_admin(acteur)
    db = SessionLocal()
    try:
        users = db.query(User).order_by(User.id.asc()).all()
        return [
            {
                "id": u.id,
                "email": u.email,
                "nom_complet": u.nom_complet or "",
                "role": u.role,
                "actif": bool(u.actif),
                "date_creation": u.date_creation.strftime("%d/%m/%Y %H:%M") if u.date_creation else "",
                "derniere_connexion": u.derniere_connexion.strftime("%d/%m/%Y %H:%M") if u.derniere_connexion else "Jamais",
            }
            for u in users
        ]
    finally:
        db.close()


def creer_utilisateur_admin(
    acteur: dict, email: str, mot_de_passe: str, nom_complet: str, role: str = "USER", ip: str = "local-desktop"
) -> tuple[bool, str]:
    verifier_est_admin(acteur)
    if not email or "@" not in email or not mot_de_passe or len(mot_de_passe) < 4:
        return False, "Email invalide ou mot de passe < 4 caractères."
    if role not in ["USER", "ADMIN"]:
        return False, "Rôle invalide."

    db = SessionLocal()
    try:
        email_norm = email.strip().lower()
        if db.query(User).filter(User.email == email_norm).first():
            return False, "Cet email existe déjà."
        u = User(
            email=email_norm,
            nom_complet=(nom_complet or "").strip() or email_norm.split("@")[0].capitalize(),
            mot_de_passe_hache=hacher_mot_de_passe(mot_de_passe),
            role=role,
            actif=True,
        )
        db.add(u)
        db.flush()
        db.add(Profile(user_id=u.id, **_dict_to_profile_fields(PROFIL_PAR_DEFAUT)))
        db.commit()
        enregistrer_audit(acteur.get("id"), "CREATE_USER", f"user:{u.id} ({email_norm}, {role})", ip=ip)
        return True, f"Compte {email_norm} ({role}) créé."
    except Exception as e:
        db.rollback()
        return False, f"Erreur création compte : {e}"
    finally:
        db.close()


def modifier_statut_utilisateur_admin(
    acteur: dict, target_user_id: int, actif: bool, ip: str = "local-desktop"
) -> tuple[bool, str]:
    verifier_est_admin(acteur)
    if acteur.get("id") == target_user_id and not actif:
        return False, "Impossible de désactiver votre propre compte administrateur connecté."

    db = SessionLocal()
    try:
        u = db.query(User).filter(User.id == target_user_id).first()
        if not u:
            return False, "Utilisateur introuvable."
        if u.role == "ADMIN" and not actif:
            nb_admins_actifs = db.query(User).filter(User.role == "ADMIN", User.actif == True).count()
            if nb_admins_actifs <= 1:
                return False, "Impossible de désactiver le dernier administrateur actif."
        u.actif = bool(actif)
        db.commit()
        action = "ENABLE_USER" if actif else "DISABLE_USER"
        enregistrer_audit(acteur.get("id"), action, f"user:{u.id} ({u.email})", ip=ip)
        return True, f"Compte {u.email} {'activé' if actif else 'désactivé'}."
    finally:
        db.close()


def supprimer_utilisateur_admin(acteur: dict, target_user_id: int, ip: str = "local-desktop") -> tuple[bool, str]:
    verifier_est_admin(acteur)
    if acteur.get("id") == target_user_id:
        return False, "Impossible de supprimer votre propre compte administrateur connecté."

    db = SessionLocal()
    try:
        u = db.query(User).filter(User.id == target_user_id).first()
        if not u:
            return False, "Utilisateur introuvable."
        if u.role == "ADMIN":
            nb_admins = db.query(User).filter(User.role == "ADMIN").count()
            if nb_admins <= 1:
                return False, "Impossible de supprimer le dernier administrateur."
        email_cible = u.email
        db.delete(u)
        db.commit()
        enregistrer_audit(acteur.get("id"), "DELETE_USER", f"user:{target_user_id} ({email_cible})", ip=ip)
        return True, f"Compte {email_cible} supprimé définitivement."
    except Exception as e:
        db.rollback()
        return False, f"Erreur suppression : {e}"
    finally:
        db.close()


# =====================================================================
# 9. CATALOGUE PRODUITS (SYNCHRO TABLEUR EXCEL <-> SQLITE <-> CSV)
# =====================================================================

def lister_produits_db() -> pd.DataFrame:
    db = SessionLocal()
    try:
        prods = db.query(Product).filter(~Product.code_ean.like("OCR-%")).order_by(Product.id.asc()).all()
        if not prods:
            return pd.DataFrame(columns=[
                "code_ean", "nom", "marque", "famille", "energie", "lipides",
                "sucres", "proteines", "sel", "nutriscore", "ingredients", "additifs"
            ])
        return pd.DataFrame([
            {
                "code_ean": p.code_ean,
                "nom": p.nom,
                "marque": p.marque or "",
                "famille": p.famille or "Épicerie & Plats",
                "energie": p.energie,
                "lipides": p.lipides,
                "sucres": p.sucres,
                "proteines": p.proteines,
                "sel": p.sel,
                "nutriscore": p.nutriscore or "",
                "ingredients": p.ingredients or "",
                "additifs": p.additifs or "",
            }
            for p in prods
        ])
    finally:
        db.close()


def synchroniser_catalogue_excel(acteur: dict, df_edite: pd.DataFrame, ip: str = "local-desktop") -> tuple[bool, str]:
    """Sauvegarde en masse depuis st.data_editor vers SQLite `products` et `openfoodfacts_clean.csv`."""
    verifier_est_admin(acteur)
    if df_edite is None or df_edite.empty:
        return False, "Le tableau soumis est vide."

    df_clean = df_edite.copy()
    df_clean["code_ean"] = df_clean["code_ean"].astype(str).str.replace(".0", "", regex=False).str.strip()
    df_clean = df_clean[df_clean["code_ean"].ne("") & df_clean["code_ean"].ne("nan")]

    if df_clean["code_ean"].duplicated().any():
        doublons = df_clean[df_clean["code_ean"].duplicated()]["code_ean"].tolist()[:5]
        return False, f"Codes EAN en double détectés : {doublons}"

    # Sanity checks physiques
    for idx, r in df_clean.iterrows():
        nom = str(r.get("nom", "")).strip()
        if not nom or nom.lower() == "nan":
            return False, f"Ligne {idx + 1} (EAN {r['code_ean']}) : le nom du produit est obligatoire."
        e = _valeur_flottante_sure(r.get("energie"))
        if e is not None and not (0.0 <= e <= 950.0):
            return False, f"EAN {r['code_ean']} : énergie hors bornes [0, 950 kcal] ({e})."
        for col_n in ["lipides", "sucres", "proteines", "sel"]:
            v = _valeur_flottante_sure(r.get(col_n))
            if v is not None and not (0.0 <= v <= 100.0):
                return False, f"EAN {r['code_ean']} : {col_n} hors bornes [0, 100 g] ({v})."

    db = SessionLocal()
    try:
        anciens = {
            p.code_ean: p
            for p in db.query(Product).filter(~Product.code_ean.like("OCR-%")).all()
        }
        nouveaux_eans = set(df_clean["code_ean"].tolist())

        # Suppressions
        nb_del = 0
        for ean, p_obj in anciens.items():
            if ean not in nouveaux_eans:
                db.delete(p_obj)
                nb_del += 1

        # Créations et mises à jour
        nb_add, nb_upd = 0, 0
        for _, r in df_clean.iterrows():
            ean = r["code_ean"]
            champs = {
                "nom": str(r["nom"]).strip()[:200],
                "marque": str(r.get("marque", "") or "").strip()[:120] or None,
                "famille": str(r.get("famille", "") or "Épicerie & Plats").strip()[:80],
                "energie": _valeur_flottante_sure(r.get("energie"), 0.0, 950.0),
                "lipides": _valeur_flottante_sure(r.get("lipides"), 0.0, 100.0),
                "sucres": _valeur_flottante_sure(r.get("sucres"), 0.0, 100.0),
                "proteines": _valeur_flottante_sure(r.get("proteines"), 0.0, 100.0),
                "sel": _valeur_flottante_sure(r.get("sel"), 0.0, 100.0),
                "nutriscore": str(r.get("nutriscore", "") or "").strip().upper()[:15] or None,
                "ingredients": str(r.get("ingredients", "") or "").strip() or None,
                "additifs": str(r.get("additifs", "") or "").strip() or None,
            }
            if ean in anciens:
                for k, v in champs.items():
                    setattr(anciens[ean], k, v)
                nb_upd += 1
            else:
                db.add(Product(code_ean=ean, **champs))
                nb_add += 1

        db.commit()

        # Synchronisation atomique avec openfoodfacts_clean.csv
        p_csv = _trouver_fichier_data("openfoodfacts_clean.csv") or (DOSSIER_DATA / "openfoodfacts_clean.csv")
        if p_csv.exists():
            shutil.copy2(p_csv, p_csv.with_suffix(".csv.bak"))
        df_export = df_clean.rename(columns={
            "code_ean": "code",
            "nom": "product_name",
            "marque": "brands",
            "famille": "categories",
            "energie": "energy_kcal",
            "lipides": "fat_100g",
            "sucres": "sugars_100g",
            "proteines": "proteins_100g",
            "sel": "salt_100g",
            "nutriscore": "nutriscore_grade",
            "ingredients": "ingredients_text",
            "additifs": "additives_tags",
        })
        df_export.to_csv(p_csv, index=False)

        enregistrer_audit(
            acteur.get("id"),
            "SYNC_CATALOG_EXCEL",
            f"ajout:{nb_add}, maj:{nb_upd}, supp:{nb_del}",
            ip=ip,
        )
        return True, f"Catalogue synchronisé ({nb_add} ajoutés, {nb_upd} mis à jour, {nb_del} supprimés)."
    except Exception as e:
        db.rollback()
        return False, f"Erreur synchronisation catalogue : {e}"
    finally:
        db.close()


# =====================================================================
# 10. TÉLÉMÉTRIE RAG
# =====================================================================

def logger_rag(question: str, score_similarite: float = None, source_trouvee: str = None, reponse_succes: bool = True):
    db = SessionLocal()
    try:
        db.add(LogRAG(
            question=str(question),
            score_similarite=_valeur_flottante_sure(score_similarite),
            source_trouvee=str(source_trouvee) if source_trouvee else None,
            reponse_succes=bool(reponse_succes),
            timestamp=get_utc_now(),
        ))
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Erreur logger_rag: {e}")
    finally:
        db.close()


if __name__ == "__main__":
    initialiser_base_et_admin()
    print("Base de données initialisée avec les 9 tables :", list(Base.metadata.tables.keys()))
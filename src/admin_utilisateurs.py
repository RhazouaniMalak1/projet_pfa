"""
src/admin_utilisateurs.py - Contrôle d'Accès (RBAC) façon Tableur Excel & Journal d'Audit.
Design Obsidian Enterprise Desktop. Protégé par RBAC Admin et journalisé dans `audit_logs`.
"""

import pandas as pd
import streamlit as st

from src.database import (
    SessionLocal,
    User,
    Profile,
    PROFIL_PAR_DEFAUT,
    _dict_to_profile_fields,
    verifier_est_admin,
    hacher_mot_de_passe,
    enregistrer_audit,
    lister_utilisateurs_admin,
    lister_audit_logs,
)
from src.admin_styles import (
    exiger_admin_streamlit,
    injecter_style_admin,
    render_admin_header,
    render_kpi_card,
)


def _synchroniser_utilisateurs_excel(acteur: dict, df_edite: pd.DataFrame, ip: str = "local-desktop") -> tuple[bool, str]:
    """Synchronise en masse les modifications du tableur vers SQLite `users` + `audit_logs`."""
    verifier_est_admin(acteur)
    if df_edite is None or df_edite.empty:
        return False, "Le tableau des comptes ne peut pas être vide."

    df = df_edite.copy()
    df["email"] = df["email"].astype(str).str.strip().str.lower()
    df = df[df["email"].ne("") & df["email"].ne("nan")]

    if df.empty:
        return False, "Aucun compte valide dans le tableau."
    if df["email"].duplicated().any():
        doublons = df[df["email"].duplicated()]["email"].tolist()[:5]
        return False, f"Emails en double détectés : {doublons}"

    # Validation des lignes avant toute écriture en base
    lignes_validees = []
    admins_actifs_finaux = 0

    for idx, row in df.iterrows():
        uid_raw = row.get("id")
        uid = int(uid_raw) if pd.notna(uid_raw) and str(uid_raw).strip() != "" else None
        email = row["email"]
        nom = str(row.get("nom_complet") or "").strip()
        role = str(row.get("role") or "USER").strip().upper()
        actif = bool(row.get("actif", True))
        mdp_clair = str(row.get("nouveau_mot_de_passe") or "").strip()
        if mdp_clair.lower() == "nan":
            mdp_clair = ""

        if "@" not in email:
            return False, f"Ligne {idx + 1} : email invalide ({email})."
        if role not in {"USER", "ADMIN"}:
            return False, f"Ligne {idx + 1} ({email}) : rôle invalide ({role})."

        if uid is None and len(mdp_clair) < 4:
            return False, f"Nouveau compte ({email}) : renseignez un mot de passe d'au moins 4 caractères dans la colonne « Nouveau MDP »."
        if uid is not None and mdp_clair and len(mdp_clair) < 4:
            return False, f"Compte {email} : le nouveau mot de passe doit contenir au moins 4 caractères."

        if uid == acteur.get("id"):
            if not actif:
                return False, "Impossible de désactiver votre propre compte administrateur connecté."
            if role != "ADMIN":
                return False, "Impossible de retirer le rôle ADMIN à votre propre compte connecté."

        if role == "ADMIN" and actif:
            admins_actifs_finaux += 1

        lignes_validees.append({
            "id": uid,
            "email": email,
            "nom_complet": nom or email.split("@")[0].capitalize(),
            "role": role,
            "actif": actif,
            "mdp_clair": mdp_clair,
        })

    if admins_actifs_finaux < 1:
        return False, "Opération refusée : il doit rester au moins un compte ADMIN actif."

    db = SessionLocal()
    try:
        existants = {u.id: u for u in db.query(User).all()}
        ids_conserves = {l["id"] for l in lignes_validees if l["id"] is not None}

        # 1. Suppressions
        nb_del = 0
        for uid, u_obj in existants.items():
            if uid not in ids_conserves:
                if uid == acteur.get("id"):
                    return False, "Impossible de supprimer votre propre compte administrateur connecté."
                email_cible = u_obj.email
                db.delete(u_obj)
                enregistrer_audit(acteur.get("id"), "DELETE_USER", f"user:{uid} ({email_cible})", ip=ip)
                nb_del += 1

        # 2. Ajouts & Mises à jour
        nb_add, nb_upd = 0, 0
        for l in lignes_validees:
            uid = l["id"]
            if uid is None or uid not in existants:
                nouvel_u = User(
                    email=l["email"],
                    nom_complet=l["nom_complet"],
                    mot_de_passe_hache=hacher_mot_de_passe(l["mdp_clair"]),
                    role=l["role"],
                    actif=l["actif"],
                )
                db.add(nouvel_u)
                db.flush()
                db.add(Profile(user_id=nouvel_u.id, **_dict_to_profile_fields(PROFIL_PAR_DEFAUT)))
                enregistrer_audit(acteur.get("id"), "CREATE_USER", f"user:{nouvel_u.id} ({l['email']}, {l['role']})", ip=ip)
                nb_add += 1
            else:
                u_obj = existants[uid]
                modifie = False
                if u_obj.email != l["email"]:
                    u_obj.email = l["email"]
                    modifie = True
                if (u_obj.nom_complet or "") != l["nom_complet"]:
                    u_obj.nom_complet = l["nom_complet"]
                    modifie = True
                if u_obj.role != l["role"]:
                    u_obj.role = l["role"]
                    enregistrer_audit(acteur.get("id"), "UPDATE_USER_ROLE", f"user:{uid} ({l['email']})->{l['role']}", ip=ip)
                    modifie = True
                if bool(u_obj.actif) != l["actif"]:
                    u_obj.actif = l["actif"]
                    act = "ENABLE_USER" if l["actif"] else "DISABLE_USER"
                    enregistrer_audit(acteur.get("id"), act, f"user:{uid} ({l['email']})", ip=ip)
                    modifie = True
                if l["mdp_clair"]:
                    u_obj.mot_de_passe_hache = hacher_mot_de_passe(l["mdp_clair"])
                    enregistrer_audit(acteur.get("id"), "RESET_USER_PASSWORD", f"user:{uid} ({l['email']})", ip=ip)
                    modifie = True
                if modifie:
                    nb_upd += 1

        db.commit()
        return True, f"Comptes synchronisés ({nb_add} créé(s), {nb_upd} mis à jour, {nb_del} supprimé(s))."
    except Exception as e:
        db.rollback()
        return False, f"Erreur synchronisation comptes : {e}"
    finally:
        db.close()


def afficher_module_utilisateurs():
    admin_user = exiger_admin_streamlit()
    injecter_style_admin()

    utilisateurs = lister_utilisateurs_admin(admin_user)
    nb_total = len(utilisateurs)
    nb_actifs = sum(1 for u in utilisateurs if u["actif"])
    nb_admins = sum(1 for u in utilisateurs if u["role"] == "ADMIN")
    nb_users = sum(1 for u in utilisateurs if u["role"] == "USER")

    render_admin_header(
        eyebrow="Identity & Security Audit",
        titre="Contrôle d'Accès (RBAC) & Journal d'Audit",
        sous_titre="Édition directe des comptes façon tableur Excel et traçabilité complète des opérations sensibles.",
        badge_texte=f"{nb_actifs}/{nb_total} COMPTES ACTIFS",
        badge_type="ok",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Comptes Totaux", "USERS", nb_total, "comptes", "Base SQLite `users`", "#38bdf8")
    with k2:
        render_kpi_card("Comptes Actifs", "STATUT", nb_actifs, "actifs", f"{nb_total - nb_actifs} désactivé(s)", "#10b981")
    with k3:
        render_kpi_card("Administrateurs", "RBAC", nb_admins, "ADMIN", "Accès back-office desktop", "#a855f7")
    with k4:
        render_kpi_card("Utilisateurs Standard", "RBAC", nb_users, "USER", "Strictement bloqués sur Admin", "#f59e0b")

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    tab_users, tab_audit = st.tabs([
        "Gestion des Comptes (Tableur Excel)",
        "Journal d'Audit (`audit_logs`)",
    ])

    # =================================================================
    # ONGLET 1 : TABLEUR DIRECT EXCEL POUR LES COMPTES (`users`)
    # =================================================================
    with tab_users:
        with st.container(border=True):
            st.markdown("##### Éditeur tabulaire des comptes (Modifier, Cocher Actif, Ajouter en bas, Supprimer)")
            st.caption(
                "Modifiez un rôle ou cochez/décochez « Actif » directement. Pour ajouter un compte sur la ligne `+` en bas, "
                "saisissez un email et un mot de passe dans « Nouveau MDP ». Sélectionnez une ligne à gauche + Suppr pour supprimer."
            )

            df_u = pd.DataFrame(utilisateurs)
            if df_u.empty:
                df_u = pd.DataFrame(columns=[
                    "id", "email", "nom_complet", "role", "actif", "nouveau_mot_de_passe", "date_creation", "derniere_connexion"
                ])
            else:
                df_u["nouveau_mot_de_passe"] = ""
                df_u = df_u[[
                    "id", "email", "nom_complet", "role", "actif", "nouveau_mot_de_passe", "date_creation", "derniere_connexion"
                ]]

            df_u_edite = st.data_editor(
                df_u,
                width="stretch",
                height=380,
                num_rows="dynamic",
                hide_index=True,
                key="editeur_users_excel",
                column_config={
                    "id": st.column_config.NumberColumn("ID", disabled=True),
                    "email": st.column_config.TextColumn("Email", required=True, width="medium"),
                    "nom_complet": st.column_config.TextColumn("Nom complet", width="medium"),
                    "role": st.column_config.SelectboxColumn("Rôle RBAC", options=["USER", "ADMIN"], required=True, default="USER"),
                    "actif": st.column_config.CheckboxColumn("Actif", default=True),
                    "nouveau_mot_de_passe": st.column_config.TextColumn("Nouveau MDP (optionnel)", default=""),
                    "date_creation": st.column_config.TextColumn("Création", disabled=True),
                    "derniere_connexion": st.column_config.TextColumn("Dernière connexion", disabled=True),
                },
            )

            c_u1, c_u2 = st.columns([2, 1])
            with c_u1:
                if st.button("Enregistrer les modifications des comptes", type="primary", width="stretch"):
                    ok, msg = _synchroniser_utilisateurs_excel(admin_user, df_u_edite)
                    if ok:
                        st.success(f"{msg} (Toutes les actions sont tracées dans `audit_logs`.)")
                        st.rerun()
                    else:
                        st.error(msg)
            with c_u2:
                if st.button("Annuler / Recharger", width="stretch"):
                    st.rerun()

    # =================================================================
    # ONGLET 2 : JOURNAL D'AUDIT (`audit_logs`)
    # =================================================================
    with tab_audit:
        with st.container(border=True):
            st.markdown("##### Traçabilité complète des actions administrateur & consultations d'images")

            tous_logs = lister_audit_logs(admin_user, action=None, limite=500)
            actions_dispo = ["Toutes"] + sorted({l["action"] for l in tous_logs})

            c_a1, c_a2, c_a3 = st.columns([2, 3, 1])
            with c_a1:
                act_filtre = st.selectbox("Filtrer par action :", actions_dispo)
            with c_a2:
                rech_log = st.text_input("Rechercher (acteur, cible, IP) :", placeholder="ex: VIEW_SCAN_IMAGE, scan:12, user:")
            with c_a3:
                st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
                if st.button("Rafraîchir", width="stretch"):
                    st.rerun()

            logs_filtres = [l for l in tous_logs if act_filtre == "Toutes" or l["action"] == act_filtre]
            if rech_log.strip():
                t = rech_log.strip().lower()
                logs_filtres = [
                    l for l in logs_filtres
                    if t in l["acteur"].lower() or t in l["cible"].lower() or t in l["action"].lower() or t in l["ip"].lower()
                ]

            st.caption(f"{len(logs_filtres)} entrée(s) d'audit")
            if logs_filtres:
                df_logs = pd.DataFrame(logs_filtres)
                st.dataframe(df_logs, width="stretch", hide_index=True)
                st.download_button(
                    "Exporter le journal d'audit (CSV)",
                    data=df_logs.to_csv(index=False).encode("utf-8-sig"),
                    file_name="audit_logs_nutriscan.csv",
                    mime="text/csv",
                )
            else:
                st.info("Aucune entrée d'audit pour ce filtre.")
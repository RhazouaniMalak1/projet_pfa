"""
src/admin_catalogue.py - Dashboard Catalogue, Tableur Excel, Top Scans Hors-Catalogue & Remédiation.
Design Obsidian Enterprise Desktop. Protégé par RBAC Admin et journalisé dans audit_logs.
"""

import re
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.database import (
    SessionLocal,
    Scan,
    Product,
    lister_produits_db,
    synchroniser_catalogue_excel,
    enregistrer_audit,
    anonymiser_user_id,
)
from src.audit_marketing import verifier_origine_maroc
from src.off_api import chercher_produit
from src.admin_styles import (
    exiger_admin_streamlit,
    injecter_style_admin,
    render_admin_header,
    render_kpi_card,
)

FAMILLES_VALIDES = [
    "Boissons",
    "Biscuits & Snacks",
    "Produits Laitiers",
    "Boulangerie & Céréales",
    "Épicerie & Plats",
]
NUTRISCORES_VALIDES = ["", "A", "B", "C", "D", "E"]

MARQUES_CONNUES = [
    "Sidi Ali", "Oulmes", "Ain Atlas", "Ain Soltane", "Aquafina", "Perly", "Jben",
    "Jaouda", "Chergui", "Centrale Danone", "Danone", "Danino", "Raibi Jamila", "Cosumar",
    "Tonik", "Henry's", "Bimo", "King Cookies", "El Baraka", "Pipas",
    "Prince", "Nutella", "Coca-Cola", "Coca Cola", "Pepsi", "Harrys", "Nestlé", "Nesquik",
    "Ricoré", "Nocciolata", "Alpro", "Milka", "Lindt", "Excellence", "Pringles", "Wasa",
    "Krisprolls", "Sodebo", "St Môret", "Madame Loik", "Alvalle", "Figolu", "Kinder",
]


def _normaliser_famille(fam_raw: str, nom_raw: str = "") -> str:
    if str(fam_raw or "").strip() in FAMILLES_VALIDES:
        nom_l = str(nom_raw or "").lower()
        if any(d in nom_l for d in ["perly", "jben", "danino", "yaourt", "fromage"]):
            return "Produits Laitiers"
        return str(fam_raw).strip()

    t = f"{fam_raw or ''} {nom_raw or ''}".lower()
    if any(w in t for w in ["biscuit", "chocolat", "chocolate", "cookie", "chips", "bonbon", "kinder", "oreo", "nutella", "prince", "pringles"]):
        return "Biscuits & Snacks"
    if any(w in t for w in ["fromage", "yaourt", "yogurt", "skyr", "perly", "jben", "danino", "jaouda", "chergui", "dairy", "milk", "lait", "cheese", "creme"]):
        return "Produits Laitiers"
    if any(w in t for w in ["tartiner", "snack", "noir"]):
        return "Biscuits & Snacks"
    if any(w in t for w in ["pain", "brioche", "boulangerie", "cereale", "muesli", "wasa", "krisprolls", "tartine"]):
        return "Boulangerie & Céréales"
    if re.search(r"\b(?:boisson|boissons|eau|water|coca|cola|pepsi|jus|drink|the|cafe|mineral|sidi ali|oulmes|raibi)\b", t):
        return "Boissons"
    return "Épicerie & Plats"


def _deviner_marque(marque_actuelle: str, nom: str) -> str:
    m = str(marque_actuelle or "").strip()
    if m and m.lower() not in {"nan", "none", "inconnue", "non renseignée"}:
        return m.replace("en:", "").split(",")[0].strip()
    nom_l = str(nom or "").lower()
    for mk in MARQUES_CONNUES:
        if mk.lower() in nom_l:
            return mk
    return ""


def _normaliser_ns(val: str) -> str:
    s = str(val or "").strip().upper()
    return s if s in {"A", "B", "C", "D", "E"} else ""


def _preparer_dataframe_catalogue() -> pd.DataFrame:
    df = lister_produits_db()
    if df.empty:
        return df

    df["code_ean"] = df["code_ean"].astype(str).str.replace(".0", "", regex=False).str.strip()
    df = df[~df["code_ean"].str.startswith("OCR-")].copy()
    df["marque"] = df.apply(lambda r: _deviner_marque(r.get("marque", ""), r.get("nom", "")), axis=1)
    df["famille"] = df.apply(lambda r: _normaliser_famille(r.get("famille", ""), r.get("nom", "")), axis=1)
    df["nutriscore"] = df["nutriscore"].apply(_normaliser_ns)
    for col in ["energie", "lipides", "sucres", "proteines", "sel"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _calculer_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    def _diag(row):
        raisons = []
        nom = str(row.get("nom", "")).strip()
        nom_l = nom.lower()

        if not nom or nom_l in {"produit sans nom", "nan"} or nom.isdigit():
            raisons.append("Nom invalide")

        est_exempte = any(m in nom_l for m in [
            "eau min", "eau de source", "mineral water", "café", "cafe", "thé ", "the ",
            "sidi ali", "oulmes", "ain atlas", "ain soltane", "aquafina",
        ])
        if not est_exempte:
            if pd.isna(row.get("energie")) or pd.isna(row.get("sucres")) or pd.isna(row.get("sel")):
                raisons.append("Nutriments incomplets")

        if pd.notna(row.get("sucres")) and float(row["sucres"]) > 65.0:
            raisons.append("Sucre extrême (>65g)")
        return " | ".join(raisons) if raisons else "Conforme"

    out = df.copy()
    out["origine"] = out["code_ean"].apply(
        lambda cb: "Maroc (GS1 611)" if verifier_origine_maroc(cb)["est_marocain"] else "International"
    )
    out["diagnostic"] = out.apply(_diag, axis=1)
    out["est_anormal"] = out["diagnostic"] != "Conforme"
    return out


def _float_ou_none(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def afficher_module_catalogue():
    admin_user = exiger_admin_streamlit()
    injecter_style_admin()

    df_base = _preparer_dataframe_catalogue()
    if df_base.empty:
        st.error("Catalogue vide ou fichier `openfoodfacts_clean.csv` introuvable.")
        return

    df_diag = _calculer_anomalies(df_base)
    total_p = len(df_diag)
    nb_anomalies = int(df_diag["est_anormal"].sum())
    nb_maroc = int((df_diag["origine"] == "Maroc (GS1 611)").sum())
    pct_qualite = ((total_p - nb_anomalies) / total_p) * 100 if total_p else 0.0

    render_admin_header(
        eyebrow="Data Quality & Catalog Studio",
        titre="Catalogue Produits & Intégration des Scans",
        sous_titre="Pilotage visuel, édition type Excel, priorisation des produits scannés et remédiation.",
        badge_texte=f"{nb_anomalies} ANOMALIE(S)" if nb_anomalies > 0 else "CATALOGUE CONFORME",
        badge_type="warn" if nb_anomalies > 0 else "ok",
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Références", "SQLITE + CSV", total_p, "SKUs", "Produits indexés", "#38bdf8")
    with k2:
        render_kpi_card("Qualité Dataset", "COMPLÉTUDE", f"{pct_qualite:.1f}", "%", f"{total_p - nb_anomalies} références conformes", "#10b981")
    with k3:
        render_kpi_card("Origine Maroc", "GS1 611", nb_maroc, "produits", "Traçabilité locale vérifiée", "#a855f7")
    with k4:
        nb_ab = int(df_diag["nutriscore"].isin(["A", "B"]).sum())
        render_kpi_card("Nutri-Score A / B", "QUALITÉ", nb_ab, "SKUs", "Références favorables", "#f59e0b")

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    tab_dash, tab_excel, tab_scans_integ, tab_remed = st.tabs([
        "Dashboard & Exploration",
        "Tableur Direct (Type Excel)",
        "Produits Scannés à Intégrer",
        "Queue de Remédiation",
    ])

    # =================================================================
    # ONGLET 1 : DASHBOARD VISUEL CATALOGUE + EXPLORATION FILTRÉE
    # =================================================================
    with tab_dash:
        c_g1, c_g2, c_g3 = st.columns(3)

        with c_g1:
            with st.container(border=True):
                st.markdown("##### Répartition par Famille")
                vc_fam = df_diag["famille"].value_counts()
                fig_fam = go.Figure(data=[go.Pie(
                    labels=vc_fam.index.tolist(),
                    values=vc_fam.values.tolist(),
                    hole=0.58,
                    marker=dict(colors=["#10b981", "#38bdf8", "#a855f7", "#f59e0b", "#fb7185"]),
                    textinfo="percent",
                )])
                fig_fam.update_layout(
                    height=240, margin=dict(l=5, r=5, t=5, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cbd5e1", size=11),
                    legend=dict(orientation="h", y=-0.2, font=dict(color="#94a3b8", size=10)),
                )
                st.plotly_chart(fig_fam, width="stretch", config={"displayModeBar": False})

        with c_g2:
            with st.container(border=True):
                st.markdown("##### Distribution Nutri-Score")
                ordre_ns = ["A", "B", "C", "D", "E", "Inconnu"]
                s_ns = df_diag["nutriscore"].replace("", "Inconnu").value_counts().reindex(ordre_ns, fill_value=0)
                couleurs_ns = ["#038141", "#85bb2f", "#fecb02", "#ee8100", "#e63e11", "#64748b"]
                fig_ns = go.Figure(data=[go.Bar(
                    x=s_ns.index.tolist(),
                    y=s_ns.values.tolist(),
                    marker_color=couleurs_ns,
                    text=s_ns.values.tolist(),
                    textposition="auto",
                )])
                fig_ns.update_layout(
                    height=240, margin=dict(l=5, r=5, t=5, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis=dict(tickfont=dict(color="#cbd5e1")),
                    yaxis=dict(gridcolor="#1e293b", tickfont=dict(color="#94a3b8")),
                )
                st.plotly_chart(fig_ns, width="stretch", config={"displayModeBar": False})

        with c_g3:
            with st.container(border=True):
                st.markdown("##### État de Conformité")
                vc_diag = df_diag["est_anormal"].map({False: "Conformes", True: "Anomalies"}).value_counts()
                fig_conf = px.bar(
                    x=vc_diag.index.tolist(),
                    y=vc_diag.values.tolist(),
                    color=vc_diag.index.tolist(),
                    color_discrete_map={"Conformes": "#10b981", "Anomalies": "#ef4444"},
                    text=vc_diag.values.tolist(),
                )
                fig_conf.update_layout(
                    height=240, margin=dict(l=5, r=5, t=5, b=5),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    xaxis=dict(title="", tickfont=dict(color="#cbd5e1")),
                    yaxis=dict(title="", gridcolor="#1e293b", tickfont=dict(color="#94a3b8")),
                )
                st.plotly_chart(fig_conf, width="stretch", config={"displayModeBar": False})

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        c_srch, c_fam, c_orig, c_ns = st.columns([3, 2, 2, 2])
        with c_srch:
            rech = st.text_input("Rechercher :", placeholder="Nom, marque, EAN...", label_visibility="collapsed")
        with c_fam:
            fam_sel = st.selectbox("Famille :", ["Toutes familles"] + FAMILLES_VALIDES, label_visibility="collapsed")
        with c_orig:
            orig_sel = st.selectbox("Origine :", ["Toutes origines", "Maroc (GS1 611)", "International"], label_visibility="collapsed")
        with c_ns:
            ns_sel = st.selectbox("Nutri-Score :", ["Tous Nutri-Scores", "A", "B", "C", "D", "E", "Inconnu"], label_visibility="collapsed")

        df_vue = df_diag.copy()
        if rech.strip():
            t = rech.strip().lower()
            df_vue = df_vue[
                df_vue["nom"].str.lower().str.contains(t, na=False)
                | df_vue["marque"].str.lower().str.contains(t, na=False)
                | df_vue["code_ean"].str.contains(t, na=False)
            ]
        if fam_sel != "Toutes familles":
            df_vue = df_vue[df_vue["famille"] == fam_sel]
        if orig_sel != "Toutes origines":
            df_vue = df_vue[df_vue["origine"] == orig_sel]
        if ns_sel == "Inconnu":
            df_vue = df_vue[df_vue["nutriscore"] == ""]
        elif ns_sel != "Tous Nutri-Scores":
            df_vue = df_vue[df_vue["nutriscore"] == ns_sel]

        c_cnt, c_dl = st.columns([4, 1])
        c_cnt.caption(f"{len(df_vue)} produit(s) affiché(s)")
        with c_dl:
            st.download_button(
                "Exporter CSV",
                data=df_vue.to_csv(index=False).encode("utf-8-sig"),
                file_name="catalogue_nutriscan_filtre.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(
            df_vue[[
                "code_ean", "nom", "marque", "origine", "famille",
                "nutriscore", "energie", "lipides", "sucres", "proteines", "sel", "diagnostic"
            ]],
            width="stretch",
            hide_index=True,
        )

    # =================================================================
    # ONGLET 2 : TABLEUR EXCEL DIRECT (CRUD EN MASSE)
    # =================================================================
    with tab_excel:
        with st.container(border=True):
            st.markdown("##### Éditeur tabulaire complet (Modifier, Ajouter, Supprimer)")
            st.caption(
                "Double-cliquez sur une cellule pour la modifier, utilisez la dernière ligne vide pour ajouter un produit, "
                "ou cochez une ligne puis appuyez sur Suppr pour la retirer. (Conseil : ne modifiez pas l'EAN d'un produit existant.)"
            )

            df_edite = st.data_editor(
                df_base,
                width="stretch",
                height=540,
                num_rows="dynamic",
                hide_index=True,
                key="editeur_catalogue_excel",
                column_config={
                    "code_ean": st.column_config.TextColumn("Code EAN", required=True, max_chars=50),
                    "nom": st.column_config.TextColumn("Nom du produit", required=True, width="large"),
                    "marque": st.column_config.TextColumn("Marque", width="medium"),
                    "famille": st.column_config.SelectboxColumn("Famille", options=FAMILLES_VALIDES, required=True),
                    "energie": st.column_config.NumberColumn("Énergie (kcal)", min_value=0.0, max_value=950.0, step=1.0, format="%.0f"),
                    "lipides": st.column_config.NumberColumn("Lipides (g)", min_value=0.0, max_value=100.0, step=0.1, format="%.1f"),
                    "sucres": st.column_config.NumberColumn("Sucres (g)", min_value=0.0, max_value=100.0, step=0.1, format="%.1f"),
                    "proteines": st.column_config.NumberColumn("Protéines (g)", min_value=0.0, max_value=100.0, step=0.1, format="%.1f"),
                    "sel": st.column_config.NumberColumn("Sel (g)", min_value=0.0, max_value=100.0, step=0.01, format="%.2f"),
                    "nutriscore": st.column_config.SelectboxColumn("Nutri-Score", options=NUTRISCORES_VALIDES),
                    "ingredients": st.column_config.TextColumn("Ingrédients", width="large"),
                    "additifs": st.column_config.TextColumn("Additifs", width="medium"),
                },
            )

            c_b1, c_b2, c_b3 = st.columns([2, 1, 1])
            with c_b1:
                if st.button("Enregistrer toutes les modifications du tableur", type="primary", width="stretch"):
                    ok, msg = synchroniser_catalogue_excel(admin_user, df_edite)
                    if ok:
                        st.cache_data.clear()
                        st.success(f"{msg} (Backup `.csv.bak` créé et action journalisée dans `audit_logs`).")
                        st.rerun()
                    else:
                        st.error(msg)
            with c_b2:
                st.download_button(
                    "Exporter en CSV",
                    data=df_edite.to_csv(index=False).encode("utf-8-sig"),
                    file_name="catalogue_nutriscan_edite.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with c_b3:
                if st.button("Annuler / Recharger", width="stretch"):
                    st.cache_data.clear()
                    st.rerun()

    # =================================================================
    # ONGLET 3 : PRODUITS SCANNÉS À INTÉGRER (TOP DEMANDE + ARCHIVAGE)
    # =================================================================
    with tab_scans_integ:
        with st.container(border=True):
            st.markdown("##### Priorités d'intégration & Produits scannés par les utilisateurs")
            st.caption(
                "Repérez les produits hors-catalogue les plus consultés par les utilisateurs pour les intégrer en priorité, "
                "ou archivez les captures inutilisables."
            )

            db = SessionLocal()
            try:
                eans_catalogue = set(df_base["code_ean"].tolist())
                tous_scans = db.query(Scan).order_by(Scan.date.desc()).limit(300).all()
                scans_candidats = [
                    s for s in tous_scans
                    if (not s.code_barres or s.code_barres not in eans_catalogue)
                    and (s.statut_audit or "") != "ARCHIVE"
                ]
            finally:
                db.close()

            if not scans_candidats:
                st.success("Aucun produit hors-catalogue en attente d'intégration.")
            else:
                lignes_brutes = [
                    {
                        "id": s.id,
                        "nom": (s.nom_produit or "").strip() or "Produit scanné",
                        "ean": (s.code_barres or "").strip() or "—",
                        "user_anon": anonymiser_user_id(s.user_id),
                        "confiance": s.confiance,
                    }
                    for s in scans_candidats
                ]
                df_raw_sc = pd.DataFrame(lignes_brutes)

                df_top = (
                    df_raw_sc.groupby(["nom", "ean"], as_index=False)
                    .agg(
                        Nb_Scans=("id", "count"),
                        Users_Uniques=("user_anon", "nunique"),
                        Confiance_Moy=("confiance", "mean"),
                    )
                    .sort_values(by=["Nb_Scans", "Users_Uniques"], ascending=False)
                )
                df_top["Priorité"] = df_top.apply(
                    lambda r: "Haute" if (r["Nb_Scans"] >= 2 or r["ean"] != "—") else "Normale",
                    axis=1,
                )
                df_top["Confiance_Moy"] = df_top["Confiance_Moy"].round(1)

                c_top_t, c_top_g = st.columns([3, 2])
                with c_top_t:
                    st.markdown("###### Top produits hors-catalogue consultés par les utilisateurs")
                    st.dataframe(
                        df_top[["nom", "ean", "Nb_Scans", "Users_Uniques", "Confiance_Moy", "Priorité"]].head(10),
                        width="stretch",
                        hide_index=True,
                    )
                with c_top_g:
                    df_chart = df_top.head(6).copy()
                    df_chart["label"] = df_chart.apply(
                        lambda r: f"{r['nom']} ({r['ean']})" if r["ean"] != "—" else f"{r['nom']}",
                        axis=1,
                    )
                    fig_top = px.bar(
                        df_chart, x="Nb_Scans", y="label", orientation="h",
                        color="Priorité",
                        color_discrete_map={"Haute": "#10b981", "Normale": "#38bdf8"},
                        text="Nb_Scans",
                    )
                    fig_top.update_layout(
                        height=220, margin=dict(l=5, r=10, t=5, b=5),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="", gridcolor="#1e293b", tickfont=dict(color="#94a3b8")),
                        yaxis=dict(title="", tickfont=dict(color="#f1f5f9", size=11)),
                        legend=dict(title="", orientation="h", y=-0.2, font=dict(color="#94a3b8")),
                    )
                    st.plotly_chart(fig_top, width="stretch", config={"displayModeBar": False})

                st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.07); margin: 12px 0;'>", unsafe_allow_html=True)

                df_sc = pd.DataFrame([
                    {
                        "ID Scan": s.id,
                        "Utilisateur": anonymiser_user_id(s.user_id),
                        "Date": s.date.strftime("%d/%m/%Y %H:%M") if s.date else "",
                        "Nom détecté": s.nom_produit or "Produit scanné",
                        "Code EAN": s.code_barres or "—",
                        "Classe IA": s.classe_ia or "—",
                        "Énergie": s.energie_kcal,
                        "Sucres": s.sucres_g,
                        "Sel": s.sel_g,
                        "Confiance %": s.confiance,
                        "Statut": s.statut_audit,
                    }
                    for s in scans_candidats
                ])
                st.dataframe(df_sc, width="stretch", hide_index=True)

                st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.07); margin: 14px 0;'>", unsafe_allow_html=True)

                opts_sc = {
                    f"Scan #{s.id} — {s.nom_produit or 'Produit scanné'} (EAN: {s.code_barres or 'Absent'} | {s.date.strftime('%d/%m %H:%M') if s.date else ''})": s
                    for s in scans_candidats
                }
                sc_lbl = st.selectbox("Sélectionner un scan à intégrer ou archiver :", list(opts_sc.keys()))
                scan_sel = opts_sc[sc_lbl]

                col_sc_img, col_sc_form = st.columns([2, 3])
                with col_sc_img:
                    if scan_sel.image_path and Path(scan_sel.image_path).exists():
                        if st.button("Afficher la photo du scan (Journalisé)", key=f"btn_img_cat_{scan_sel.id}", width="stretch"):
                            enregistrer_audit(admin_user.get("id"), "VIEW_SCAN_IMAGE", f"scan:{scan_sel.id}")
                            st.session_state[f"show_img_cat_{scan_sel.id}"] = True
                        if st.session_state.get(f"show_img_cat_{scan_sel.id}"):
                            st.image(scan_sel.image_path, caption=f"Scan #{scan_sel.id}", width=280)
                    else:
                        st.info("Aucune photo archivée pour ce scan.")

                    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                    if st.button("Ignorer / Archiver ce scan (ex: doublon ou échec)", key=f"btn_arch_{scan_sel.id}", width="stretch"):
                        db_a = SessionLocal()
                        try:
                            sc_a = db_a.query(Scan).filter(Scan.id == scan_sel.id).first()
                            if sc_a:
                                sc_a.statut_audit = "ARCHIVE"
                                db_a.commit()
                        finally:
                            db_a.close()
                        enregistrer_audit(admin_user.get("id"), "ARCHIVE_SCAN", f"scan:{scan_sel.id}")
                        st.info(f"Scan #{scan_sel.id} archivé.")
                        st.rerun()

                with col_sc_form:
                    with st.form(f"form_promote_scan_{scan_sel.id}"):
                        p_ean = st.text_input("Code EAN officiel (obligatoire) :", value=scan_sel.code_barres or "", placeholder="ex: 611...")
                        p_nom = st.text_input("Nom officiel du produit :", value="" if (scan_sel.nom_produit or "") == "Produit scanné" else (scan_sel.nom_produit or ""))
                        c_p1, c_p2 = st.columns(2)
                        with c_p1:
                            p_marque = st.text_input("Marque :", value=_deviner_marque("", scan_sel.nom_produit or ""))
                            fam_def = _normaliser_famille(scan_sel.classe_ia or "", scan_sel.nom_produit or "")
                            p_fam = st.selectbox("Famille :", FAMILLES_VALIDES, index=FAMILLES_VALIDES.index(fam_def))
                            p_ns = st.selectbox("Nutri-Score :", NUTRISCORES_VALIDES)
                            p_lip = st.number_input("Lipides (g) :", 0.0, 100.0, value=None, placeholder="Manquant")
                        with c_p2:
                            p_en = st.number_input("Énergie (kcal) :", 0.0, 950.0, value=_float_ou_none(scan_sel.energie_kcal), placeholder="Manquant")
                            p_suc = st.number_input("Sucres (g) :", 0.0, 100.0, value=_float_ou_none(scan_sel.sucres_g), placeholder="Manquant")
                            p_sel = st.number_input("Sel (g) :", 0.0, 100.0, value=_float_ou_none(scan_sel.sel_g), placeholder="Manquant")
                            p_prot = st.number_input("Protéines (g) :", 0.0, 100.0, value=None, placeholder="Manquant")
                        p_ing = st.text_area("Ingrédients (optionnel) :", value="")

                        if st.form_submit_button("Ajouter au Catalogue Officiel", type="primary", width="stretch"):
                            if not p_ean.strip() or not p_nom.strip():
                                st.error("Le code EAN et le nom du produit sont obligatoires pour entrer dans le catalogue.")
                            elif p_ean.strip() in eans_catalogue:
                                st.error(f"Le code EAN {p_ean.strip()} existe déjà dans le catalogue.")
                            else:
                                nouvelle_ligne = pd.DataFrame([{
                                    "code_ean": p_ean.strip(),
                                    "nom": p_nom.strip(),
                                    "marque": p_marque.strip(),
                                    "famille": p_fam,
                                    "energie": p_en,
                                    "lipides": p_lip,
                                    "sucres": p_suc,
                                    "proteines": p_prot,
                                    "sel": p_sel,
                                    "nutriscore": p_ns,
                                    "ingredients": p_ing.strip(),
                                    "additifs": "",
                                }])
                                df_augmente = pd.concat([df_base, nouvelle_ligne], ignore_index=True)
                                ok_p, msg_p = synchroniser_catalogue_excel(admin_user, df_augmente)
                                if ok_p:
                                    db2 = SessionLocal()
                                    try:
                                        prod_cree = db2.query(Product).filter(Product.code_ean == p_ean.strip()).first()
                                        sc_obj = db2.query(Scan).filter(Scan.id == scan_sel.id).first()
                                        if sc_obj:
                                            sc_obj.code_barres = p_ean.strip()
                                            sc_obj.nom_produit = p_nom.strip()
                                            sc_obj.product_id = prod_cree.id if prod_cree else None
                                            sc_obj.statut_audit = "OK"
                                            db2.commit()
                                    finally:
                                        db2.close()
                                    enregistrer_audit(admin_user.get("id"), "PROMOTE_SCAN_TO_CATALOG", f"scan:{scan_sel.id}->ean:{p_ean.strip()}")
                                    st.cache_data.clear()
                                    st.success(f"Produit « {p_nom.strip()} » ajouté au catalogue officiel !")
                                    st.rerun()
                                else:
                                    st.error(msg_p)

    # =================================================================
    # ONGLET 4 : QUEUE DE REMÉDIATION CIBLÉE + AUTO-COMPLÉTION OFF
    # =================================================================
    with tab_remed:
        with st.container(border=True):
            st.markdown("##### Taux de complétude par attribut")
            cols_j = st.columns(5)
            for idx, (lbl, col_n) in enumerate([
                ("Énergie", "energie"), ("Sucres", "sucres"), ("Sel", "sel"), ("Marques", "marque"), ("Ingrédients", "ingredients")
            ]):
                taux = (df_diag[col_n].astype(str).str.strip().ne("").sum() / total_p) if col_n in ("marque", "ingredients") else (df_diag[col_n].notna().sum() / total_p)
                with cols_j[idx]:
                    st.markdown(f"**{lbl}** : `{taux * 100:.1f}%`")
                    st.progress(float(min(1.0, max(0.0, taux))))

        df_anom = df_diag[df_diag["est_anormal"]].copy()
        if df_anom.empty:
            st.success("Aucune anomalie détectée dans le catalogue.")
        else:
            c_g, c_d = st.columns([2, 3])
            with c_g:
                opts = {f"{r['nom']} ({r['code_ean']}) — [{r['diagnostic']}]": r["code_ean"] for _, r in df_anom.iterrows()}
                choix = st.selectbox("Sélectionner une anomalie :", list(opts.keys()))
                ean_sel = opts[choix]
                row_sel = df_diag[df_diag["code_ean"] == ean_sel].iloc[0]

                with st.container(border=True):
                    st.markdown(f"**{row_sel['nom']}**")
                    st.caption(f"EAN : {row_sel['code_ean']} • {row_sel['origine']}")
                    st.error(f"Anomalie : {row_sel['diagnostic']}")

                    if st.button("Auto-compléter via Open Food Facts (EAN)", width="stretch"):
                        off_data = chercher_produit(ean_sel)
                        if off_data and off_data.get("nom") not in (None, "", "inconnu"):
                            st.session_state[f"off_prefill_{ean_sel}"] = off_data
                            st.success("Données récupérées depuis Open Food Facts ! Vérifiez et sauvegardez à droite.")
                        else:
                            st.warning("Produit introuvable sur Open Food Facts (ou hors-ligne).")

                    if st.button("Supprimer ce produit du catalogue", type="secondary", width="stretch"):
                        df_suppr = df_base[df_base["code_ean"] != ean_sel].copy()
                        ok_s, msg_s = synchroniser_catalogue_excel(admin_user, df_suppr)
                        if ok_s:
                            enregistrer_audit(admin_user.get("id"), "DELETE_PRODUCT", f"product:{ean_sel}")
                            st.warning(f"Produit {ean_sel} supprimé.")
                            st.rerun()
                        else:
                            st.error(msg_s)

            with c_d:
                prefill = st.session_state.get(f"off_prefill_{ean_sel}") or {}
                val_nom = prefill.get("nom") or ("" if row_sel["nom"] in ("Produit sans nom", ean_sel) else row_sel["nom"])
                val_marque = prefill.get("marque") or row_sel["marque"]
                val_ns = _normaliser_ns(prefill.get("nutriscore") or row_sel["nutriscore"])
                val_ing = prefill.get("ingredients") or row_sel["ingredients"]

                val_e = _float_ou_none(prefill.get("energie_kcal") if prefill.get("energie_kcal") not in (None, "inconnu") else row_sel["energie"])
                val_l = _float_ou_none(prefill.get("graisses_g") if prefill.get("graisses_g") not in (None, "inconnu") else row_sel["lipides"])
                val_su = _float_ou_none(prefill.get("sucres_g") if prefill.get("sucres_g") not in (None, "inconnu") else row_sel["sucres"])
                val_pr = _float_ou_none(prefill.get("proteines_g") if prefill.get("proteines_g") not in (None, "inconnu") else row_sel["proteines"])
                val_se = _float_ou_none(prefill.get("sel_g") if prefill.get("sel_g") not in (None, "inconnu") else row_sel["sel"])

                with st.form(f"form_remediation_unitaire_{ean_sel}"):
                    st.caption(f"Code EAN verrouillé : `{ean_sel}`")
                    n_nom = st.text_input("Nom du produit :", value=val_nom)
                    c_r1, c_r2 = st.columns(2)
                    with c_r1:
                        n_marque = st.text_input("Marque :", value=val_marque)
                        n_fam = st.selectbox("Famille :", FAMILLES_VALIDES, index=FAMILLES_VALIDES.index(row_sel["famille"]))
                        n_ns = st.selectbox("Nutri-Score :", NUTRISCORES_VALIDES, index=NUTRISCORES_VALIDES.index(val_ns))
                        n_l = st.number_input("Lipides (g) :", min_value=0.0, max_value=100.0, value=val_l, placeholder="Manquant")
                    with c_r2:
                        n_e = st.number_input("Énergie (kcal) :", min_value=0.0, max_value=950.0, value=val_e, placeholder="Manquant")
                        n_su = st.number_input("Sucres (g) :", min_value=0.0, max_value=100.0, value=val_su, placeholder="Manquant")
                        n_se = st.number_input("Sel (g) :", min_value=0.0, max_value=100.0, value=val_se, placeholder="Manquant")
                        n_pr = st.number_input("Protéines (g) :", min_value=0.0, max_value=100.0, value=val_pr, placeholder="Manquant")
                    n_ing = st.text_area("Ingrédients :", value=val_ing)

                    if st.form_submit_button("Sauvegarder la correction", type="primary", width="stretch"):
                        df_maj = df_base.copy()
                        mask = df_maj["code_ean"] == ean_sel
                        df_maj.loc[mask, "nom"] = n_nom.strip()
                        df_maj.loc[mask, "marque"] = n_marque.strip()
                        df_maj.loc[mask, "famille"] = n_fam
                        df_maj.loc[mask, "nutriscore"] = n_ns
                        df_maj.loc[mask, "energie"] = n_e
                        df_maj.loc[mask, "lipides"] = n_l
                        df_maj.loc[mask, "sucres"] = n_su
                        df_maj.loc[mask, "proteines"] = n_pr
                        df_maj.loc[mask, "sel"] = n_se
                        df_maj.loc[mask, "ingredients"] = n_ing.strip()
                        ok, msg = synchroniser_catalogue_excel(admin_user, df_maj)
                        if ok:
                            st.session_state.pop(f"off_prefill_{ean_sel}", None)
                            enregistrer_audit(admin_user.get("id"), "UPDATE_PRODUCT", f"product:{ean_sel}")
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
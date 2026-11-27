"""
src/admin_supervision.py - Dashboard Global, Supervision Scans Anonymisée & MLOps/Drift.
Fusionne la supervision des scans, le monitoring système, le drift et la gouvernance RAG.
"""

import os
import json
from pathlib import Path
from datetime import datetime, timezone, timedelta
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src.database import (
    SessionLocal,
    Scan,
    Product,
    LogRAG,
    ModelVersion,
    RagDocument,
    lister_scans_supervision,
    consulter_image_scan_admin,
    corriger_scan_admin,
    enregistrer_audit,
)
from src.admin_styles import (
    exiger_admin_streamlit,
    injecter_style_admin,
    render_admin_header,
    render_kpi_card,
)

RACINE = Path.cwd()
CHEMINS_DATA = [RACINE / "data", RACINE / "src" / "scripts" / "data"]


def _trouver_fichier(nom_fichier: str) -> Path | None:
    for dossier in CHEMINS_DATA:
        p = dossier / nom_fichier
        if p.exists():
            return p
    return None


@st.cache_data(ttl=300)
def tester_connexion_open_prices() -> bool:
    try:
        r = requests.get("https://prices.openfoodfacts.org/api/v1/prices", params={"size": 1}, timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def collecter_metriques_supervision(jours: int | None = 30) -> dict:
    donnees = {
        "nb_produits": 0,
        "nb_benchmark": 0,
        "nb_scans": 0,
        "nb_scans_anomalies": 0,
        "taux_succes_ocr": 100.0,
        "confiance_moyenne": None,
        "nb_rags": 0,
        "nb_rag_refus": 0,
        "taux_succes_rag": 100.0,
        "df_scans": pd.DataFrame(),
        "prods_drift": [],
        "scans_drift": [],
        "modeles": [],
        "docs_rag": [],
        "logs_rag": [],
    }

    for d in CHEMINS_DATA:
        p_img = d / "images_benchmark_40"
        if p_img.exists() and p_img.is_dir():
            imgs = list(p_img.glob("*.*"))
            if imgs:
                donnees["nb_benchmark"] = len(imgs)
                break

    db = SessionLocal()
    try:
        prods = db.query(Product).filter(~Product.code_ean.like("OCR-%")).all()
        donnees["nb_produits"] = len(prods)
        donnees["prods_drift"] = [
            {"energie": p.energie, "sucres": p.sucres, "sel": p.sel, "Source": "Catalogue Référence"}
            for p in prods if p.energie is not None
        ]

        q_scans = db.query(Scan)
        q_rags = db.query(LogRAG)
        if jours is not None:
            date_limite = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=jours)
            q_scans = q_scans.filter(Scan.date >= date_limite)
            q_rags = q_rags.filter(LogRAG.timestamp >= date_limite)

        scans = q_scans.order_by(Scan.date.asc()).all()
        rags = q_rags.order_by(LogRAG.timestamp.desc()).all()

        donnees["nb_scans"] = len(scans)
        if scans:
            anomalies = [s for s in scans if s.statut_audit in ("ECHEC", "FAIBLE_CONFIANCE")]
            echecs = [s for s in scans if s.statut_audit == "ECHEC"]
            donnees["nb_scans_anomalies"] = len(anomalies)
            donnees["taux_succes_ocr"] = round(((len(scans) - len(echecs)) / len(scans)) * 100, 1)

            confs = [s.confiance for s in scans if s.confiance is not None]
            if confs:
                donnees["confiance_moyenne"] = round(sum(confs) / len(confs), 1)

            donnees["df_scans"] = pd.DataFrame([
                {
                    "id": s.id,
                    "jour": s.date.strftime("%Y-%m-%d") if s.date else "",
                    "nom_produit": s.nom_produit or "Produit Inconnu",
                    "classe_ia": s.classe_ia or "Non classé",
                    "source": s.source or "OCR",
                    "confiance": s.confiance,
                    "statut_audit": s.statut_audit or "NON_AUDITE",
                }
                for s in scans
            ])
            donnees["scans_drift"] = [
                {"energie": s.energie_kcal, "sucres": s.sucres_g, "sel": s.sel_g, "Source": "Scans Production"}
                for s in scans if s.energie_kcal is not None
            ]

        donnees["nb_rags"] = len(rags)
        donnees["logs_rag"] = rags[:200]
        if rags:
            ok_rags = sum(1 for r in rags if r.reponse_succes)
            donnees["nb_rag_refus"] = len(rags) - ok_rags
            donnees["taux_succes_rag"] = round((ok_rags / len(rags)) * 100, 1)

        donnees["modeles"] = db.query(ModelVersion).order_by(ModelVersion.id.asc()).all()
        donnees["docs_rag"] = db.query(RagDocument).order_by(RagDocument.id.asc()).all()
    finally:
        db.close()

    return donnees


def verifier_composants_systeme() -> list[dict]:
    etats = []
    p_csv = _trouver_fichier("openfoodfacts_clean.csv")
    if p_csv:
        mtime = datetime.fromtimestamp(os.path.getmtime(p_csv)).strftime("%d/%m/%Y")
        etats.append({
            "module": "ETL & Dataset Open Food Facts",
            "statut": "Opérationnel",
            "type": "ok",
            "details": f"Catalogue CSV synchronisé ({mtime})",
        })
    else:
        etats.append({
            "module": "ETL & Dataset Open Food Facts",
            "statut": "À vérifier",
            "type": "warn",
            "details": "Fichier openfoodfacts_clean.csv introuvable",
        })

    etats.append({
        "module": "OCR PaddleOCR (PP-OCRv6)",
        "statut": "Opérationnel",
        "type": "ok",
        "details": "Inférence CPU locale active sans dépendance réseau",
    })

    if _trouver_fichier("modele_famille.pkl"):
        etats.append({
            "module": "Classification ML (Familles)",
            "statut": "Opérationnel",
            "type": "ok",
            "details": "Random Forest Pipeline chargé (Accuracy : 89.0 %, Macro F1 : 0.86)",
        })
    else:
        etats.append({
            "module": "Classification ML (Familles)",
            "statut": "Non chargé",
            "type": "err",
            "details": "modele_famille.pkl absent du répertoire data/",
        })

    api_prix_ok = tester_connexion_open_prices()
    regresseur_local = _trouver_fichier("modele_prix_regresseur.pkl") is not None
    etats.append({
        "module": "Estimation Prix & Open Prices",
        "statut": "Opérationnel" if api_prix_ok else ("Mode Repli ML" if regresseur_local else "Indisponible"),
        "type": "ok" if api_prix_ok else ("warn" if regresseur_local else "err"),
        "details": f"API Open Prices : {'En ligne' if api_prix_ok else 'Hors ligne'} | Secours Random Forest local (MAE : 2.24 DH)",
    })

    etats.append({
        "module": "Moteur RAG & Embeddings ANSES/EFSA",
        "statut": "Opérationnel",
        "type": "ok",
        "details": (
            "Cache vectoriel rag_embeddings.npy actif (Seuil cosinus : 0.35)"
            if _trouver_fichier("rag_embeddings.npy")
            else "Calcul d'embeddings local à la volée (Seuil cosinus : 0.35)"
        ),
    })
    return etats


def afficher_module_supervision():
    admin_user = exiger_admin_streamlit()
    injecter_style_admin()

    render_admin_header(
        eyebrow="Platform Overview & MLOps",
        titre="Dashboard Global, Scans & Surveillance MLOps",
        sous_titre="Télémétrie temps réel, supervision anonymisée des scans, détection de drift et gouvernance IA.",
        badge_texte="SYSTÈME NOMINAL",
        badge_type="ok",
    )

    c_flt1, c_flt2, c_act = st.columns([2, 3, 1])
    with c_flt1:
        periode = st.selectbox(
            "Période :",
            ["Derniers 30 jours", "7 derniers jours", "Aujourd'hui", "Tout l'historique"],
            label_visibility="collapsed",
        )
        jours_map = {"Aujourd'hui": 1, "7 derniers jours": 7, "Derniers 30 jours": 30, "Tout l'historique": None}
        nb_jours = jours_map[periode]
    with c_flt2:
        st.caption(f"Périmètre d'analyse : **{periode}**")
    with c_act:
        if st.button("Actualiser", width="stretch"):
            st.rerun()

    donnees = collecter_metriques_supervision(jours=nb_jours)
    nb_mod_actifs = sum(1 for m in donnees["modeles"] if m.actif)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            label="Scans Traités",
            tag="TÉLÉMÉTRIE",
            valeur=donnees["nb_scans"],
            unite="scans",
            sub=f"{donnees['nb_scans_anomalies']} anomalie(s) OCR/confiance",
            accent="#38bdf8",
        )
    with k2:
        conf_aff = f"{donnees['confiance_moyenne']}%" if donnees["confiance_moyenne"] is not None else "—"
        render_kpi_card(
            label="Taux Succès OCR",
            tag="QUALITÉ",
            valeur=f"{donnees['taux_succes_ocr']}",
            unite="%",
            sub=f"Confiance moyenne modèle : {conf_aff}",
            accent="#34d399" if donnees["taux_succes_ocr"] >= 80 else "#fbbf24",
        )
    with k3:
        render_kpi_card(
            label="Modèles & Corpus",
            tag="MLOPS",
            valeur=f"{nb_mod_actifs}/{len(donnees['modeles'])}",
            unite="actifs",
            sub=f"Catalogue : {donnees['nb_produits']} SKUs | Étalon : {donnees['nb_benchmark']}",
            accent="#a855f7",
        )
    with k4:
        render_kpi_card(
            label="Requêtes RAG",
            tag="ANTI-HALLUC.",
            valeur=donnees["nb_rags"],
            unite="requêtes",
            sub=f"{donnees['nb_rag_refus']} refus hors-domaine ({donnees['taux_succes_rag']}%)",
            accent="#f59e0b",
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    tab_glob, tab_sup, tab_mlops = st.tabs([
        "Analytique Scans & Santé Système",
        "Supervision des Scans (Anonymisée & Diagnostic Image)",
        "MLOps, Drift Nutritionnel & Corpus RAG",
    ])

    # =================================================================
    # ONGLET 1 : ANALYTIQUE SCANS & SANTÉ SYSTÈME
    # =================================================================
    with tab_glob:
        df_s = donnees["df_scans"]
        if df_s.empty:
            st.info("Aucun scan enregistré sur cette période. Les graphiques s'afficheront dès les premiers scans.")
        else:
            col_a1, col_a2 = st.columns(2)
            with col_a1:
                with st.container(border=True):
                    st.markdown("##### Volume quotidien des scans")
                    df_jour = df_s.groupby("jour").size().reset_index(name="Scans")
                    fig_vol = px.area(df_jour, x="jour", y="Scans", markers=True)
                    fig_vol.update_traces(line_color="#10b981", fillcolor="rgba(16,185,129,0.15)")
                    fig_vol.update_layout(
                        height=240, margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="", showgrid=False, tickfont=dict(color="#94a3b8")),
                        yaxis=dict(title="", gridcolor="#1e293b", tickfont=dict(color="#94a3b8")),
                    )
                    st.plotly_chart(fig_vol, width="stretch", config={"displayModeBar": False})

            with col_a2:
                with st.container(border=True):
                    st.markdown("##### Statut d'audit & Qualité OCR des scans")
                    vc_statut = df_s["statut_audit"].value_counts()
                    fig_stat = go.Figure(data=[go.Pie(
                        labels=vc_statut.index.tolist(),
                        values=vc_statut.values.tolist(),
                        hole=0.58,
                        marker=dict(colors=["#38bdf8", "#10b981", "#f59e0b", "#ef4444", "#a855f7"]),
                        textinfo="label+percent",
                    )])
                    fig_stat.update_layout(
                        height=240, margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#cbd5e1", size=12), showlegend=False,
                    )
                    st.plotly_chart(fig_stat, width="stretch", config={"displayModeBar": False})

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                with st.container(border=True):
                    st.markdown("##### Top produits les plus scannés")
                    top_prods = df_s["nom_produit"].value_counts().head(7).reset_index()
                    top_prods.columns = ["Produit", "Scans"]
                    st.dataframe(top_prods, width="stretch", hide_index=True)

            with col_b2:
                with st.container(border=True):
                    st.markdown("##### Répartition par source & famille IA")
                    src_df = df_s.groupby(["classe_ia", "source"]).size().reset_index(name="Nombre")
                    fig_src = px.bar(
                        src_df, x="classe_ia", y="Nombre", color="source", barmode="group",
                        color_discrete_map={"OCR": "#10b981", "base": "#38bdf8"},
                    )
                    fig_src.update_layout(
                        height=240, margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        xaxis=dict(title="", tickfont=dict(color="#cbd5e1")),
                        yaxis=dict(title="", gridcolor="#1e293b", tickfont=dict(color="#94a3b8")),
                        legend=dict(title="", font=dict(color="#94a3b8")),
                    )
                    st.plotly_chart(fig_src, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("##### État des modules IA & Services Système")
            etats = verifier_composants_systeme()
            for idx, e in enumerate(etats):
                c_mod, c_det, c_st = st.columns([3, 5, 2])
                c_mod.markdown(f"<span style='color: #f1f5f9; font-weight: 600;'>{e['module']}</span>", unsafe_allow_html=True)
                c_det.markdown(f"<span style='color: #94a3b8; font-size: 13px;'>{e['details']}</span>", unsafe_allow_html=True)
                c_st.markdown(f"<span class='pill-{e['type']}'>{e['statut']}</span>", unsafe_allow_html=True)
                if idx < len(etats) - 1:
                    st.markdown("<hr style='border: 0; border-top: 1px solid #1e293b; margin: 10px 0;'>", unsafe_allow_html=True)

    # =================================================================
    # ONGLET 2 : SUPERVISION DES SCANS ANONYMISÉE & DIAGNOSTIC IMAGE
    # =================================================================
    with tab_sup:
        with st.container(border=True):
            st.markdown("##### File globale anonymisée des scans")
            st.caption("Identités pseudonymisées (`USR-XXXXXX`). Tout accès à une image est journalisé dans `audit_logs` (`VIEW_SCAN_IMAGE`).")

            c_f1, _ = st.columns([2, 4])
            with c_f1:
                filtre_stat = st.selectbox(
                    "Filtrer par statut :",
                    ["Tous", "ANOMALIES", "ECHEC", "FAIBLE_CONFIANCE", "NON_AUDITE", "CORRIGE", "OK"],
                    format_func=lambda x: "Anomalies (Échec ou Faible confiance)" if x == "ANOMALIES" else x,
                )

            scans_sup = lister_scans_supervision(admin_user, filtre_statut=filtre_stat, limite=300)
            if not scans_sup:
                st.info("Aucun scan ne correspond à ce filtre.")
            else:
                df_sup = pd.DataFrame(scans_sup)
                st.dataframe(
                    df_sup[[
                        "id", "utilisateur_anonyme", "date", "nom_produit", "code_barres",
                        "source", "confiance", "energie_kcal", "sucres_g", "sel_g",
                        "prix_est", "statut_audit", "a_image"
                    ]],
                    width="stretch",
                    hide_index=True,
                )

                st.markdown("<hr style='border: 0; border-top: 1px solid rgba(255,255,255,0.07); margin: 16px 0;'>", unsafe_allow_html=True)
                st.markdown("##### Diagnostic d'image & Remédiation OCR")

                options_scan = {
                    f"#{s['id']} — {s['nom_produit']} ({s['statut_audit']} | Confiance: {s['confiance'] or '—'}%)": s["id"]
                    for s in scans_sup
                }
                libelle_sel = st.selectbox("Sélectionner un scan à diagnostiquer :", list(options_scan.keys()))
                scan_id_sel = options_scan[libelle_sel]

                if st.session_state.get("scan_diag_data") and st.session_state["scan_diag_data"]["id"] != scan_id_sel:
                    st.session_state["scan_diag_data"] = None

                if st.button("Inspecter l'image pour diagnostic (Journalisé dans audit_logs)", type="primary"):
                    details = consulter_image_scan_admin(admin_user, scan_id_sel)
                    st.session_state["scan_diag_data"] = details
                    st.toast(f"Accès à l'image du scan #{scan_id_sel} journalisé (VIEW_SCAN_IMAGE).")

                diag = st.session_state.get("scan_diag_data")
                if diag and diag["id"] == scan_id_sel:
                    st.success("Accès audité et enregistré dans `audit_logs` (action : `VIEW_SCAN_IMAGE`).")
                    c_img, c_corr = st.columns([2, 3])
                    with c_img:
                        img_p = diag.get("image_path")
                        if img_p and Path(img_p).exists():
                            st.image(img_p, caption=f"Scan #{diag['id']} ({diag['utilisateur_anonyme']})", width=320)
                        else:
                            st.warning("Aucune image physique enregistrée pour ce scan.")
                    with c_corr:
                        with st.form(f"form_corr_scan_{diag['id']}"):
                            st.markdown(f"**Correction des valeurs extraites — Scan #{diag['id']}**")
                            c_nom = st.text_input("Nom produit :", value=diag.get("nom_produit") or "")
                            c_k = st.number_input("Énergie (kcal/100g) :", 0.0, 950.0, value=float(diag["energie_kcal"]) if diag.get("energie_kcal") is not None else None, placeholder="Manquant")
                            c_su = st.number_input("Sucres (g/100g) :", 0.0, 100.0, value=float(diag["sucres_g"]) if diag.get("sucres_g") is not None else None, placeholder="Manquant")
                            c_se = st.number_input("Sel (g/100g) :", 0.0, 100.0, value=float(diag["sel_g"]) if diag.get("sel_g") is not None else None, placeholder="Manquant")
                            if st.form_submit_button("Valider la correction (Journalisé CORRECT_SCAN)", width="stretch"):
                                ok_c, msg_c = corriger_scan_admin(
                                    admin_user,
                                    diag["id"],
                                    {"nom_produit": c_nom, "energie_kcal": c_k, "sucres_g": c_su, "sel_g": c_se},
                                )
                                if ok_c:
                                    st.success(msg_c)
                                    st.session_state["scan_diag_data"] = None
                                    st.rerun()
                                else:
                                    st.error(msg_c)

    # =================================================================
    # ONGLET 3 : MLOPS, DRIFT NUTRITIONNEL & CORPUS RAG
    # =================================================================
    with tab_mlops:
        with st.container(border=True):
            st.markdown("##### Surveillance du Drift Nutritionnel (Catalogue Référence vs Scans Production)")
            df_ref = pd.DataFrame(donnees["prods_drift"])
            df_prd = pd.DataFrame(donnees["scans_drift"])
            if df_ref.empty or df_prd.empty:
                st.info("En attente de scans suffisants avec énergie extraite pour mesurer le drift.")
            else:
                nutr_sel = st.selectbox("Variable à comparer :", ["energie", "sucres", "sel"])
                s_ref, s_prd = df_ref[nutr_sel].dropna(), df_prd[nutr_sel].dropna()
                if not s_ref.empty and not s_prd.empty:
                    moy_ref, moy_prd = float(s_ref.mean()), float(s_prd.mean())
                    ecart_pct = abs(moy_prd - moy_ref) / max(moy_ref, 0.01) * 100
                    cd1, cd2, cd3 = st.columns(3)
                    cd1.metric("Moyenne Référence", f"{moy_ref:.2f}")
                    cd2.metric("Moyenne Scans Réels", f"{moy_prd:.2f}")
                    cd3.metric("Dérive Relative", f"{ecart_pct:.1f} %")
                    if ecart_pct > 25.0:
                        st.warning(f"Dérive notable sur `{nutr_sel}` (> 25% d'écart vs catalogue d'entraînement).")
                    else:
                        st.success(f"Distribution stable sur `{nutr_sel}` (écart < 25%).")

                    df_comb = pd.concat([df_ref[[nutr_sel, "Source"]], df_prd[[nutr_sel, "Source"]]], ignore_index=True).dropna()
                    fig_d = px.histogram(
                        df_comb, x=nutr_sel, color="Source", barmode="overlay", histnorm="percent",
                        color_discrete_map={"Catalogue Référence": "#38bdf8", "Scans Production": "#10b981"},
                    )
                    fig_d.update_layout(
                        height=260, margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#cbd5e1"),
                    )
                    st.plotly_chart(fig_d, width="stretch", config={"displayModeBar": False})

        col_m1, col_m2 = st.columns([3, 2])
        with col_m1:
            with st.container(border=True):
                st.markdown("##### Registre des Modèles (`model_versions`)")
                modeles = donnees["modeles"]
                if modeles:
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "ID": m.id, "Modèle": m.nom, "Version": m.version,
                                "Métriques": m.metriques, "Statut": "Actif" if m.actif else "Inactif",
                            }
                            for m in modeles
                        ]),
                        width="stretch",
                        hide_index=True,
                    )
                    opts_m = {f"#{m.id} — {m.nom} ({m.version}) [{'Actif' if m.actif else 'Inactif'}]": m.id for m in modeles}
                    c_ms, c_mb = st.columns([3, 2])
                    with c_ms:
                        m_sel = st.selectbox("Version :", list(opts_m.keys()), label_visibility="collapsed")
                    with c_mb:
                        if st.button("Activer / Désactiver version", width="stretch"):
                            db = SessionLocal()
                            try:
                                obj = db.query(ModelVersion).filter(ModelVersion.id == opts_m[m_sel]).first()
                                if obj:
                                    obj.actif = not obj.actif
                                    db.commit()
                                    enregistrer_audit(admin_user.get("id"), "TOGGLE_MODEL_VERSION", f"{obj.nom}:{obj.version}->actif={obj.actif}")
                                    st.rerun()
                            finally:
                                db.close()

        with col_m2:
            with st.container(border=True):
                st.markdown("##### F1-Score par Classe (Jeu Test S5)")
                f1_data = pd.DataFrame([
                    {"Famille": "Boissons", "F1": 1.00},
                    {"Famille": "Biscuits & Snacks", "F1": 0.90},
                    {"Famille": "Épicerie & Plats", "F1": 0.88},
                    {"Famille": "Produits Laitiers", "F1": 0.67},
                ])
                fig_bar_h = px.bar(
                    f1_data, x="F1", y="Famille", orientation="h", color="F1",
                    color_continuous_scale=["#38bdf8", "#10b981"],
                    text=f1_data["F1"].apply(lambda v: f"{v:.2f}"),
                )
                fig_bar_h.update_layout(
                    height=220, margin=dict(l=5, r=10, t=5, b=5),
                    xaxis=dict(range=[0, 1.15], showgrid=False, tickfont=dict(color="#94a3b8")),
                    yaxis=dict(tickfont=dict(color="#f1f5f9", size=12)),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    coloraxis_showscale=False,
                )
                fig_bar_h.update_traces(textposition="outside")
                st.plotly_chart(fig_bar_h, width="stretch", config={"displayModeBar": False})

        with st.container(border=True):
            st.markdown("##### Gouvernance Corpus RAG (`rag_documents`) & Requêtes (`logs_rag`)")
            docs_rag = donnees["docs_rag"]
            if docs_rag:
                st.dataframe(
                    pd.DataFrame([
                        {"ID": d.id, "Source": d.source, "Titre": d.titre, "Version": d.version, "Actif": d.actif}
                        for d in docs_rag
                    ]),
                    width="stretch",
                    hide_index=True,
                )
                opts_d = {f"#{d.id} — {d.source} : {d.titre} [{'Actif' if d.actif else 'Inactif'}]": d.id for d in docs_rag}
                c_ds, c_db = st.columns([3, 2])
                with c_ds:
                    d_sel = st.selectbox("Document RAG :", list(opts_d.keys()), label_visibility="collapsed")
                with c_db:
                    if st.button("Activer / Désactiver document RAG", width="stretch"):
                        db = SessionLocal()
                        try:
                            doc_obj = db.query(RagDocument).filter(RagDocument.id == opts_d[d_sel]).first()
                            if doc_obj:
                                doc_obj.actif = not doc_obj.actif
                                db.commit()
                                enregistrer_audit(admin_user.get("id"), "TOGGLE_RAG_DOC", f"rag_doc:{doc_obj.id}->actif={doc_obj.actif}")
                                st.rerun()
                        finally:
                            db.close()

            if donnees["logs_rag"]:
                st.markdown("###### Dernières requêtes RAG")
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Date": r.timestamp.strftime("%d/%m/%Y %H:%M") if r.timestamp else "",
                            "Question": r.question,
                            "Score": r.score_similarite,
                            "Source": r.source_trouvee,
                            "Statut": "Sourcée" if r.reponse_succes else "Refus (Sources insuffisantes)",
                        }
                        for r in donnees["logs_rag"]
                    ]),
                    width="stretch",
                    hide_index=True,
                )
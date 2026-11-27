"""
src/admin_styles.py - Design System Desktop "Obsidian Enterprise" & Garde-fou RBAC Admin.
Partagé par tous les modules d'administration Streamlit.
"""

import html
import streamlit as st


CSS_ADMIN_OBSIDIAN = """
<style>
.stApp {
    background-color: #06090e !important;
    color: #f1f5f9 !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
}
.admin-header {
    background: linear-gradient(180deg, #0d131f 0%, #090e17 100%);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 20px 26px;
    margin-bottom: 22px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
}
.admin-eyebrow {
    font-size: 11px;
    font-weight: 700;
    color: #10b981;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.admin-title {
    font-size: 23px;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
    letter-spacing: -0.02em;
}
.admin-subtitle {
    font-size: 13px;
    color: #64748b;
    margin-top: 4px;
}
.section-card {
    background-color: #0d131f;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 12px;
    padding: 18px 22px;
    margin-bottom: 18px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.3);
}
.section-title {
    font-size: 15px;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 6px;
    letter-spacing: -0.01em;
}
.kpi-card {
    background: #0d131f;
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    min-height: 118px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.pill-ok {
    background: rgba(16, 185, 129, 0.10);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.35);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    display: inline-block;
}
.pill-warn {
    background: rgba(245, 158, 11, 0.10);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.35);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    display: inline-block;
}
.pill-err {
    background: rgba(239, 68, 68, 0.10);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.35);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    display: inline-block;
}
.pill-info {
    background: rgba(56, 189, 248, 0.10);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    display: inline-block;
}
</style>
"""


def exiger_admin_streamlit() -> dict:
    """Vérifie strictement que l'utilisateur connecté est ADMIN ; bloque sinon."""
    from src.database import verifier_est_admin

    user = st.session_state.get("user_connecte")
    try:
        verifier_est_admin(user)
    except PermissionError as exc:
        st.error(str(exc))
        st.stop()
    return user


def injecter_style_admin():
    st.markdown(CSS_ADMIN_OBSIDIAN, unsafe_allow_html=True)


def render_admin_header(eyebrow: str, titre: str, sous_titre: str, badge_texte: str, badge_type: str = "ok"):
    classe_pill = f"pill-{badge_type}" if badge_type in {"ok", "warn", "err", "info"} else "pill-ok"
    st.markdown(
        f"""
        <div class="admin-header">
            <div>
                <div class="admin-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="admin-title">{html.escape(titre)}</h1>
                <div class="admin-subtitle">{html.escape(sous_titre)}</div>
            </div>
            <div>
                <span class="{classe_pill}">{html.escape(badge_texte)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, tag: str, valeur, unite: str, sub: str, accent: str = "#10b981"):
    st.markdown(
        f"""
        <div class="kpi-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="font-size: 11px; font-weight: 700; color: #64748b; letter-spacing: 0.08em; text-transform: uppercase;">{html.escape(label)}</span>
                <span style="font-size: 10.5px; font-weight: 600; color: {accent}; background: rgba(255,255,255,0.04); padding: 2px 7px; border-radius: 4px; border: 1px solid rgba(255,255,255,0.1);">{html.escape(tag)}</span>
            </div>
            <div style="margin: 10px 0 4px 0;">
                <span style="font-size: 28px; font-weight: 700; color: #f8fafc; letter-spacing: -0.03em; line-height: 1;">{html.escape(str(valeur))}</span>
                <span style="font-size: 12.5px; font-weight: 500; color: #64748b; margin-left: 4px;">{html.escape(unite)}</span>
            </div>
            <div style="font-size: 12px; color: #475569; font-weight: 500;">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
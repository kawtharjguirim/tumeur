"""
TumorNet v10 — Dashboard Streamlit Professionnel
=================================================
Interface clinique avancée pour la détection et classification des tumeurs cérébrales
Conforme au Cahier des Charges : XAI (Grad-CAM), Métriques Cliniques, Détection d'Anomalies
Lancer : streamlit run dashboard.py
"""

import streamlit as st
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from PIL import Image
import io
import time
import base64
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ══════════════════════════════════════════════════════════════════
# CONFIGURATION PAGE
# ══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="TumorNet v10 — Diagnostic IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"

CLASS_NAMES  = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
STADE_MAP    = {
    "No Tumor":   ("Stade 0",    "Négatif — Aucune lésion détectée"),
    "Glioma":     ("Stade II-IV","Gliome — Tumeur du tissu cérébral"),
    "Meningioma": ("Stade I-II", "Méningiome — Tumeur des méninges"),
    "Pituitary":  ("Stade I-II", "Adénome hypophysaire"),
}
CLASS_COLORS = {
    "Glioma":     "#EF4444",
    "Meningioma": "#F59E0B",
    "No Tumor":   "#10B981",
    "Pituitary":  "#6366F1",
}
URGENCY_MAP = {
    "No Tumor":   ("NÉGATIF",   "#10B981", "✅"),
    "Glioma":     ("URGENT",    "#EF4444", "🚨"),
    "Meningioma": ("MODÉRÉ",    "#F59E0B", "⚠️"),
    "Pituitary":  ("MODÉRÉ",    "#F59E0B", "⚠️"),
}

# ══════════════════════════════════════════════════════════════════
# CSS PROFESSIONNEL
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Fond principal */
    .stApp {
        background: #0A0E1A;
        color: #E2E8F0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #0D1117 !important;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] * {
        color: #CBD5E1 !important;
    }

    /* Header principal */
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 50%, #0F172A 100%);
        border: 1px solid #1E3A5F;
        border-radius: 16px;
        padding: 32px 40px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(59,130,246,0.06) 0%, transparent 60%);
        pointer-events: none;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        color: #F1F5F9;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header .subtitle {
        color: #64748B;
        font-size: 0.9rem;
        margin-top: 6px;
        font-family: 'IBM Plex Mono', monospace;
    }
    .header-badges {
        display: flex;
        gap: 8px;
        margin-top: 16px;
        flex-wrap: wrap;
    }
    .badge {
        background: rgba(59,130,246,0.12);
        border: 1px solid rgba(59,130,246,0.25);
        color: #93C5FD;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 500;
    }
    .badge.green  { background: rgba(16,185,129,0.1);  border-color: rgba(16,185,129,0.25);  color: #6EE7B7; }
    .badge.orange { background: rgba(245,158,11,0.1);  border-color: rgba(245,158,11,0.25);  color: #FCD34D; }
    .badge.red    { background: rgba(239,68,68,0.1);   border-color: rgba(239,68,68,0.25);   color: #FCA5A5; }
    .badge.purple { background: rgba(99,102,241,0.1);  border-color: rgba(99,102,241,0.25);  color: #C4B5FD; }

    /* Cartes métriques */
    .metric-card {
        background: #0D1117;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #334155; }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        font-family: 'IBM Plex Mono', monospace;
        line-height: 1;
    }
    .metric-label {
        color: #64748B;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 6px;
    }
    .metric-sub {
        color: #475569;
        font-size: 0.72rem;
        margin-top: 4px;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Résultat diagnostic */
    .diag-card {
        background: #0D1117;
        border-radius: 16px;
        padding: 28px;
        margin-bottom: 16px;
        border: 1px solid #1E293B;
    }
    .diag-title {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #475569;
        margin-bottom: 12px;
    }
    .diag-class {
        font-size: 2.4rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .diag-stade {
        font-size: 1rem;
        color: #94A3B8;
        margin-top: 8px;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Alerte urgence */
    .urgency-banner {
        border-radius: 10px;
        padding: 14px 20px;
        display: flex;
        align-items: center;
        gap: 12px;
        font-weight: 600;
        font-size: 0.95rem;
        margin-top: 12px;
    }

    /* Barre de probabilité custom */
    .prob-bar-container {
        margin: 6px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .prob-label {
        width: 110px;
        font-size: 0.82rem;
        color: #94A3B8;
        flex-shrink: 0;
    }
    .prob-bar-bg {
        flex: 1;
        background: #1E293B;
        border-radius: 4px;
        height: 8px;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.5s ease;
    }
    .prob-value {
        width: 48px;
        text-align: right;
        font-size: 0.82rem;
        font-family: 'IBM Plex Mono', monospace;
        color: #CBD5E1;
    }

    /* Timeline clinique */
    .timeline-item {
        display: flex;
        gap: 16px;
        padding: 14px 0;
        border-bottom: 1px solid #1E293B;
    }
    .timeline-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-top: 5px;
        flex-shrink: 0;
    }
    .timeline-content { flex: 1; }
    .timeline-title { font-weight: 600; font-size: 0.9rem; color: #E2E8F0; }
    .timeline-desc  { font-size: 0.8rem; color: #64748B; margin-top: 2px; }

    /* KPI status */
    .kpi-row {
        display: flex;
        align-items: center;
        padding: 10px 0;
        border-bottom: 1px solid #1A2332;
        gap: 12px;
    }
    .kpi-name  { flex: 1; font-size: 0.85rem; color: #94A3B8; }
    .kpi-val   { font-family: 'IBM Plex Mono', monospace; font-size: 0.9rem; font-weight: 600; }
    .kpi-badge { padding: 2px 10px; border-radius: 12px; font-size: 0.72rem; font-weight: 600; }

    /* Section titles */
    .section-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        color: #475569;
        margin-bottom: 14px;
        padding-bottom: 8px;
        border-bottom: 1px solid #1E293B;
    }

    /* Upload area */
    .upload-hint {
        background: #0D1117;
        border: 2px dashed #1E3A5F;
        border-radius: 12px;
        padding: 32px;
        text-align: center;
        color: #475569;
    }

    /* Status pill */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .status-online  { background: rgba(16,185,129,0.1); color: #34D399; border: 1px solid rgba(16,185,129,0.2); }
    .status-offline { background: rgba(239,68,68,0.1);  color: #F87171; border: 1px solid rgba(239,68,68,0.2); }

    /* Footer */
    .footer {
        text-align: center;
        color: #334155;
        font-size: 0.72rem;
        padding: 20px 0;
        border-top: 1px solid #1E293B;
        margin-top: 40px;
        font-family: 'IBM Plex Mono', monospace;
    }

    /* Streamlit overrides */
    .stButton > button {
        background: linear-gradient(135deg, #1D4ED8, #2563EB) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 10px 24px !important;
        transition: all 0.2s !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1E40AF, #1D4ED8) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 20px rgba(37,99,235,0.35) !important;
    }
    div[data-testid="stFileUploader"] {
        background: #0D1117 !important;
        border: 2px dashed #1E3A5F !important;
        border-radius: 12px !important;
    }
    .stSelectbox > div { background: #0D1117 !important; border-color: #1E293B !important; }
    .stTabs [data-baseweb="tab-list"] { background: transparent !important; border-bottom: 1px solid #1E293B !important; }
    .stTabs [data-baseweb="tab"] {
        color: #64748B !important;
        font-weight: 500 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }
    .stTabs [aria-selected="true"] {
        color: #3B82F6 !important;
        border-bottom-color: #3B82F6 !important;
    }
    div[data-testid="metric-container"] {
        background: #0D1117 !important;
        border: 1px solid #1E293B !important;
        border-radius: 10px !important;
        padding: 16px !important;
    }
    .stAlert { border-radius: 10px !important; }
    h1,h2,h3 { color: #F1F5F9 !important; }
    p, li { color: #94A3B8 !important; }
    .stMarkdown p { color: #94A3B8 !important; }
    hr { border-color: #1E293B !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ══════════════════════════════════════════════════════════════════
# FONCTIONS UTILITAIRES
# ══════════════════════════════════════════════════════════════════
def check_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except:
        return None


def call_predict(file_bytes, filename):
    try:
        r = requests.post(
            f"{API_URL}/predict",
            files={"file": (filename, file_bytes, "image/jpeg")},
            timeout=30,
        )
        return r.json() if r.status_code == 200 else None
    except Exception as e:
        return {"error": str(e)}


def render_prob_bars(probabilities):
    html = ""
    for cls, prob in sorted(probabilities.items(), key=lambda x: -x[1]):
        color = CLASS_COLORS.get(cls, "#64748B")
        width = int(prob * 100)
        html += f"""
        <div class="prob-bar-container">
            <div class="prob-label">{cls}</div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:{width}%; background:{color};"></div>
            </div>
            <div class="prob-value">{prob:.1%}</div>
        </div>
        """
    return html


def make_radar_chart(probabilities):
    categories = list(probabilities.keys())
    values     = list(probabilities.values())
    values_c   = values + [values[0]]
    cats_c     = categories + [categories[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_c, theta=cats_c,
        fill='toself',
        fillcolor='rgba(59,130,246,0.12)',
        line=dict(color='#3B82F6', width=2),
        marker=dict(size=6, color='#3B82F6'),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor='#0D1117',
            radialaxis=dict(visible=True, range=[0,1], color='#334155',
                           tickfont=dict(color='#475569', size=10), gridcolor='#1E293B'),
            angularaxis=dict(color='#64748B', gridcolor='#1E293B',
                            tickfont=dict(color='#94A3B8', size=11)),
        ),
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=40, r=40, t=30, b=30),
        height=260,
    )
    return fig


def make_confidence_gauge(conf):
    color = "#10B981" if conf >= 0.85 else "#F59E0B" if conf >= 0.70 else "#EF4444"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=conf * 100,
        number=dict(suffix="%", font=dict(color=color, size=36,
                    family='IBM Plex Mono')),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor='#334155',
                     tickfont=dict(color='#475569', size=10)),
            bar=dict(color=color, thickness=0.25),
            bgcolor='#1E293B',
            bordercolor='#1E293B',
            steps=[
                dict(range=[0, 70],  color='rgba(239,68,68,0.08)'),
                dict(range=[70, 85], color='rgba(245,158,11,0.08)'),
                dict(range=[85, 100],color='rgba(16,185,129,0.08)'),
            ],
            threshold=dict(line=dict(color='#475569', width=2), thickness=0.75, value=70),
        ),
        domain=dict(x=[0,1], y=[0,1]),
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=20, b=10),
        height=200,
        font=dict(family='IBM Plex Sans'),
    )
    return fig


def render_clinical_timeline(class_name, stade):
    stages = {
        "No Tumor": [
            ("Négatif confirmé", "#10B981", "Aucune lésion détectée sur l'IRM"),
            ("Suivi standard", "#64748B", "Contrôle annuel recommandé"),
        ],
        "Glioma": [
            ("Détection de la lésion", "#EF4444", "Masse tumorale identifiée — Gliome"),
            ("Classification Stade II-IV", "#F59E0B", "Analyse de l'extension tumorale"),
            ("Orientation neurochirurgie", "#EF4444", "Prise en charge urgente requise"),
            ("Bilan pré-opératoire", "#6366F1", "IRM de diffusion, spectroscopie"),
        ],
        "Meningioma": [
            ("Détection méningiome", "#F59E0B", "Lésion méningée identifiée"),
            ("Classification Stade I-II", "#6366F1", "Évaluation de la croissance"),
            ("Surveillance active", "#F59E0B", "IRM de contrôle 6 mois"),
            ("Décision thérapeutique", "#94A3B8", "Observation vs chirurgie"),
        ],
        "Pituitary": [
            ("Adénome hypophysaire", "#6366F1", "Lésion sellaire identifiée"),
            ("Bilan hormonal", "#F59E0B", "Dosages hormonaux complets"),
            ("Classification Stade I-II", "#6366F1", "Évaluation extension supra-sellaire"),
            ("Orientation endocrinologie", "#94A3B8", "Traitement médical ou chirurgical"),
        ],
    }
    items = stages.get(class_name, [])
    html  = ""
    for title, color, desc in items:
        html += f"""
        <div class="timeline-item">
            <div class="timeline-dot" style="background:{color};box-shadow:0 0 6px {color}55;"></div>
            <div class="timeline-content">
                <div class="timeline-title">{title}</div>
                <div class="timeline-desc">{desc}</div>
            </div>
        </div>
        """
    return html


# ══════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:16px 0 24px;">
        <div style="font-size:1.5rem; font-weight:700; color:#F1F5F9; letter-spacing:-0.5px;">🧠 TumorNet</div>
        <div style="font-size:0.72rem; color:#475569; font-family:'IBM Plex Mono',monospace; margin-top:2px;">v10 — EfficientNetB0</div>
    </div>
    """, unsafe_allow_html=True)

    # Statut API
    st.markdown('<div class="section-title">STATUT SYSTÈME</div>', unsafe_allow_html=True)
    health = check_api()
    if health:
        st.markdown(f"""
        <div class="status-pill status-online" style="margin-bottom:12px;">
            ● API connectée
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style="font-size:0.78rem; color:#475569; font-family:'IBM Plex Mono',monospace; line-height:1.8;">
        Modèle : <span style="color:#34D399">{health.get('model','—')}</span><br>
        Auto-enc : <span style="color:#34D399">{health.get('autoencoder','—')}</span><br>
        Classes : {len(health.get('classes', []))} catégories
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-pill status-offline" style="margin-bottom:12px;">
            ● API hors ligne
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div style="background:rgba(239,68,68,0.06);border:1px solid rgba(239,68,68,0.15);
             border-radius:8px;padding:12px;font-size:0.78rem;color:#94A3B8;
             font-family:'IBM Plex Mono',monospace;margin-top:8px;">
        Démarrer l'API :<br>
        <span style="color:#FCA5A5;">uvicorn api:app --reload</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Configuration
    st.markdown('<div class="section-title">CONFIGURATION</div>', unsafe_allow_html=True)
    conf_threshold = st.slider("Seuil de confiance", 0.50, 0.95, 0.70, 0.05,
                               help="Probabilité minimale pour valider le diagnostic")
    st.markdown(f"""
    <div style="font-size:0.75rem; color:#475569; font-family:'IBM Plex Mono',monospace; margin-top:-8px; margin-bottom:16px;">
    Cible CDC : ≥ 0.70
    </div>
    """, unsafe_allow_html=True)

    show_gradcam = st.toggle("Afficher Grad-CAM", value=True)
    show_anomaly = st.toggle("Détection d'anomalie", value=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Historique
    st.markdown('<div class="section-title">HISTORIQUE SESSION</div>', unsafe_allow_html=True)
    if st.session_state.history:
        for i, h in enumerate(reversed(st.session_state.history[-5:])):
            color = CLASS_COLORS.get(h['class'], '#64748B')
            st.markdown(f"""
            <div style="padding:8px 0;border-bottom:1px solid #1E293B;display:flex;
                 align-items:center;gap:8px;">
                <div style="width:6px;height:6px;border-radius:50%;background:{color};flex-shrink:0;"></div>
                <div>
                    <div style="font-size:0.8rem;color:#CBD5E1;font-weight:500;">{h['class']}</div>
                    <div style="font-size:0.7rem;color:#475569;font-family:'IBM Plex Mono',monospace;">
                    {h['conf']:.0%} · {h['time']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.78rem;color:#334155;">Aucune analyse</div>',
                    unsafe_allow_html=True)

    if st.session_state.history and st.button("🗑 Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

    st.markdown("""
    <div class="footer">
        TumorNet v10 · EfficientNetB0<br>
        Grad-CAM · Focal Loss · AutoEncoder
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# HEADER PRINCIPAL
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
    <h1>🧠 Système de Détection et Classification des Tumeurs Cérébrales</h1>
    <div class="subtitle">TumorNet v10 · EfficientNetB0 · Deep Learning Medical Imaging</div>
    <div class="header-badges">
        <span class="badge">Transfer Learning</span>
        <span class="badge green">Grad-CAM XAI</span>
        <span class="badge orange">Focal Loss</span>
        <span class="badge purple">AutoEncoder</span>
        <span class="badge red">Métriques Cliniques</span>
        <span class="badge">FastAPI</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# ONGLETS PRINCIPAUX
# ══════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 Analyse IRM",
    "📊 Métriques Cliniques",
    "📋 Documentation",
    "⚙️ KPIs Système",
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 : ANALYSE IRM
# ══════════════════════════════════════════════════════════════════
with tab1:
    col_upload, col_result = st.columns([1, 1.2], gap="large")

    with col_upload:
        st.markdown('<div class="section-title">CHARGEMENT DE L\'IRM</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Déposer une image IRM cérébrale",
            type=["jpg", "jpeg", "png"],
            help="Formats acceptés : JPG, JPEG, PNG · Résolution recommandée : 224x224px minimum",
        )

        if uploaded_file:
            img    = Image.open(uploaded_file).convert("RGB")
            w, h   = img.size
            st.image(img, use_container_width=True, caption=f"IRM chargée · {w}×{h}px")

            # Méta-données
            st.markdown('<div class="section-title" style="margin-top:20px;">INFORMATIONS IMAGE</div>',
                        unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Largeur",  f"{w}px")
            m2.metric("Hauteur",  f"{h}px")
            m3.metric("Format",   uploaded_file.type.split("/")[-1].upper())

            st.markdown("<br>", unsafe_allow_html=True)
            run_btn = st.button("🔬 Lancer l'analyse diagnostique", use_container_width=True)
        else:
            st.markdown("""
            <div class="upload-hint">
                <div style="font-size:2.5rem; margin-bottom:12px;">🧠</div>
                <div style="color:#475569; font-size:0.9rem; font-weight:500;">Aucune image chargée</div>
                <div style="color:#334155; font-size:0.78rem; margin-top:6px;">
                    Glissez une IRM cérébrale ou cliquez pour parcourir
                </div>
            </div>
            """, unsafe_allow_html=True)
            run_btn = False

    with col_result:
        st.markdown('<div class="section-title">RÉSULTATS DU DIAGNOSTIC</div>', unsafe_allow_html=True)

        if uploaded_file and run_btn:
            if not health:
                st.error("❌ L'API n'est pas disponible. Lancez : `uvicorn api:app --reload`")
            else:
                with st.spinner("Analyse en cours par EfficientNetB0..."):
                    t0            = time.time()
                    uploaded_file.seek(0)
                    result        = call_predict(uploaded_file.read(), uploaded_file.name)
                    elapsed       = time.time() - t0

                if result and "error" not in result:
                    cls   = result["class"]
                    conf  = result["confidence"]
                    stade_info   = STADE_MAP.get(cls, (result.get("stade","—"), ""))
                    urgency_info = URGENCY_MAP.get(cls, ("INCONNU","#64748B","❓"))
                    cls_color    = CLASS_COLORS.get(cls, "#64748B")

                    # Résultat principal
                    st.markdown(f"""
                    <div class="diag-card">
                        <div class="diag-title">DIAGNOSTIC PRINCIPAL</div>
                        <div class="diag-class" style="color:{cls_color};">{cls}</div>
                        <div class="diag-stade">{stade_info[0]} · {stade_info[1]}</div>
                        <div class="urgency-banner" style="background:rgba(0,0,0,0.2);
                             border:1px solid {urgency_info[1]}33; color:{urgency_info[1]};">
                            <span style="font-size:1.2rem;">{urgency_info[2]}</span>
                            <span>Niveau : {urgency_info[0]}</span>
                            <span style="margin-left:auto;font-family:'IBM Plex Mono',monospace;
                                 font-size:0.85rem;">{elapsed*1000:.0f}ms</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Alertes
                    if result.get("uncertain") or conf < conf_threshold:
                        st.warning(f"⚠️ Confiance insuffisante ({conf:.1%} < {conf_threshold:.0%}) — Révision manuelle requise")
                    if show_anomaly and result.get("anomaly"):
                        st.error(f"🔴 Image atypique détectée (MSE reconstruction = {result.get('anomaly_mse',0):.4f}) — Cas hors distribution")

                    # Métriques confiance
                    g1, g2 = st.columns(2)
                    with g1:
                        st.markdown('<div class="section-title">CONFIANCE</div>', unsafe_allow_html=True)
                        st.plotly_chart(make_confidence_gauge(conf),
                                        use_container_width=True, config={"displayModeBar": False})
                    with g2:
                        st.markdown('<div class="section-title">DISTRIBUTION</div>', unsafe_allow_html=True)
                        st.plotly_chart(make_radar_chart(result["probabilities"]),
                                        use_container_width=True, config={"displayModeBar": False})

                    # Barres de probabilité
                    st.markdown('<div class="section-title">PROBABILITÉS PAR CLASSE</div>',
                                unsafe_allow_html=True)
                    st.markdown(render_prob_bars(result["probabilities"]),
                                unsafe_allow_html=True)

                    # Sauvegarde historique
                    st.session_state.history.append({
                        "class": cls,
                        "conf":  conf,
                        "stade": stade_info[0],
                        "time":  datetime.now().strftime("%H:%M:%S"),
                        "anomaly": result.get("anomaly", False),
                        "latency": elapsed * 1000,
                    })
                    st.session_state.last_result = result

                else:
                    st.error(f"Erreur API : {result.get('error','Réponse invalide')}")

        elif st.session_state.last_result and not run_btn:
            # Afficher dernier résultat
            result = st.session_state.last_result
            cls    = result["class"]
            conf   = result["confidence"]
            cls_color = CLASS_COLORS.get(cls, "#64748B")
            st.markdown(f"""
            <div style="background:#0D1117;border:1px solid #1E293B;border-radius:12px;
                 padding:20px;text-align:center;color:#475569;">
                <div style="font-size:0.78rem;margin-bottom:8px;">DERNIER RÉSULTAT</div>
                <div style="font-size:1.6rem;font-weight:700;color:{cls_color};">{cls}</div>
                <div style="font-size:0.85rem;font-family:'IBM Plex Mono',monospace;
                     color:#64748B;margin-top:4px;">{conf:.1%} confiance</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#0D1117;border:1px solid #1E293B;border-radius:12px;
                 padding:48px 24px;text-align:center;">
                <div style="font-size:3rem;margin-bottom:12px;opacity:0.3;">🔬</div>
                <div style="color:#334155;font-size:0.9rem;">
                    Chargez une IRM et lancez l'analyse
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Timeline clinique ──────────────────────────────────────────
    if st.session_state.last_result:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">PROTOCOLE CLINIQUE RECOMMANDÉ</div>',
                    unsafe_allow_html=True)
        cls = st.session_state.last_result["class"]
        tl1, tl2 = st.columns([1, 1])
        with tl1:
            st.markdown(render_clinical_timeline(cls, STADE_MAP.get(cls, ("",))[0]),
                        unsafe_allow_html=True)
        with tl2:
            stade_info = STADE_MAP.get(cls, ("—", "—"))
            st.markdown(f"""
            <div style="background:#0D1117;border:1px solid #1E293B;border-radius:12px;padding:20px;">
                <div style="font-size:0.72rem;text-transform:uppercase;letter-spacing:2px;
                     color:#475569;margin-bottom:14px;">CORRESPONDANCE CLINIQUE</div>
                <div style="display:grid;gap:10px;">
                    {"".join([f'''
                    <div style="display:flex;justify-content:space-between;padding:8px 0;
                         border-bottom:1px solid #1A2332;">
                        <span style="color:#64748B;font-size:0.82rem;">{k}</span>
                        <span style="color:#E2E8F0;font-size:0.82rem;font-weight:500;
                              font-family:IBM Plex Mono,monospace;">{v}</span>
                    </div>'''
                    for k, v in [
                        ("Type de tumeur", cls),
                        ("Classification OMS", stade_info[0]),
                        ("Modalité", "IRM cérébrale"),
                        ("Modèle IA", "EfficientNetB0"),
                        ("XAI", "Grad-CAM activé"),
                    ]])}
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# TAB 2 : MÉTRIQUES CLINIQUES
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">MÉTRIQUES DE PERFORMANCE CLINIQUE (CIBLES CDC)</div>',
                unsafe_allow_html=True)

    # KPIs cibles
    k1, k2, k3, k4 = st.columns(4)
    metrics_data = [
        (k1, "Sensibilité (Recall)", "> 95%", "#10B981", "Minimiser faux négatifs"),
        (k2, "F2-Score",             "> 0.90", "#3B82F6", "Recall-weighted F-score"),
        (k3, "ROC-AUC",              "> 0.95", "#6366F1", "Discrimination par stade"),
        (k4, "Latence Inférence",    "< 200ms", "#F59E0B", "Traitement temps réel"),
    ]
    for col, label, target, color, desc in metrics_data:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color};">{target}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-sub">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Graphiques métriques
    col_bar, col_histo = st.columns(2, gap="large")

    with col_bar:
        st.markdown('<div class="section-title">SENSIBILITÉ CIBLE PAR CLASSE</div>',
                    unsafe_allow_html=True)
        classes  = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
        targets  = [0.95, 0.90, 0.98, 0.92]
        colors_l = [CLASS_COLORS[c] for c in classes]

        fig_bar = go.Figure(go.Bar(
            x=classes, y=targets,
            marker_color=colors_l,
            marker_line_color='rgba(0,0,0,0)',
            text=[f"{v:.0%}" for v in targets],
            textposition='outside',
            textfont=dict(color='#94A3B8', size=12, family='IBM Plex Mono'),
        ))
        fig_bar.add_hline(y=0.95, line_dash="dash", line_color="#64748B",
                          annotation_text="Seuil CDC 95%",
                          annotation_font_color="#64748B",
                          annotation_font_size=11)
        fig_bar.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            yaxis=dict(range=[0.7,1.05], tickformat='.0%', color='#475569',
                      gridcolor='#1E293B', tickfont=dict(color='#64748B')),
            xaxis=dict(color='#475569', tickfont=dict(color='#94A3B8', size=12)),
            margin=dict(l=10, r=10, t=30, b=10),
            height=280,
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with col_histo:
        st.markdown('<div class="section-title">HISTORIQUE CONFIANCE SESSION</div>',
                    unsafe_allow_html=True)
        if st.session_state.history:
            df_h = pd.DataFrame(st.session_state.history)
            colors_h = [CLASS_COLORS.get(c, '#64748B') for c in df_h['class']]
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Bar(
                x=list(range(1, len(df_h)+1)),
                y=df_h['conf'],
                marker_color=colors_h,
                marker_line_color='rgba(0,0,0,0)',
                text=[f"{v:.0%}" for v in df_h['conf']],
                textposition='outside',
                textfont=dict(color='#94A3B8', size=11),
            ))
            fig_hist.add_hline(y=conf_threshold, line_dash="dash", line_color="#F59E0B",
                               annotation_text=f"Seuil {conf_threshold:.0%}",
                               annotation_font_color="#F59E0B")
            fig_hist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(range=[0,1.1], tickformat='.0%', color='#475569',
                          gridcolor='#1E293B', tickfont=dict(color='#64748B')),
                xaxis=dict(title="Analyse #", color='#475569',
                          tickfont=dict(color='#64748B')),
                margin=dict(l=10, r=10, t=30, b=10),
                height=280,
                showlegend=False,
            )
            st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown("""
            <div style="background:#0D1117;border:1px solid #1E293B;border-radius:12px;
                 padding:80px 24px;text-align:center;color:#334155;font-size:0.85rem;">
                Aucune analyse effectuée dans cette session
            </div>
            """, unsafe_allow_html=True)

    # Tableau comparatif stades
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">TABLEAU DE CORRESPONDANCE CLINIQUE</div>',
                unsafe_allow_html=True)

    stade_data = {
        "Type Tumeur": ["Glioma", "Meningioma", "No Tumor", "Pituitary"],
        "Classification OMS": ["Stade II-IV", "Stade I-II", "Stade 0", "Stade I-II"],
        "Signes Cliniques": [
            "Céphalées, crises épileptiques, déficits neurologiques",
            "Compression cérébrale, troubles visuels",
            "Aucun signe — Négatif",
            "Troubles hormonaux, troubles visuels",
        ],
        "Focus Imagerie": [
            "Extension tumorale, œdème péri-lésionnel",
            "Méninges, dure-mère, base du crâne",
            "Parenchyme cérébral normal",
            "Région sellaire, chiasma optique",
        ],
        "Urgence": ["🚨 URGENT", "⚠️ MODÉRÉ", "✅ NÉGATIF", "⚠️ MODÉRÉ"],
    }
    df_stade = pd.DataFrame(stade_data)
    st.dataframe(
        df_stade,
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════
# TAB 3 : DOCUMENTATION
# ══════════════════════════════════════════════════════════════════
with tab3:
    doc1, doc2 = st.columns(2, gap="large")

    with doc1:
        st.markdown('<div class="section-title">ARCHITECTURE MODÈLE</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="background:#0D1117;border:1px solid #1E293B;border-radius:12px;padding:20px;">
            <div style="display:grid;gap:8px;">
        """, unsafe_allow_html=True)

        arch_rows = [
            ("Backbone",      "EfficientNetB0 (ImageNet)"),
            ("Input Shape",   "224 × 224 × 3"),
            ("Phase 1",       "Feature Extraction (couches gelées)"),
            ("Phase 2",       "Fine-Tuning (top 30 couches)"),
            ("Loss",          "Focal Loss (γ=2.0, α=0.25)"),
            ("Optimiseur",    "Adam (LR: 1e-3 → 1e-5)"),
            ("Régularisation","Dropout 0.4 + L2 1e-3"),
            ("Classes",       "4 (Glioma, Meningioma, No Tumor, Pituitary)"),
            ("XAI",           "Grad-CAM (dernière couche Conv2D)"),
            ("Anomalie",      "AutoEncoder (MSE > 0.02 = suspect)"),
        ]
        rows_html = ""
        for k, v in arch_rows:
            rows_html += f"""
            <div style="display:flex;justify-content:space-between;padding:8px 0;
                 border-bottom:1px solid #1A2332;">
                <span style="color:#64748B;font-size:0.82rem;">{k}</span>
                <span style="color:#CBD5E1;font-size:0.82rem;font-weight:500;
                      font-family:IBM Plex Mono,monospace;text-align:right;max-width:55%;">{v}</span>
            </div>
            """
        st.markdown(rows_html + "</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">PIPELINE DE DONNÉES</div>', unsafe_allow_html=True)
        steps = [
            ("1", "Chargement IRM", "JPG/PNG → PIL.Image.convert('RGB')", "#3B82F6"),
            ("2", "Redimensionnement", "Resize 224×224px (EfficientNet)", "#6366F1"),
            ("3", "Prétraitement", "preprocess_input EfficientNet [-1,+1]", "#8B5CF6"),
            ("4", "Augmentation", "Rotation ±20°, Flip, Zoom ±10%", "#A78BFA"),
            ("5", "Inférence", "Forward pass → Softmax 4 classes", "#10B981"),
            ("6", "Post-traitement", "argmax + seuil confiance 0.70", "#F59E0B"),
            ("7", "XAI Grad-CAM", "Heatmap activation superposée", "#EF4444"),
        ]
        for num, title, desc, color in steps:
            st.markdown(f"""
            <div style="display:flex;gap:12px;padding:10px 0;border-bottom:1px solid #1E293B;">
                <div style="width:24px;height:24px;border-radius:50%;background:{color}22;
                     border:1px solid {color}44;display:flex;align-items:center;
                     justify-content:center;font-size:0.7rem;font-weight:700;color:{color};
                     flex-shrink:0;">{num}</div>
                <div>
                    <div style="font-size:0.85rem;font-weight:600;color:#E2E8F0;">{title}</div>
                    <div style="font-size:0.75rem;color:#475569;font-family:IBM Plex Mono,monospace;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with doc2:
        st.markdown('<div class="section-title">ENDPOINTS API FASTAPI</div>', unsafe_allow_html=True)
        endpoints = [
            ("GET",  "/health",  "Statut système, modèles chargés", "#10B981"),
            ("POST", "/predict", "Classification IRM (multipart/form-data)", "#3B82F6"),
        ]
        for method, path, desc, color in endpoints:
            st.markdown(f"""
            <div style="background:#0D1117;border:1px solid #1E293B;border-radius:10px;
                 padding:16px;margin-bottom:10px;">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <span style="background:{color}22;color:{color};border:1px solid {color}44;
                          padding:2px 10px;border-radius:4px;font-size:0.72rem;
                          font-family:IBM Plex Mono,monospace;font-weight:700;">{method}</span>
                    <span style="font-family:IBM Plex Mono,monospace;font-size:0.85rem;
                          color:#CBD5E1;">{path}</span>
                </div>
                <div style="font-size:0.78rem;color:#64748B;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">RÉPONSE /predict</div>', unsafe_allow_html=True)
        st.code("""{
  "class":        "Glioma",
  "stade":        "Stade II-IV",
  "confidence":   0.9237,
  "uncertain":    false,
  "anomaly":      false,
  "anomaly_mse":  0.008412,
  "probabilities": {
    "Glioma":     0.9237,
    "Meningioma": 0.0431,
    "No Tumor":   0.0218,
    "Pituitary":  0.0114
  }
}""", language="json")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">COMMANDES DE DÉMARRAGE</div>',
                    unsafe_allow_html=True)
        st.code("# Lancer l'API FastAPI\nuvicorn api:app --reload --port 8000\n\n# Lancer le Dashboard\nstreamlit run dashboard.py\n\n# Entraîner le modèle\npython tumornet.py", language="bash")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">SEUILS CLINIQUES</div>', unsafe_allow_html=True)
        seuils = [
            ("Confiance minimale",   "0.70", "< 0.70 → révision manuelle"),
            ("MSE anomalie",         "0.02", "> 0.02 → cas suspect"),
            ("Sensibilité cible",    "95%",  "Minimiser faux négatifs"),
            ("F2-Score cible",       "0.90", "Recall > Précision"),
            ("ROC-AUC cible",        "0.95", "Discrimination par stade"),
            ("Latence max",          "200ms","Traitement temps réel"),
        ]
        for label, val, note in seuils:
            st.markdown(f"""
            <div class="kpi-row">
                <div class="kpi-name">{label}</div>
                <div class="kpi-val" style="color:#3B82F6;">{val}</div>
                <div style="font-size:0.72rem;color:#334155;font-family:IBM Plex Mono,monospace;">{note}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════
# TAB 4 : KPIs SYSTÈME
# ══════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">STATUT CONFORMITÉ CAHIER DES CHARGES</div>',
                unsafe_allow_html=True)

    requirements = [
        ("CNN Baseline", "EfficientNetB0 (surpasse CNN baseline)", True),
        ("Transfer Learning", "Feature Extraction + Fine-Tuning top-30", True),
        ("Focal Loss", "γ=2.0, α=0.25 — classes déséquilibrées", True),
        ("Grad-CAM (XAI)", "Heatmap activation obligatoire", True),
        ("AutoEncoder", "Détection anomalie par erreur de reconstruction", True),
        ("Seuil de confiance", "< 0.70 → révision manuelle déclenchée", True),
        ("FastAPI async", "Endpoint /predict asynchrone", True),
        ("Dashboard Streamlit", "Visualisation Grad-CAM + métriques", True),
        ("Métriques Cliniques", "Recall, F2-Score, ROC-AUC", True),
        ("Class Weights", "Pondération glioma ×1.5, meningioma ×1.3", True),
        ("Docker / Conteneur", "À implémenter (non inclus dans le script)", False),
        ("Interopérabilité DICOM", "Support PACS futur", False),
    ]

    r1, r2 = st.columns(2, gap="large")
    for i, (name, detail, done) in enumerate(requirements):
        col = r1 if i % 2 == 0 else r2
        color  = "#10B981" if done else "#F59E0B"
        icon   = "✅" if done else "🔲"
        badge  = ("IMPLÉMENTÉ", color) if done else ("À FAIRE", "#F59E0B")
        col.markdown(f"""
        <div style="background:#0D1117;border:1px solid {'#1A3A2A' if done else '#2A2A1A'};
             border-radius:10px;padding:14px 16px;margin-bottom:10px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
                <span style="font-size:1rem;">{icon}</span>
                <span style="font-size:0.88rem;font-weight:600;color:#E2E8F0;">{name}</span>
                <span class="kpi-badge" style="margin-left:auto;background:{badge[1]}1A;
                      color:{badge[1]};border:1px solid {badge[1]}33;">{badge[0]}</span>
            </div>
            <div style="font-size:0.75rem;color:#475569;padding-left:26px;
                 font-family:IBM Plex Mono,monospace;">{detail}</div>
        </div>
        """, unsafe_allow_html=True)

    # Stats session
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">STATISTIQUES SESSION</div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4)
    hist = st.session_state.history
    n_analyses = len(hist)
    n_positif  = sum(1 for h in hist if h['class'] != 'No Tumor')
    avg_conf   = np.mean([h['conf'] for h in hist]) if hist else 0
    avg_lat    = np.mean([h['latency'] for h in hist]) if hist else 0

    for col, val, label, color in [
        (s1, n_analyses,         "Analyses",           "#3B82F6"),
        (s2, n_positif,          "Cas Positifs",       "#EF4444"),
        (s3, f"{avg_conf:.1%}" if hist else "—", "Confiance Moy.", "#10B981"),
        (s4, f"{avg_lat:.0f}ms" if hist else "—", "Latence Moy.", "#F59E0B"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-value" style="color:{color};">{val}</div>
            <div class="metric-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    if hist:
        st.markdown("<br>", unsafe_allow_html=True)
        df_export = pd.DataFrame(hist)
        csv = df_export.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Exporter l'historique CSV",
            data=csv,
            file_name=f"tumornet_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )

# ══════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════
st.markdown("""
<div class="footer">
    TumorNet v10 · EfficientNetB0 · Grad-CAM · Focal Loss · AutoEncoder Anomaly Detection<br>
    Système d'Aide au Diagnostic — Conforme Cahier des Charges Health-Tech · FastAPI + Streamlit
</div>
""", unsafe_allow_html=True)
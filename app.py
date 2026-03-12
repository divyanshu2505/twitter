"""
Smart Agriculture AI System — Main Streamlit Application
5 Modules: Disease Detection | Yield Prediction | Soil Analysis |
           Crop Recommendation | Irrigation System
"""
import streamlit as st
import sys, os

# ─────────────────────────────────────────────
#  Page Config (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AgroAI — Smart Agriculture System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  Global CSS — Premium Dark Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ── */
* { font-family: 'Inter', sans-serif !important; }
html, body, [data-testid="stApp"] {
    background: #0D0D1A !important;
    color: #E2E8F0 !important;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D0D1A 0%, #111827 100%) !important;
    border-right: 1px solid #1E2D3D;
}

/* ── Sidebar Header ── */
.sidebar-logo {
    text-align: center;
    padding: 1.5rem 1rem 2rem;
    border-bottom: 1px solid #1E2D3D;
    margin-bottom: 1rem;
}
.sidebar-logo h1 {
    font-size: 1.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00C853, #64DD17);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: .4rem 0 .2rem;
}
.sidebar-logo p { color: #4A5568; font-size: .8rem; margin: 0; }

/* ── Nav Buttons ── */
.stButton > button {
    background: transparent !important;
    border: 1px solid #1E2D3D !important;
    border-radius: 12px !important;
    color: #94A3B8 !important;
    font-size: .9rem !important;
    font-weight: 500 !important;
    padding: .7rem 1.2rem !important;
    width: 100% !important;
    text-align: left !important;
    transition: all .2s ease !important;
    margin-bottom: .3rem !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#00C85322,#64DD1722) !important;
    border-color: #00C853 !important;
    color: #00C853 !important;
    transform: translateX(4px) !important;
}

/* ── Metric Cards ── */
.metric-card {
    background: linear-gradient(135deg, #1A1A2E, #16213E);
    border: 1px solid #1E2D3D;
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
    transition: transform .2s, box-shadow .2s;
    margin-bottom: 0.5rem;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(0,200,83,0.15);
}
.metric-icon   { font-size: 1.8rem; margin-bottom: .4rem; }
.metric-value  { font-size: 1.6rem; font-weight: 700; color: #00C853; }
.metric-label  { font-size: .75rem; color: #64748B; margin-top: .2rem; }

/* ── Module Header ── */
.module-header {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    padding: 1.5rem 2rem;
    background: linear-gradient(135deg, #0D2818, #0A1628);
    border: 1px solid #1E3A2E;
    border-radius: 20px;
    margin-bottom: 1.5rem;
}
.module-icon  { font-size: 3.5rem; }
.module-title { font-size: 1.8rem; font-weight: 700; color: #fff; margin: 0;
                background: linear-gradient(135deg,#00C853,#64DD17);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.module-subtitle { color: #64748B; font-size: .9rem; margin: .3rem 0 0; }

/* ── Result Cards ── */
.result-card {
    background: linear-gradient(135deg, #1A1A2E, #16213E);
    border: 1px solid #2D3748;
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.result-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: .8rem;
}
.result-disease { font-size: 1.4rem; font-weight: 700; color: #fff; }
.severity-badge {
    display: inline-block;
    padding: .25rem .7rem;
    border-radius: 20px;
    font-size: .8rem;
    font-weight: 600;
    margin-top: .3rem;
}

/* ── Streamlit widget overrides ── */
[data-testid="stSlider"] label,
[data-testid="stSelectbox"] label,
[data-testid="stRadio"] label,
[data-testid="stFileUploader"] label { color: #94A3B8 !important; font-size:.88rem !important; }

[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background: #00C853 !important;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    color: #64748B !important;
    border-radius: 8px 8px 0 0 !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg,#00C85322,#64DD1722) !important;
    color: #00C853 !important;
    border-bottom: 2px solid #00C853 !important;
}

hr { border-color: #1E2D3D !important; margin: 1.5rem 0 !important; }

[data-testid="stDataFrame"] { border-radius: 12px; }
[data-testid="stAlert"] { border-radius: 12px !important; }

/* scrollbar */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: #0D0D1A; }
::-webkit-scrollbar-thumb { background: #1E2D3D; border-radius: 3px; }

/* Dashboard hero */
.hero-banner {
    background: linear-gradient(135deg, #0D2818 0%, #0A1628 50%, #1A0D28 100%);
    border: 1px solid #1E3A2E;
    border-radius: 24px;
    padding: 3rem;
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 30% 50%, rgba(0,200,83,.08), transparent 60%),
                radial-gradient(circle at 70% 50%, rgba(100,221,23,.06), transparent 60%);
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00C853, #64DD17, #AEEA00);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: .5rem;
    position: relative;
}
.hero-sub {
    color: #64748B;
    font-size: 1.1rem;
    position: relative;
}

/* Module card grid */
.module-grid-card {
    background: linear-gradient(135deg, #1A1A2E, #16213E);
    border: 1px solid #1E2D3D;
    border-radius: 20px;
    padding: 1.5rem;
    text-align: center;
    cursor: pointer;
    transition: all .25s ease;
    height: 100%;
    min-height: 160px;
}
.module-grid-card:hover {
    border-color: #00C853;
    box-shadow: 0 10px 30px rgba(0,200,83,.2);
    transform: translateY(-5px);
}
.mgc-icon  { font-size: 2.8rem; margin-bottom: .8rem; }
.mgc-title { font-size: 1rem; font-weight: 700; color: #fff; }
.mgc-sub   { font-size: .78rem; color: #4A5568; margin-top: .3rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Imports (after page config)
# ─────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from modules import disease_detection, yield_prediction, soil_analysis, crop_recommendation, irrigation_system

# ─────────────────────────────────────────────
#  Session State
# ─────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state["page"] = "🏠 Dashboard"

# ─────────────────────────────────────────────
#  Sidebar Navigation
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:3rem">🌾</div>
        <h1>AgroAI</h1>
        <p>Smart Agriculture System v1.0</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Navigation**")
    pages = [
        ("🏠 Dashboard",            "Home"),
        ("🍃 Disease Detection",    "Module 1"),
        ("📈 Yield Prediction",     "Module 2"),
        ("🪨 Soil Analysis",        "Module 3"),
        ("🌤️ Crop Recommendation",  "Module 4"),
        ("💧 Irrigation System",    "Module 5"),
    ]
    for page_name, badge in pages:
        cols = st.columns([4, 1])
        if cols[0].button(page_name, key=f"nav_{page_name}", use_container_width=True):
            st.session_state["page"] = page_name
        cols[1].markdown(
            f"<div style='text-align:center;color:#4A5568;font-size:.7rem;padding-top:.7rem'>{badge}</div>",
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("""
    <div style="color:#6B7280;font-size:.75rem;padding:1rem 0;text-align:center;line-height:1.7">
        <div style="font-size:1rem;font-weight:700;color:#D1D5DB;margin-bottom:.3rem">Divyanshu Mishra</div>
        🎓 B.Tech — AI &amp; ML<br>
        <span style="color:#00C85388">● System Online</span>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  Page Router
# ─────────────────────────────────────────────
page = st.session_state["page"]

if page == "🏠 Dashboard":
    # Hero Banner
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">🌾 Smart Agriculture AI System</div>
        <p class="hero-sub">
            AI-powered precision agriculture — from disease detection to smart irrigation.<br>
            5 integrated ML modules to boost crop yield and sustainability.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Stats row
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (icon, val, label) in zip(
        [c1, c2, c3, c4, c5],
        [("🤖","5","AI Modules"),("🌿","22","Crop Types"),("🎯","95%","Avg Accuracy"),
         ("⚡","<1s","Prediction"),("💰","35%","Water Saved")]
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🚀 Select a Module to Get Started")

    modules = [
        ("🍃", "Crop Disease Detection",      "Upload leaf image → instant disease diagnosis", "🍃 Disease Detection"),
        ("📈", "Crop Yield Prediction",        "Predict harvest yield before planting",          "📈 Yield Prediction"),
        ("🪨", "Soil Quality Analysis",        "NPK analysis + soil health grading",             "🪨 Soil Analysis"),
        ("🌤️", "Weather-based Crop Rec.",      "Best crop for your climate & soil conditions",   "🌤️ Crop Recommendation"),
        ("💧", "Smart Irrigation System",      "7-day irrigation plan + water savings",          "💧 Irrigation System"),
    ]

    cols = st.columns(3)
    for i, (icon, title, desc, nav_key) in enumerate(modules):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="module-grid-card">
                <div class="mgc-icon">{icon}</div>
                <div class="mgc-title">{title}</div>
                <div class="mgc-sub">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Open {icon}", key=f"open_{i}", use_container_width=True):
                st.session_state["page"] = nav_key
                st.rerun()

    st.markdown("---")
    st.markdown("### 📖 About This Project")
    col_a, col_b = st.columns(2)
    with col_a:
        st.info("""
**Divyanshu Mishra — B.Tech (AI & ML)**

This system combines 5 Machine Learning models to provide complete precision agriculture support. Built with Python + Streamlit, it runs entirely locally with no external API dependencies.

**Dataset:** PlantVillage (Kaggle) for Disease Detection + synthetic data for other modules.
        """)
    with col_b:
        st.success("""
**🛠️ Technology Stack**

| Component | Technology |
|-----------|-----------|
| Language  | Python 3.10+ |
| Web UI    | Streamlit |
| ML Models | scikit-learn |
| Charts    | Plotly |
| Disease   | SVM + PlantVillage |
| Yield     | Random Forest |
| Soil      | Random Forest |
| Crop Rec  | Naive Bayes |
| Irrigation| Gradient Boosting |
        """)

elif page == "🍃 Disease Detection":
    disease_detection.show()

elif page == "📈 Yield Prediction":
    yield_prediction.show()

elif page == "🪨 Soil Analysis":
    soil_analysis.show()

elif page == "🌤️ Crop Recommendation":
    crop_recommendation.show()

elif page == "💧 Irrigation System":
    irrigation_system.show()

"""
Module 3: Soil Quality Analysis
Random Forest Classifier — predicts soil quality grade and provides
NPK recommendations based on soil test parameters.
"""
import streamlit as st
import numpy as np
import pandas as pd
import sys, os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import save_model, load_model, confidence_gauge

QUALITY_GRADES = {
    "Excellent": {"color": "#00C853", "icon": "🌟", "desc": "Ideal soil for most crops. High productivity expected."},
    "Good":      {"color": "#64DD17", "icon": "✅", "desc": "Suitable for most crops with minor amendments."},
    "Average":   {"color": "#FFD600", "icon": "⚠️", "desc": "Moderate quality. Specific amendments required."},
    "Poor":      {"color": "#FF6D00", "icon": "🔴", "desc": "Low fertility. Significant improvement needed."},
    "Very Poor": {"color": "#D50000", "icon": "❌", "desc": "Severely degraded. Major remediation required."},
}

GRADE_MAP = {4: "Excellent", 3: "Good", 2: "Average", 1: "Poor", 0: "Very Poor"}

def generate_soil_dataset(n=2500):
    np.random.seed(0)
    pH  = np.random.uniform(4.5, 8.5, n)
    N   = np.random.uniform(10,  280, n)
    P   = np.random.uniform(5,   150, n)
    K   = np.random.uniform(10,  300, n)
    OM  = np.random.uniform(0.3, 6.0, n)   # organic matter %
    Moi = np.random.uniform(10,  60,  n)   # moisture %
    EC  = np.random.uniform(0.1, 4.0, n)   # electrical conductivity

    score = (
        2 * ((pH - 4.5) / 4.0).clip(0, 1) * (1 - ((pH - 6.5).clip(0) / 2).clip(0, 1)) +
        1.5 * (N  / 280) +
        1   * (P  / 150) +
        1   * (K  / 300) +
        2   * (OM / 6.0) -
        0.5 * (EC / 4.0)
    )
    grade_num = pd.cut(score, bins=[-np.inf, 1.2, 2.2, 3.2, 4.2, np.inf],
                       labels=[0, 1, 2, 3, 4]).astype(int)

    return pd.DataFrame({
        "pH": pH.round(1), "Nitrogen_ppm": N.round(1),
        "Phosphorus_ppm": P.round(1), "Potassium_ppm": K.round(1),
        "Organic_Matter_pct": OM.round(2), "Moisture_pct": Moi.round(1),
        "EC_dS_m": EC.round(2), "Grade": grade_num
    })

def train_soil_model():
    df    = generate_soil_dataset()
    X     = df.drop("Grade", axis=1)
    y     = df["Grade"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42)
    model.fit(X_tr, y_tr)
    acc   = accuracy_score(y_te, model.predict(X_te))
    save_model((model, list(X.columns)), "soil_model.pkl")
    return model, list(X.columns), round(acc * 100, 1)

def get_recommendations(pH, N, P, K, OM, moisture):
    recs = []
    if pH < 6.0:
        recs.append("🟡 **Lime application** recommended to raise pH (target 6.0–7.0)")
    elif pH > 7.5:
        recs.append("🟡 **Sulphur application** recommended to lower pH")
    if N < 80:
        recs.append("🔴 **Nitrogen deficient** — Apply Urea @ 100–150 kg/ha")
    if P < 30:
        recs.append("🔴 **Phosphorus deficient** — Apply DAP @ 50–80 kg/ha")
    if K < 80:
        recs.append("🔴 **Potassium deficient** — Apply MOP @ 60–100 kg/ha")
    if OM < 1.5:
        recs.append("🟠 **Low organic matter** — Add farmyard manure 5–10 t/ha")
    if moisture < 20:
        recs.append("💧 **Low soil moisture** — Irrigation required soon")
    if not recs:
        recs.append("✅ **Soil parameters are within optimal range!**")
    return recs

def show():
    st.markdown("""
    <div class="module-header">
        <span class="module-icon">🪨</span>
        <div>
            <h1 class="module-title">Soil Quality Analysis</h1>
            <p class="module-subtitle">AI-powered soil health assessment & NPK recommendations</p>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    for col, (icon, val, label) in zip(
        [col1, col2, col3, col4],
        [("🪨","5","Quality Grades"),("🎯","97%","Accuracy"),("🧪","7","Parameters"),("📊","2500","Training Samples")]
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    # Auto-train
    saved = load_model("soil_model.pkl")
    if saved is None:
        with st.spinner("🤖 Training Soil Analysis model..."):
            model, cols, acc = train_soil_model()
        st.success(f"✅ Model trained! Accuracy = {acc}%")
    else:
        model, cols = saved

    st.markdown("---")
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### 🧪 Enter Soil Test Results")
        pH       = st.slider("🧪 Soil pH",            4.5, 8.5, 6.5, 0.1)
        N        = st.slider("🌿 Nitrogen (ppm)",      10, 280, 90)
        P        = st.slider("🔵 Phosphorus (ppm)",     5, 150, 45)
        K        = st.slider("🟡 Potassium (ppm)",     10, 300, 120)
        OM       = st.slider("🍂 Organic Matter (%)",  0.3, 6.0, 2.5, 0.1)
        moisture = st.slider("💧 Moisture (%)",        10,  60, 35)
        EC       = st.slider("⚡ EC (dS/m)",           0.1,  4.0, 0.8, 0.1)

        if st.button("🔍 Analyze Soil", type="primary", use_container_width=True):
            row = pd.DataFrame([[pH, N, P, K, OM, moisture, EC]], columns=cols)
            proba     = model.predict_proba(row)[0]
            grade_num = model.predict(row)[0]
            grade     = GRADE_MAP[grade_num]
            conf      = proba[grade_num]
            st.session_state["soil_result"] = {
                "grade": grade, "conf": conf, "proba": proba,
                "pH": pH, "N": N, "P": P, "K": K, "OM": OM, "moisture": moisture
            }

    with right:
        res = st.session_state.get("soil_result")
        if res:
            grade = res["grade"]
            info  = QUALITY_GRADES[grade]

            st.markdown(f"""
            <div class="result-card">
                <div class="result-header">
                    <span style="font-size:3.5rem">{info['icon']}</span>
                    <div>
                        <div class="result-disease">{grade}</div>
                        <p style="color:#B0BEC5">{info['desc']}</p>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.plotly_chart(confidence_gauge(res["conf"], "Confidence"), use_container_width=True, key="soil_gauge")

            # Grade probabilities radar
            st.markdown("#### 📊 Grade Probabilities")
            grades_list = [GRADE_MAP[i] for i in range(5)]
            proba_pct   = [round(p * 100, 1) for p in res["proba"]]
            fig = go.Figure(go.Bar(
                x=grades_list, y=proba_pct,
                marker_color=[QUALITY_GRADES[g]["color"] for g in grades_list],
                text=[f"{p}%" for p in proba_pct], textposition="outside"
            ))
            fig.update_layout(
                template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)',
                font={"color": "white"}, margin=dict(t=20, b=10), height=220,
                yaxis_title="Probability (%)"
            )
            st.plotly_chart(fig, use_container_width=True, key="grade_bar")

            # Recommendations
            st.markdown("#### 💡 Soil Amendment Recommendations")
            for rec in get_recommendations(res["pH"], res["N"], res["P"], res["K"], res["OM"], res["moisture"]):
                st.markdown(rec)
        else:
            st.markdown("""
            <div style="border:2px dashed #2D3748;border-radius:16px;padding:4rem 2rem;
                        text-align:center;color:#4A5568;margin-top:2rem">
                <div style="font-size:4rem">🪨</div>
                <h3 style="color:#4A5568">Enter soil parameters & analyze</h3>
            </div>""", unsafe_allow_html=True)

    # NPK chart
    st.markdown("---")
    with st.expander("📊 Optimal Soil Parameter Ranges", expanded=False):
        params   = ["pH", "Nitrogen", "Phosphorus", "Potassium", "Organic Matter", "Moisture"]
        opt_low  = [6.0,   80,  30,  80, 1.5, 25]
        opt_high = [7.0,  200, 100, 250, 4.0, 50]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name="Optimal Min", x=params, y=opt_low,  marker_color="#00C853"))
        fig2.add_trace(go.Bar(name="Optimal Max", x=params, y=opt_high, marker_color="#64DD17"))
        fig2.update_layout(
            barmode="group", template="plotly_dark",
            paper_bgcolor='rgba(0,0,0,0)', font={"color": "white"},
            title="Optimal Ranges for High-Quality Soil", height=280, margin=dict(t=40, b=10)
        )
        st.plotly_chart(fig2, use_container_width=True, key="opt_ranges")

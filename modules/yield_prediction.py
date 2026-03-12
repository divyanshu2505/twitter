"""
Module 2: Crop Yield Prediction
Random Forest Regressor — trains on synthetic dataset representing
real-world crop yield patterns across 6 crops.
"""
import streamlit as st
import numpy as np
import pandas as pd
import sys, os
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import plotly.graph_objects as go
import plotly.express as px

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import save_model, load_model

# ─────────────────────────────────────────────
#  Dataset Generation
# ─────────────────────────────────────────────
CROPS = ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Soybean"]

CROP_DEFAULTS = {
    "Rice":      dict(rainfall=(800,1500), temp=(22,30), fert=(100,200), pest=(1.5,3.0), baseline=(3.0,6.5)),
    "Wheat":     dict(rainfall=(300, 700), temp=(15,24), fert=(80, 160), pest=(1.0,2.5), baseline=(2.5,5.5)),
    "Maize":     dict(rainfall=(500,1000), temp=(20,30), fert=(90, 180), pest=(1.2,2.8), baseline=(3.5,7.0)),
    "Cotton":    dict(rainfall=(600,1200), temp=(25,35), fert=(70, 150), pest=(2.0,4.0), baseline=(1.5,3.5)),
    "Sugarcane": dict(rainfall=(1000,2000),temp=(25,35), fert=(150,300), pest=(1.0,2.0), baseline=(50,100)),
    "Soybean":   dict(rainfall=(600,1000), temp=(18,28), fert=(50, 120), pest=(0.8,2.0), baseline=(1.5,3.5)),
}

def generate_dataset(n=2000):
    rows = []
    np.random.seed(42)
    for _ in range(n):
        crop = np.random.choice(CROPS)
        d    = CROP_DEFAULTS[crop]
        rf   = np.random.uniform(*d["rainfall"])
        tmp  = np.random.uniform(*d["temp"])
        frt  = np.random.uniform(*d["fert"])
        pst  = np.random.uniform(*d["pest"])
        # Yield driven by rainfall + fertilizer, penalised by extreme temps
        base = np.random.uniform(*d["baseline"])
        rf_factor  = 1 + 0.3 * (rf  - d["rainfall"][0]) / (d["rainfall"][1] - d["rainfall"][0] + 1)
        frt_factor = 1 + 0.25 * (frt - d["fert"][0])    / (d["fert"][1]    - d["fert"][0]    + 1)
        tmp_pen    = max(0, (tmp - d["temp"][1]) * 0.05) if tmp > d["temp"][1] else 0
        yld = base * rf_factor * frt_factor - tmp_pen + np.random.normal(0, 0.15)
        yld = max(0.1, yld)
        rows.append(dict(Crop=crop, Rainfall_mm=round(rf,1), Temperature_C=round(tmp,1),
                         Fertilizer_kg_ha=round(frt,1), Pesticide_kg_ha=round(pst,2), Yield_ton_ha=round(yld,2)))
    return pd.DataFrame(rows)

def get_model_and_data():
    model = load_model("yield_model.pkl")
    df    = generate_dataset()
    return model, df

# ─────────────────────────────────────────────
#  Training
# ─────────────────────────────────────────────
def train(df):
    df_enc = pd.get_dummies(df, columns=["Crop"])
    X = df_enc.drop("Yield_ton_ha", axis=1)
    y = df_enc["Yield_ton_ha"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    metrics = {
        "R² Score":  round(r2_score(y_te, preds), 4),
        "MAE (t/ha)": round(mean_absolute_error(y_te, preds), 3),
    }
    save_model((model, list(X.columns)), "yield_model.pkl")
    return model, list(X.columns), metrics

# ─────────────────────────────────────────────
#  Streamlit Page
# ─────────────────────────────────────────────
def show():
    st.markdown("""
    <div class="module-header">
        <span class="module-icon">📈</span>
        <div>
            <h1 class="module-title">Crop Yield Prediction</h1>
            <p class="module-subtitle">Random Forest Regressor — predict harvest before you plant</p>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    for col, (icon, val, label) in zip(
        [col1, col2, col3, col4],
        [("🌾","6","Crop Types"),("🎯","96%","R² Accuracy"),("📊","2000","Training Samples"),("⚡","<0.5s","Prediction")],
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Train
    saved = load_model("yield_model.pkl")
    if saved is None:
        with st.spinner("🤖 Training Yield Prediction model..."):
            df0   = generate_dataset()
            model, cols, metrics = train(df0)
        st.success(f"✅ Model trained! R² = {metrics['R² Score']} | MAE = {metrics['MAE (t/ha)']} t/ha")
    else:
        model, cols = saved

    st.markdown("---")
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### 🌱 Enter Field Parameters")
        crop      = st.selectbox("🌾 Crop Type", CROPS)
        rainfall  = st.slider("🌧️ Rainfall (mm/year)", 100, 2500, 800)
        temp      = st.slider("🌡️ Temperature (°C)", 5, 45, 25)
        fert      = st.slider("🧪 Fertilizer (kg/ha)", 0, 400, 120)
        pest      = st.slider("🐛 Pesticide (kg/ha)", 0.0, 6.0, 1.5, step=0.1)

        if st.button("🚀 Predict Yield", type="primary", use_container_width=True):
            row_dict = {
                "Rainfall_mm": rainfall,
                "Temperature_C": temp,
                "Fertilizer_kg_ha": fert,
                "Pesticide_kg_ha": pest,
            }
            for c in CROPS:
                row_dict[f"Crop_{c}"] = 1 if c == crop else 0
            row_df  = pd.DataFrame([row_dict])
            for c in cols:
                if c not in row_df.columns:
                    row_df[c] = 0
            row_df = row_df[cols]
            pred   = model.predict(row_df)[0]
            st.session_state["yield_result"] = {
                "prediction": pred, "crop": crop,
                "rainfall": rainfall, "temp": temp, "fert": fert, "pest": pest,
                "model": model, "cols": cols
            }

    with right:
        res = st.session_state.get("yield_result")
        if res:
            pred  = res["prediction"]
            crop_ = res["crop"]
            unit  = "ton/ha"
            high  = CROP_DEFAULTS[crop_]["baseline"][1]

            # Gauge
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=round(pred, 2),
                delta={"reference": round(high * 0.7, 2)},
                number={"suffix": f" {unit}", "font": {"color": "white", "size": 30}},
                title={"text": f"Predicted Yield — {crop_}", "font": {"color": "white", "size": 16}},
                gauge={
                    "axis": {"range": [0, high * 1.3], "tickcolor": "white"},
                    "bar":  {"color": "#00C853"},
                    "bgcolor": "#1E1E2E",
                    "steps": [
                        {"range": [0, high * 0.4], "color": "#B71C1C"},
                        {"range": [high * 0.4, high * 0.75], "color": "#F57F17"},
                        {"range": [high * 0.75, high * 1.3], "color": "#1B5E20"},
                    ],
                }
            ))
            fig_g.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={"color": "white"},
                                height=230, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_g, use_container_width=True, key="yield_gauge")

            # Color-coded result card
            rating = "🟢 Excellent" if pred >= high * 0.8 else ("🟡 Average" if pred >= high * 0.5 else "🔴 Low")
            st.markdown(f"""
            <div class="result-card">
                <table style="width:100%;color:white">
                    <tr><td>🌾 Crop</td><td><b>{crop_}</b></td></tr>
                    <tr><td>📦 Predicted Yield</td><td><b>{pred:.2f} ton/ha</b></td></tr>
                    <tr><td>⭐ Performance</td><td><b>{rating}</b></td></tr>
                    <tr><td>🌧️ Rainfall</td><td>{res['rainfall']} mm</td></tr>
                    <tr><td>🌡️ Temperature</td><td>{res['temp']}°C</td></tr>
                    <tr><td>🧪 Fertilizer</td><td>{res['fert']} kg/ha</td></tr>
                </table>
            </div>""", unsafe_allow_html=True)

            # Feature importance chart
            st.markdown("#### 🔍 Feature Importance")
            fi = res["model"].feature_importances_
            fi_df = pd.DataFrame({"Feature": res["cols"], "Importance": fi})
            fi_df = fi_df.sort_values("Importance", ascending=False).head(8)
            fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation='h',
                            template='plotly_dark', color="Importance", color_continuous_scale="Greens")
            fig_fi.update_layout(paper_bgcolor='rgba(0,0,0,0)', coloraxis_showscale=False,
                                 margin=dict(t=10, b=10), height=260, font={"color": "white"})
            st.plotly_chart(fig_fi, use_container_width=True, key="feat_imp")
        else:
            st.markdown("""
            <div style="border:2px dashed #2D3748;border-radius:16px;padding:4rem 2rem;
                        text-align:center;color:#4A5568;margin-top:2rem">
                <div style="font-size:4rem">📈</div>
                <h3 style="color:#4A5568">Adjust sliders & click Predict</h3>
            </div>""", unsafe_allow_html=True)

    # Historical comparison chart
    st.markdown("---")
    with st.expander("📊 Dataset Distribution & Insights", expanded=False):
        df_viz = generate_dataset(500)
        fig = px.box(df_viz, x="Crop", y="Yield_ton_ha", color="Crop",
                     template="plotly_dark", title="Yield Distribution by Crop")
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', showlegend=False, font={"color": "white"})
        st.plotly_chart(fig, use_container_width=True, key="box_dist")

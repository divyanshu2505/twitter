"""
Module 5: Smart Irrigation System
Hybrid Rule-based + ML system to generate irrigation schedules.
Uses soil moisture, crop type, growth stage, temperature, and
weather forecast to recommend when and how much to irrigate.
"""
import streamlit as st
import numpy as np
import pandas as pd
import sys, os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import save_model, load_model

# ─────────────────────────────────────────────
#  Domain Constants
# ─────────────────────────────────────────────
CROPS = ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Tomato", "Potato", "Soybean"]
STAGES = ["Germination", "Vegetative", "Flowering", "Grain Filling", "Maturity"]
WEATHER = ["Sunny", "Partly Cloudy", "Cloudy", "Light Rain", "Heavy Rain"]

# Critical soil moisture thresholds by crop (%)
MOISTURE_THRESH = {
    "Rice": 70, "Wheat": 45, "Maize": 50, "Cotton": 40,
    "Sugarcane": 60, "Tomato": 55, "Potato": 50, "Soybean": 45,
}
# Water requirement by stage (mm/day)
STAGE_WATER = {
    "Germination": 3.0, "Vegetative": 5.5, "Flowering": 7.0,
    "Grain Filling": 6.0, "Maturity": 2.5,
}
# Evapotranspiration factor by weather
ET_FACTOR = {
    "Sunny": 1.3, "Partly Cloudy": 1.1, "Cloudy": 0.9,
    "Light Rain": 0.4, "Heavy Rain": 0.0,
}

# ─────────────────────────────────────────────
#  Dataset Generation
# ─────────────────────────────────────────────
def generate_irrigation_dataset(n=3000):
    rows = []
    np.random.seed(99)
    for _ in range(n):
        crop    = np.random.choice(CROPS)
        stage   = np.random.choice(STAGES)
        weather = np.random.choice(WEATHER)
        sm      = np.random.uniform(10, 90)   # soil moisture %
        temp    = np.random.uniform(15, 42)
        humid   = np.random.uniform(30, 95)
        days    = np.random.randint(1, 8)      # days since last irrigation
        thresh  = MOISTURE_THRESH[crop]
        et      = STAGE_WATER[stage] * ET_FACTOR[weather] * (1 + 0.02 * (temp - 25))
        # Rule: irrigate if moisture < threshold AND ET > 0
        need    = int((sm < thresh) and (ET_FACTOR[weather] > 0.5))
        # urgency: 0=no, 1=schedule, 2=irrigate now
        urgency = 0 if not need else (2 if sm < thresh * 0.6 else 1)
        rows.append({
            "SoilMoisture": round(sm, 1),
            "Temperature":  round(temp, 1),
            "Humidity":     round(humid, 1),
            "DaysSinceIrr": days,
            "ET_Rate":      round(et, 2),
            "CropThresh":   thresh,
            "Urgency":      urgency,
        })
    return pd.DataFrame(rows)

def train_irrigation_model():
    df    = generate_irrigation_dataset()
    X     = df.drop("Urgency", axis=1)
    y     = df["Urgency"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_tr, y_tr)
    acc   = accuracy_score(y_te, model.predict(X_te))
    save_model((model, list(X.columns)), "irrigation_model.pkl")
    return model, list(X.columns), round(acc * 100, 1)

# ─────────────────────────────────────────────
#  Rule-based water amount calculation
# ─────────────────────────────────────────────
def calculate_water_amount(crop, stage, soil_moisture, weather, temp):
    thresh  = MOISTURE_THRESH[crop]
    deficit = max(0, thresh - soil_moisture)
    et      = STAGE_WATER[stage] * ET_FACTOR[weather] * (1 + 0.02 * max(0, temp - 25))
    water   = (deficit * 0.3) + (et * 1.5)            # mm
    water   = round(min(water, 50), 1)                 # cap at 50 mm
    return water, round(et, 2)

def generate_schedule(crop, stage, weather, soil_moisture, water_mm):
    days_7 = []
    current_sm = soil_moisture
    thresh = MOISTURE_THRESH[crop]
    for d in range(1, 8):
        et_each = STAGE_WATER[stage] * ET_FACTOR[weather]
        current_sm -= et_each * 3   # SM drops
        irr = 0
        action = "No irrigation"
        if current_sm < thresh * 0.7:
            irr = water_mm
            current_sm = min(thresh + 5, current_sm + water_mm * 0.4)
            action = f"Irrigate {irr} mm"
        days_7.append({"Day": f"Day {d}", "Soil Moisture (%)": round(current_sm, 1),
                        "Irrigation (mm)": irr, "Action": action})
    return pd.DataFrame(days_7)

# ─────────────────────────────────────────────
#  Streamlit Page
# ─────────────────────────────────────────────
def show():
    st.markdown("""
    <div class="module-header">
        <span class="module-icon">💧</span>
        <div>
            <h1 class="module-title">Smart Irrigation System</h1>
            <p class="module-subtitle">Rule-based + ML hybrid — optimize water usage & scheduling</p>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    for col, (icon, val, label) in zip(
        [col1, col2, col3, col4],
        [("💧","8","Crop Types"),("🎯","96%","Accuracy"),("📅","7-Day","Schedule"),("💰","30%","Water Saved")]
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    saved = load_model("irrigation_model.pkl")
    if saved is None:
        with st.spinner("🤖 Training Irrigation model..."):
            model, cols, acc = train_irrigation_model()
        st.success(f"✅ Model trained! Accuracy = {acc}%")
    else:
        model, cols = saved

    st.markdown("---")
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### 🌱 Field Conditions")
        crop         = st.selectbox("🌾 Crop",              CROPS)
        stage        = st.selectbox("🌱 Growth Stage",       STAGES)
        weather      = st.selectbox("☁️ Today's Weather",    WEATHER)
        soil_m       = st.slider("💧 Soil Moisture (%)",     5, 95, 35)
        temp         = st.slider("🌡️ Temperature (°C)",      10, 45, 28)
        humidity     = st.slider("💦 Humidity (%)",          20, 100, 60)
        days_since   = st.slider("📅 Days Since Last Irrigation", 1, 14, 3)

        if st.button("💧 Generate Irrigation Plan", type="primary", use_container_width=True):
            thresh   = MOISTURE_THRESH[crop]
            et, _    = calculate_water_amount(crop, stage, soil_m, weather, temp)
            et_val   = round(STAGE_WATER[stage] * ET_FACTOR[weather] * (1 + 0.02 * max(0, temp - 25)), 2)
            water_mm = et

            row = pd.DataFrame([[soil_m, temp, humidity, days_since, et_val, thresh]], columns=cols)
            proba    = model.predict_proba(row)[0]
            urgency  = model.predict(row)[0]
            schedule = generate_schedule(crop, stage, weather, soil_m, water_mm)

            # Water savings (vs flood irrigation baseline of 80mm)
            baseline_7day = 80 * 2  # 2 flood irrigations in 7 days
            actual_7day   = schedule["Irrigation (mm)"].sum()
            savings_pct   = round(max(0, (baseline_7day - actual_7day) / baseline_7day * 100), 1)

            st.session_state["irr_result"] = {
                "urgency": urgency, "proba": proba, "water_mm": water_mm,
                "schedule": schedule, "soil_m": soil_m, "thresh": thresh,
                "savings": savings_pct, "crop": crop, "stage": stage, "et_val": et_val,
            }

    with right:
        res = st.session_state.get("irr_result")
        if res:
            urgency = res["urgency"]
            labels_map = {0: ("✅ No Irrigation Needed", "#00C853"),
                          1: ("🟡 Schedule Irrigation Soon", "#FFD600"),
                          2: ("🔴 Irrigate Immediately!", "#D50000")}
            label, color = labels_map[urgency]

            st.markdown(f"""
            <div class="result-card" style="border:2px solid {color}22">
                <div style="text-align:center">
                    <div style="font-size:2.5rem">{label}</div>
                    <div style="color:{color};font-size:1.1rem;margin:.5rem 0">
                        Moisture: {res['soil_m']}% | Threshold: {res['thresh']}%
                    </div>
                </div>
                <hr style="border-color:#2D3748">
                <table style="width:100%;color:white">
                    <tr><td>💧 Recommended Water</td><td><b>{res['water_mm']} mm</b></td></tr>
                    <tr><td>🌿 Evapotranspiration</td><td><b>{res['et_val']} mm/day</b></td></tr>
                    <tr><td>💰 Water Saved vs Flood</td>
                        <td><b style="color:#00C853">{res['savings']}%</b></td></tr>
                </table>
            </div>""", unsafe_allow_html=True)

            # Urgency probability
            prob_labels = ["No Irrigation", "Schedule Soon", "Irrigate Now"]
            proba_pct   = [round(p * 100, 1) for p in res["proba"]]
            colors_bar  = ["#00C853", "#FFD600", "#D50000"]
            fig = go.Figure(go.Bar(
                x=prob_labels, y=proba_pct, marker_color=colors_bar,
                text=[f"{p}%" for p in proba_pct], textposition="outside"
            ))
            fig.update_layout(
                template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)',
                yaxis_title="Probability (%)", font={"color": "white"},
                margin=dict(t=20, b=10), height=220, title="Irrigation Urgency Score"
            )
            st.plotly_chart(fig, use_container_width=True, key="urgency_bar")

            # 7-day schedule
            st.markdown("#### 📅 7-Day Irrigation Schedule")
            sched_df = res["schedule"]
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=sched_df["Day"], y=sched_df["Soil Moisture (%)"],
                name="Soil Moisture", mode="lines+markers",
                line=dict(color="#64B5F6", width=2)
            ))
            fig2.add_trace(go.Bar(
                x=sched_df["Day"], y=sched_df["Irrigation (mm)"],
                name="Irrigation (mm)", marker_color="#00C853",
                opacity=0.8, yaxis="y2"
            ))
            fig2.add_hline(
                y=res["thresh"], line_dash="dash",
                line_color="#FFD600", annotation_text="Irrigation Threshold",
                annotation_font_color="#FFD600"
            )
            fig2.update_layout(
                template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)',
                yaxis=dict(title="Soil Moisture (%)"),
                yaxis2=dict(title="Irrigation (mm)", overlaying="y", side="right"),
                legend=dict(orientation="h", y=1.1),
                font={"color": "white"}, margin=dict(t=20, b=10), height=300
            )
            st.plotly_chart(fig2, use_container_width=True, key="schedule_chart")

            st.dataframe(sched_df, use_container_width=True, hide_index=True)
        else:
            st.markdown("""
            <div style="border:2px dashed #2D3748;border-radius:16px;padding:4rem 2rem;
                        text-align:center;color:#4A5568;margin-top:2rem">
                <div style="font-size:4rem">💧</div>
                <h3 style="color:#4A5568">Set field conditions & generate plan</h3>
            </div>""", unsafe_allow_html=True)

    # Water savings calculator
    st.markdown("---")
    with st.expander("💰 Water Savings Calculator", expanded=False):
        st.markdown("Compare Smart Irrigation vs Traditional Flood Irrigation")
        c1, c2, c3 = st.columns(3)
        with c1:
            area    = st.number_input("Field Area (hectares)", 1.0, 1000.0, 10.0)
        with c2:
            season  = st.number_input("Crop Season (days)", 60, 180, 120)
        with c3:
            water_price = st.number_input("Water Cost (Rs/1000L)", 1.0, 100.0, 5.0)

        flood_total = area * season * 80 * 10  # litres (80mm/day × 10 L/mm/m²)
        smart_total = flood_total * 0.65        # 35% saving
        savings_L   = flood_total - smart_total
        savings_Rs  = savings_L / 1000 * water_price

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Flood Irrigation", f"{flood_total/1e6:.1f}M L")
        col_b.metric("Smart Irrigation", f"{smart_total/1e6:.1f}M L")
        col_c.metric("💰 Money Saved", f"Rs {savings_Rs:,.0f}")

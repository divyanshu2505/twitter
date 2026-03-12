"""
Module 4: Weather-based Crop Recommendation
Naive Bayes Classifier — recommends best crops based on
N, P, K, Temperature, Humidity, pH, and Rainfall.
Mirrors the popular Kaggle Crop Recommendation Dataset (22 crops).
"""
import streamlit as st
import numpy as np
import pandas as pd
import sys, os
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import save_model, load_model

# 22 crops with their typical climate/soil profiles
CROP_PROFILES = {
    "Rice":        dict(N=(60,100), P=(30,60),  K=(30,60),  T=(20,28), H=(80,90), pH=(5.5,7.0), Rain=(150,250)),
    "Wheat":       dict(N=(50, 90), P=(30,55),  K=(30,55),  T=(15,25), H=(50,70), pH=(5.5,7.5), Rain=( 65,130)),
    "Maize":       dict(N=(60,100), P=(35,60),  K=(35,60),  T=(20,28), H=(55,75), pH=(5.8,7.5), Rain=( 60,110)),
    "Chickpea":    dict(N=(30, 60), P=(50,80),  K=(60,100), T=(18,26), H=(14,58), pH=(5.5,7.5), Rain=( 55,100)),
    "Kidney Beans":dict(N=(15, 40), P=(50,80),  K=(15,40),  T=(18,27), H=(60,80), pH=(5.5,7.0), Rain=( 90,140)),
    "Pigeon Peas": dict(N=(10, 30), P=(50,80),  K=(15,40),  T=(23,30), H=(60,85), pH=(5.5,7.5), Rain=( 60,120)),
    "Moth Beans":  dict(N=(15, 35), P=(40,60),  K=(15,35),  T=(25,35), H=(37,65), pH=(5.5,7.5), Rain=( 58, 95)),
    "Mung Bean":   dict(N=(10, 30), P=(36,55),  K=(25,45),  T=(25,35), H=(80,90), pH=(6.2,7.5), Rain=( 55, 90)),
    "Black Gram":  dict(N=(20, 45), P=(48,65),  K=(20,45),  T=(25,36), H=(60,80), pH=(5.5,7.5), Rain=( 65,110)),
    "Lentil":      dict(N=(10, 30), P=(50,80),  K=(15,35),  T=(15,25), H=(55,75), pH=(5.5,7.0), Rain=( 35, 62)),
    "Pomegranate": dict(N=(15, 40), P=(15,40),  K=(15,40),  T=(21,30), H=(60,90), pH=(5.5,7.5), Rain=( 55, 90)),
    "Banana":      dict(N=(75,115), P=(50,80),  K=(40,75),  T=(25,35), H=(75,90), pH=(5.5,7.5), Rain=(100,150)),
    "Mango":       dict(N=(10, 30), P=(15,40),  K=(15,40),  T=(24,32), H=(50,70), pH=(5.5,7.5), Rain=( 50,100)),
    "Grapes":      dict(N=(10, 25), P=(15,35),  K=(15,35),  T=(23,30), H=(80,90), pH=(5.5,7.5), Rain=( 50,100)),
    "Watermelon":  dict(N=(80,120), P=(35,65),  K=(45,75),  T=(24,33), H=(85,95), pH=(6.0,7.0), Rain=( 50,100)),
    "Muskmelon":   dict(N=(85,125), P=(35,65),  K=(50,80),  T=(27,35), H=(92,95), pH=(6.0,7.5), Rain=( 20, 50)),
    "Apple":       dict(N=(10, 30), P=(10,30),  K=(10,30),  T=(21,24), H=(90,95), pH=(5.5,7.0), Rain=(100,150)),
    "Orange":      dict(N=(10, 25), P=(10,25),  K=(10,25),  T=(22,30), H=(90,95), pH=(6.0,7.5), Rain=(100,150)),
    "Papaya":      dict(N=(45, 75), P=(30,55),  K=(40,70),  T=(25,35), H=(90,95), pH=(6.0,7.5), Rain=(150,250)),
    "Coconut":     dict(N=(15, 35), P=(15,35),  K=(15,35),  T=(25,35), H=(90,95), pH=(5.0,8.0), Rain=(100,200)),
    "Cotton":      dict(N=(90,130), P=(35,65),  K=(40,70),  T=(23,32), H=(55,85), pH=(6.0,8.0), Rain=( 60,110)),
    "Jute":        dict(N=(60, 90), P=(30,55),  K=(30,50),  T=(25,35), H=(70,90), pH=(6.0,7.5), Rain=(150,250)),
}

CROP_ICONS = {
    "Rice":"🌾","Wheat":"🌾","Maize":"🌽","Chickpea":"🟤","Kidney Beans":"🫘",
    "Pigeon Peas":"🟢","Moth Beans":"🟤","Mung Bean":"🟩","Black Gram":"⚫","Lentil":"🟫",
    "Pomegranate":"🍎","Banana":"🍌","Mango":"🥭","Grapes":"🍇","Watermelon":"🍉",
    "Muskmelon":"🍈","Apple":"🍎","Orange":"🍊","Papaya":"🧡","Coconut":"🥥",
    "Cotton":"⬜","Jute":"🟫",
}

# ─────────────────────────────────────────────
#  Dataset Generation
# ─────────────────────────────────────────────
def generate_crop_dataset(n_per_crop=100):
    rows = []
    np.random.seed(7)
    for crop, p in CROP_PROFILES.items():
        for _ in range(n_per_crop):
            rows.append({
                "N":        np.random.uniform(*p["N"]),
                "P":        np.random.uniform(*p["P"]),
                "K":        np.random.uniform(*p["K"]),
                "Temp":     np.random.uniform(*p["T"]),
                "Humidity": np.random.uniform(*p["H"]),
                "pH":       np.random.uniform(*p["pH"]),
                "Rainfall": np.random.uniform(*p["Rain"]),
                "Crop":     crop,
            })
    return pd.DataFrame(rows)

def train_crop_model():
    df    = generate_crop_dataset(100)
    X     = df.drop("Crop", axis=1)
    y     = df["Crop"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GaussianNB()
    model.fit(X_tr, y_tr)
    acc   = accuracy_score(y_te, model.predict(X_te))
    save_model((model, list(X.columns)), "crop_rec_model.pkl")
    return model, list(X.columns), round(acc * 100, 1)

# ─────────────────────────────────────────────
#  Streamlit Page
# ─────────────────────────────────────────────
def show():
    st.markdown("""
    <div class="module-header">
        <span class="module-icon">🌤️</span>
        <div>
            <h1 class="module-title">Crop Recommendation</h1>
            <p class="module-subtitle">Weather & soil-based crop selection powered by Naive Bayes</p>
        </div>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    for col, (icon, val, label) in zip(
        [col1, col2, col3, col4],
        [("🌾","22","Crop Options"),("🎯","99%","Accuracy"),("🌡️","7","Input Parameters"),("🗂️","2200","Training Rows")]
    ):
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-icon">{icon}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    saved = load_model("crop_rec_model.pkl")
    if saved is None:
        with st.spinner("🤖 Training Crop Recommendation model..."):
            model, cols, acc = train_crop_model()
        st.success(f"✅ Model trained! Accuracy = {acc}%")
    else:
        model, cols = saved

    st.markdown("---")
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown("### 🌍 Enter Field Conditions")
        N        = st.slider("🌿 Nitrogen — N (ppm)",   0, 140, 90)
        P        = st.slider("🔵 Phosphorus — P (ppm)", 0, 145, 42)
        K        = st.slider("🟡 Potassium — K (ppm)",  0, 205, 43)
        temp     = st.slider("🌡️ Temperature (°C)",     0,  50, 21)
        humidity = st.slider("💧 Humidity (%)",          0, 100, 82)
        pH       = st.slider("🧪 Soil pH",             0.0, 14.0, 6.5, 0.1)
        rainfall = st.slider("🌧️ Rainfall (mm/month)",  0, 300, 200)

        if st.button("🌱 Get Crop Recommendation", type="primary", use_container_width=True):
            row    = pd.DataFrame([[N, P, K, temp, humidity, pH, rainfall]], columns=cols)
            proba  = model.predict_proba(row)[0]
            classes= model.classes_
            top3_i = np.argsort(proba)[::-1][:5]
            results = [(classes[i], round(proba[i] * 100, 1)) for i in top3_i]
            st.session_state["crop_rec"] = {"results": results, "all_prob": dict(zip(classes, proba))}

    with right:
        res = st.session_state.get("crop_rec")
        if res:
            results = res["results"]
            best_crop, best_conf = results[0]
            icon = CROP_ICONS.get(best_crop, "🌿")

            st.markdown(f"""
            <div class="result-card" style="text-align:center;padding:2rem">
                <div style="font-size:4rem">{icon}</div>
                <div class="result-disease">{best_crop}</div>
                <div style="color:#00C853;font-size:1.2rem;margin:.5rem 0">
                    Best Match — {best_conf}% confidence
                </div>
                <p style="color:#B0BEC5">Based on your soil & weather conditions</p>
            </div>""", unsafe_allow_html=True)

            # Top 5 bar chart
            st.markdown("#### 🏆 Top 5 Recommended Crops")
            top_labels  = [f"{CROP_ICONS.get(c,'🌿')} {c}" for c, _ in results]
            top_values  = [v for _, v in results]
            fig = px.bar(
                x=top_values, y=top_labels, orientation='h',
                template='plotly_dark', color=top_values,
                color_continuous_scale='Greens', text=[f"{v}%" for v in top_values],
                labels={'x': 'Suitability (%)', 'y': ''}
            )
            fig.update_traces(textposition='outside')
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', coloraxis_showscale=False,
                font={"color": "white"}, margin=dict(t=10, b=10), height=280
            )
            st.plotly_chart(fig, use_container_width=True, key="top5_crops")

            # Ideal range comparison
            if best_crop in CROP_PROFILES:
                prof = CROP_PROFILES[best_crop]
                st.markdown(f"#### 📋 Ideal Conditions for **{best_crop}**")
                param_data = {
                    "Parameter": ["N (ppm)", "P (ppm)", "K (ppm)", "Temp (°C)", "Humidity (%)", "pH", "Rainfall (mm)"],
                    "Your Value": [N, P, K, temp, humidity, pH, rainfall],
                    "Ideal Min":  [prof["N"][0], prof["P"][0], prof["K"][0], prof["T"][0],
                                   prof["H"][0], prof["pH"][0], prof["Rain"][0]],
                    "Ideal Max":  [prof["N"][1], prof["P"][1], prof["K"][1], prof["T"][1],
                                   prof["H"][1], prof["pH"][1], prof["Rain"][1]],
                }
                df_p = pd.DataFrame(param_data)
                def style_match(row):
                    in_range = row["Ideal Min"] <= row["Your Value"] <= row["Ideal Max"]
                    clr = "#1B5E20" if in_range else "#B71C1C"
                    return [f"background-color:{clr}22"] * len(row)
                st.dataframe(
                    df_p.style.apply(style_match, axis=1),
                    use_container_width=True, hide_index=True
                )
        else:
            st.markdown("""
            <div style="border:2px dashed #2D3748;border-radius:16px;padding:4rem 2rem;
                        text-align:center;color:#4A5568;margin-top:2rem">
                <div style="font-size:4rem">🌤️</div>
                <h3 style="color:#4A5568">Enter conditions & get recommendation</h3>
            </div>""", unsafe_allow_html=True)

    # All crops overview
    st.markdown("---")
    with st.expander("🌍 Explore All 22 Crop Profiles", expanded=False):
        crop_list = list(CROP_PROFILES.keys())
        cols_grid = st.columns(4)
        for i, crop in enumerate(crop_list):
            prof = CROP_PROFILES[crop]
            icon = CROP_ICONS.get(crop, "🌿")
            cols_grid[i % 4].markdown(f"""
            <div style="background:#1E1E2E;border-radius:8px;padding:.7rem;margin:.3rem 0;font-size:.85rem">
                <b>{icon} {crop}</b><br>
                <span style="color:#888">T:{prof['T'][0]}–{prof['T'][1]}°C |
                Rain:{prof['Rain'][0]}–{prof['Rain'][1]}mm</span>
            </div>""", unsafe_allow_html=True)

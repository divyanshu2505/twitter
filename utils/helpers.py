"""
Shared utility functions for Smart Agriculture AI System
"""
import os
import joblib
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

def save_model(model, filename):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    return path

def load_model(filename):
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        return joblib.load(path)
    return None

def confidence_gauge(value, title="Confidence"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'color': 'white', 'size': 16}},
        number={'suffix': '%', 'font': {'color': 'white', 'size': 28}},
        gauge={
            'axis': {'range': [0, 100], 'tickcolor': 'white', 'tickfont': {'color': 'white'}},
            'bar': {'color': "#00C853"},
            'bgcolor': "#1E1E2E",
            'steps': [
                {'range': [0, 40], 'color': '#B71C1C'},
                {'range': [40, 70], 'color': '#F57F17'},
                {'range': [70, 100], 'color': '#1B5E20'},
            ],
            'threshold': {'line': {'color': "white", 'width': 3}, 'thickness': 0.75, 'value': value * 100},
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=220,
        margin=dict(t=40, b=10, l=20, r=20)
    )
    return fig

def bar_chart(labels, values, title, color_scale='Greens'):
    fig = px.bar(
        x=labels, y=values, title=title,
        color=values, color_continuous_scale=color_scale,
        template='plotly_dark'
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(20,20,40,0.8)',
        font={'color': 'white'},
        showlegend=False,
        coloraxis_showscale=False,
        margin=dict(t=50, b=30, l=20, r=20)
    )
    return fig

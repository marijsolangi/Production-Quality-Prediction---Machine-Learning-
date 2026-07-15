#!/usr/bin/env python3
"""
================================================================================
Production Quality Prediction - Real-Time Monitoring Dashboard
================================================================================
File: dashboard/app.py
Author: Muhammad Marij
Email: mohammedmarij@gmail.com

This Streamlit app simulates a live manufacturing monitoring system.
It feeds in parts one at a time from the test set and flags predicted
defects in real-time, directly mirroring an industrial AI monitoring system.

Usage:
    cd dashboard && streamlit run app.py

Requirements:
    pip install streamlit plotly
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Manufacturing Quality Monitor",
    page_icon="🏭",
    layout="wide"
)

# =============================================================================
# LOAD MODEL AND DATA
# =============================================================================

@st.cache_resource
def load_model():
    """Load the trained model and preprocessing artifacts."""
    model = joblib.load('../models/xgboost_smote.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    features = joblib.load('../models/selected_features.pkl')
    return model, scaler, features

@st.cache_data
def load_data():
    """Load test data for simulation."""
    X_test = pd.read_parquet('../data/processed/X_test.parquet')
    y_test = pd.read_parquet('../data/processed/y_test.parquet')['Response']
    return X_test, y_test

# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.title("⚙️ Control Panel")

# Load data
model, scaler, features = load_model()
X_test, y_test = load_data()
X_test_sel = X_test[features]

# Simulation settings
st.sidebar.markdown("---")
st.sidebar.subheader("Simulation Settings")
speed = st.sidebar.slider("Processing Speed (parts/sec)", 1, 50, 10)
threshold = st.sidebar.slider("Defect Threshold", 0.0, 1.0, 0.5, 0.05)
show_shap = st.sidebar.checkbox("Show SHAP Explanations", value=True)

# Model info
st.sidebar.markdown("---")
st.sidebar.subheader("Model Info")
st.sidebar.write(f"Model: XGBoost (SMOTE)")
st.sidebar.write(f"Features: {len(features)}")
st.sidebar.write(f"Test samples: {len(X_test):,}")

# =============================================================================
# MAIN DASHBOARD
# =============================================================================

st.title("🏭 Manufacturing Quality Prediction Dashboard")
st.markdown("""
Real-time defect detection monitoring system. Parts are fed from the test set
one at a time. The model predicts the probability of defect for each part.
""")

# Initialize session state for tracking
if 'processed' not in st.session_state:
    st.session_state.processed = 0
    st.session_state.defects_found = 0
    st.session_state.history = []
    st.session_state.current_idx = 0

# Control buttons
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("▶️ Start Monitoring", use_container_width=True):
        st.session_state.running = True
with col2:
    if st.button("⏸️ Pause", use_container_width=True):
        st.session_state.running = False
with col3:
    if st.button("🔄 Reset", use_container_width=True):
        st.session_state.processed = 0
        st.session_state.defects_found = 0
        st.session_state.history = []
        st.session_state.current_idx = 0
        st.session_state.running = False

# Metrics row
metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

with metric_col1:
    st.metric("Parts Processed", f"{st.session_state.processed:,}")
with metric_col2:
    st.metric("Defects Flagged", f"{st.session_state.defects_found:,}")
with metric_col3:
    defect_rate = (st.session_state.defects_found / max(st.session_state.processed, 1)) * 100
    st.metric("Defect Rate", f"{defect_rate:.2f}%")
with metric_col4:
    if st.session_state.history:
        avg_conf = np.mean([h['probability'] for h in st.session_state.history[-100:]])
    else:
        avg_conf = 0.0
    st.metric("Avg Confidence", f"{avg_conf:.3f}")

st.markdown("---")

# Real-time processing display
if st.session_state.get('running', False):
    # Process a batch of parts
    batch_size = speed
    start_idx = st.session_state.current_idx
    end_idx = min(start_idx + batch_size, len(X_test_sel))

    batch_data = X_test_sel.iloc[start_idx:end_idx]
    batch_labels = y_test.iloc[start_idx:end_idx]

    # Predict
    probabilities = model.predict_proba(batch_data)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    # Update tracking
    for i, (prob, pred, actual) in enumerate(zip(probabilities, predictions, batch_labels)):
        st.session_state.history.append({
            'part_id': start_idx + i,
            'probability': prob,
            'predicted': pred,
            'actual': actual,
            'flagged': pred == 1
        })

    st.session_state.processed += len(batch_data)
    st.session_state.defects_found += predictions.sum()
    st.session_state.current_idx = end_idx

    if st.session_state.current_idx >= len(X_test_sel):
        st.session_state.running = False
        st.success("All parts processed!")
    else:
        time.sleep(0.1)
        st.rerun()

# Visualization
if st.session_state.history:
    hist_df = pd.DataFrame(st.session_state.history)

    # Two-column layout
    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        st.subheader("📊 Defect Probability Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=hist_df['probability'],
            nbinsx=50,
            name='Predicted Probability',
            marker_color='steelblue'
        ))
        fig.add_vline(x=threshold, line_dash="dash", line_color="red",
                      annotation_text=f"Threshold = {threshold}")
        fig.update_layout(
            xaxis_title="Defect Probability",
            yaxis_title="Count",
            height=350
        )
        st.plotly_chart(fig, use_container_width=True)

    with viz_col2:
        st.subheader("📈 Processing Timeline")
        recent = hist_df.tail(100)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=recent['part_id'],
            y=recent['probability'],
            mode='lines+markers',
            name='Probability',
            line=dict(color='steelblue'),
            marker=dict(
                color=recent['flagged'].map({True: 'red', False: 'green'}),
                size=6
            )
        ))
        fig2.add_hline(y=threshold, line_dash="dash", line_color="red")
        fig2.update_layout(
            xaxis_title="Part ID",
            yaxis_title="Defect Probability",
            height=350
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Recent flagged parts table
    st.subheader("🚨 Recently Flagged Parts")
    flagged = hist_df[hist_df['flagged'] == True].tail(10)
    if not flagged.empty:
        st.dataframe(
            flagged[['part_id', 'probability', 'predicted', 'actual']]
            .style.background_gradient(subset=['probability'], cmap='Reds'),
            use_container_width=True
        )
    else:
        st.info("No defects flagged yet.")

else:
    st.info("Press 'Start Monitoring' to begin processing parts from the test set.")

# Footer
st.markdown("---")
st.caption("Manufacturing Quality Prediction System | Built with Streamlit & XGBoost")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from models import calculate_nca, calculate_validation_metrics, simulate_pkpd

st.set_page_config(page_title="Next-Gen PK/PD Studio", layout="wide")

st.title("Next-Gen PK/PD Modeling Studio")
st.caption("Cloud-Native 1-/2-Compartment PK + Sigmoid Emax PD & Hysteresis Simulator")

# --- SIDEBAR: PARAMETERS ---
st.sidebar.header("1. Model & Dosing")
model_type = st.sidebar.selectbox("PK Structural Model", ["1-Compartment", "2-Compartment"])
dose = st.sidebar.slider("Dose (mg)", 10.0, 1000.0, 250.0, step=10.0)
f_bio = st.sidebar.slider("Bioavailability (F)", 0.1, 1.0, 0.85, step=0.05)
t_end = st.sidebar.slider("Simulation Duration (h)", 6, 72, 24, step=6)

st.sidebar.header("2. Pharmacokinetic (PK) Parameters")
ka = st.sidebar.slider("Absorption Rate ka (1/h)", 0.1, 5.0, 1.2, step=0.1)
cl = st.sidebar.slider("Clearance CL (L/h)", 0.5, 30.0, 5.0, step=0.5)
vd = st.sidebar.slider("Central Volume Vd (L)", 5.0, 100.0, 20.0, step=1.0)

q, v2 = 0.0, 10.0
if model_type == "2-Compartment":
    q = st.sidebar.slider("Intercompartmental CL Q (L/h)", 0.5, 20.0, 4.0, step=0.5)
    v2 = st.sidebar.slider("Peripheral Volume V2 (L)", 5.0, 100.0, 30.0, step=1.0)

st.sidebar.header("3. Pharmacodynamic (PD) Parameters")
emax = st.sidebar.slider("Max Effect Emax (%)", 10.0, 100.0, 100.0, step=5.0)
ec50 = st.sidebar.slider("EC50 (mg/L)", 0.5, 20.0, 4.0, step=0.5)
hill = st.sidebar.slider("Hill Coefficient (n)", 0.5, 4.0, 1.5, step=0.1)
ke0 = st.sidebar.slider("Effect-Site ke0 (1/h)", 0.05, 5.0, 0.4, step=0.05)

# --- RUN SIMULATION ---
time_grid = np.linspace(0, t_end, 241)
cp, ce, effect = simulate_pkpd(
    time_grid, dose, f_bio, ka, cl, vd, q, v2, emax, ec50, hill, ke0, model_type
)
nca = calculate_nca(time_grid, cp)
t_half = 0.693 * vd / cl

# --- TOP KPI METRICS ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Cmax (mg/L)", f"{nca['Cmax']:.2f}")
m2.metric("Tmax (h)", f"{nca['Tmax']:.2f}")
m3.metric("AUC(0-t) (mg·h/L)", f"{nca['AUC_0_t']:.2f}")
m4.metric("Est. t½ (h)", f"{t_half:.2f}")

# --- TABS ---
tab1, tab2, tab3 = st.tabs(["PK/PD Profile", "Hysteresis Loop", "CSV Validation & Export"])

with tab1:
    log_scale = st.checkbox("Semi-Log Scale for Concentration (Y1 Axis)")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=time_grid, y=cp, name="Plasma Cp (mg/L)", line=dict(color="#1f77b4", width=3)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=time_grid, y=effect, name="Effect E (%)", line=dict(color="#d62728", width=3, dash="dash")
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=f"{model_type} PK + Sigmoid Emax PD Profile",
        xaxis_title="Time (hours)",
        height=460,
        hovermode="x unified",
    )
    fig.update_yaxes(
        title_text="Plasma Concentration Cp (mg/L)",
        type="log" if log_scale else "linear",
        secondary_y=False,
    )
    fig.update_yaxes(title_text="Pharmacological Effect (%)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.write(
        "The **Hysteresis Loop** visualizes the time lag between plasma concentration ($C_p$) and effect ($E$). "
        "Lower $k_{e0}$ values create a wider counter-clockwise loop."
    )
    fig_h = go.Figure()
    fig_h.add_trace(
        go.Scatter(x=cp, y=effect, mode="lines+markers", name="Cp vs Effect", line=dict(color="#2ca02c", width=2.5))
    )
    fig_h.update_layout(
        title="PK/PD Hysteresis Loop (Effect vs Plasma Concentration)",
        xaxis_title="Plasma Concentration Cp (mg/L)",
        yaxis_title="Pharmacological Effect (%)",
        height=450,
    )
    st.plotly_chart(fig_h, use_container_width=True)

with tab3:
    st.subheader("Upload Observed CSV Data for Validation")
    st.write("Upload a CSV with columns `Time` and `Conc` to compute **R², RMSE, AFE, and AAFE**.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df_obs = pd.read_csv(uploaded)
        if {"Time", "Conc"}.issubset(df_obs.columns):
            pred_at_obs = np.interp(df_obs["Time"], time_grid, cp)
            metrics = calculate_validation_metrics(df_obs["Conc"], pred_at_obs)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("R²", f"{metrics['R²']:.3f}")
            c2.metric("RMSE", f"{metrics['RMSE']:.3f}")
            c3.metric("AFE (Bias)", f"{metrics['AFE']:.3f}")
            c4.metric("AAFE (Accuracy)", f"{metrics['AAFE']:.3f}")
            df_obs["Predicted_Cp"] = pred_at_obs
            st.dataframe(df_obs, use_container_width=True)
        else:
            st.error("CSV must contain 'Time' and 'Conc' columns.")

    st.divider()
    export_df = pd.DataFrame({"Time_h": time_grid, "Cp_mg_L": cp, "Ce_mg_L": ce, "Effect_pct": effect})
    st.download_button(
        label="Download Simulation Data (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="pkpd_simulation_results.csv",
        mime="text/csv",
    )

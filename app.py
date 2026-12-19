import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from models import (
    calculate_nca,
    calculate_validation_metrics,
    fit_release_models,
    simulate_pkpd,
)

st.set_page_config(page_title="Pharma Modeling & Optimization Studio", layout="wide")
st.title("Pharmaceutical PK/PD, Release Kinetics & Optimization Studio")

main_tab1, main_tab2, main_tab3 = st.tabs(
    [
        "1. PK/PD Modeling",
        "2. Kinetics of Release",
        "3. Ishikawa (Fishbone) Optimization",
    ]
)

# ==========================================================
# TAB 1: PK/PD MODELING
# ==========================================================
with main_tab1:
    c_ctrl, c_plot = st.columns([1, 2.6])
    with c_ctrl:
        st.subheader("Model & Parameters")
        model_type = st.selectbox("PK Structural Model", ["1-Compartment", "2-Compartment"])
        dose = st.slider("Dose (mg)", 10.0, 1000.0, 250.0, step=10.0)
        f_bio = st.slider("Bioavailability (F)", 0.1, 1.0, 0.85, step=0.05)
        t_end = st.slider("Simulation Duration (h)", 6, 72, 24, step=6)
        ka = st.slider("Absorption Rate ka (1/h)", 0.1, 5.0, 1.2, step=0.1)
        cl = st.slider("Clearance CL (L/h)", 0.5, 30.0, 5.0, step=0.5)
        vd = st.slider("Central Volume Vd (L)", 5.0, 100.0, 20.0, step=1.0)
        q, v2 = 0.0, 10.0
        if model_type == "2-Compartment":
            q = st.slider("Intercompartmental CL Q (L/h)", 0.5, 20.0, 4.0, step=0.5)
            v2 = st.slider("Peripheral Volume V2 (L)", 5.0, 100.0, 30.0, step=1.0)
        emax = st.slider("Max Effect Emax (%)", 10.0, 100.0, 100.0, step=5.0)
        ec50 = st.slider("EC50 (mg/L)", 0.5, 20.0, 4.0, step=0.5)
        hill = st.slider("Hill Coefficient (n)", 0.5, 4.0, 1.5, step=0.1)
        ke0 = st.slider("Effect-Site ke0 (1/h)", 0.05, 5.0, 0.4, step=0.05)

    time_grid = np.linspace(0, t_end, 241)
    cp, ce, effect = simulate_pkpd(
        time_grid, dose, f_bio, ka, cl, vd, q, v2, emax, ec50, hill, ke0, model_type
    )
    nca = calculate_nca(time_grid, cp)
    t_half = 0.693 * vd / cl

    with c_plot:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cmax (mg/L)", f"{nca['Cmax']:.2f}")
        m2.metric("Tmax (h)", f"{nca['Tmax']:.2f}")
        m3.metric("AUC(0-t) (mg·h/L)", f"{nca['AUC_0_t']:.2f}")
        m4.metric("Est. t½ (h)", f"{t_half:.2f}")

        sub1, sub2, sub3 = st.tabs(["PK/PD Profile", "Hysteresis Loop", "CSV Validation & Export"])
        with sub1:
            log_scale = st.checkbox("Semi-Log Scale (Cp)")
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
                xaxis_title="Time (h)",
                height=420,
                hovermode="x unified",
            )
            fig.update_yaxes(title_text="Cp (mg/L)", type="log" if log_scale else "linear", secondary_y=False)
            fig.update_yaxes(title_text="Effect (%)", secondary_y=True)
            st.plotly_chart(fig, use_container_width=True)

        with sub2:
            fig_h = go.Figure()
            fig_h.add_trace(
                go.Scatter(x=cp, y=effect, mode="lines+markers", name="Cp vs Effect", line=dict(color="#2ca02c"))
            )
            fig_h.update_layout(
                title="PK/PD Hysteresis Loop", xaxis_title="Plasma Cp (mg/L)", yaxis_title="Effect (%)", height=420
            )
            st.plotly_chart(fig_h, use_container_width=True)

        with sub3:
            uploaded_pk = st.file_uploader("Upload Observed CSV (`Time`, `Conc`)", type=["csv"], key="pk_csv")
            if uploaded_pk is not None:
                df_obs = pd.read_csv(uploaded_pk)
                if {"Time", "Conc"}.issubset(df_obs.columns):
                    pred = np.interp(df_obs["Time"], time_grid, cp)
                    met = calculate_validation_metrics(df_obs["Conc"], pred)
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("R²", f"{met['R²']:.3f}")
                    k2.metric("RMSE", f"{met['RMSE']:.3f}")
                    k3.metric("AFE", f"{met['AFE']:.3f}")
                    k4.metric("AAFE", f"{met['AAFE']:.3f}")
                else:
                    st.error("CSV must contain 'Time' and 'Conc' columns.")
            export_df = pd.DataFrame({"Time_h": time_grid, "Cp_mg_L": cp, "Ce_mg_L": ce, "Effect_pct": effect})
            st.download_button(
                "Download PK/PD CSV", export_df.to_csv(index=False).encode("utf-8"), "pkpd_results.csv", "text/csv"
            )

# ==========================================================
# TAB 2: KINETICS OF RELEASE
# ==========================================================
with main_tab2:
    st.subheader("Drug Release Kinetics Model Fitting")
    st.write(
        "Compare **Zero-Order, First-Order, Higuchi, Korsmeyer–Peppas, Weibull, Gompertz, and Hopfenberg** "
        "on your dissolution dataset."
    )

    sample_df = pd.DataFrame(
        {
            "Time": [0.5, 1, 2, 4, 6, 8, 10, 12],
            "Release_pct": [18.5, 29.2, 43.8, 62.1, 74.5, 83.0, 89.4, 93.8],
        }
    )

    uploaded_rel = st.file_uploader("Upload Release CSV (`Time`, `Release_pct`)", type=["csv"], key="rel_csv")
    df_rel = pd.read_csv(uploaded_rel) if uploaded_rel is not None else sample_df

    if {"Time", "Release_pct"}.issubset(df_rel.columns):
        results = fit_release_models(df_rel["Time"], df_rel["Release_pct"])
        summary_rows = [
            {"Model": name, "R²": round(info["R²"], 4), "RMSE": round(info["RMSE"], 4), "Parameters": info["Parameters"]}
            for name, info in results.items()
        ]
        summary_df = pd.DataFrame(summary_rows).sort_values("R²", ascending=False).reset_index(drop=True)
        best_model = summary_df.iloc[0]["Model"]

        st.success(f"Best-Fit Model by R²: **{best_model}** (R² = {summary_df.iloc[0]['R²']:.4f})")
        st.dataframe(summary_df, use_container_width=True)

        selected_models = st.multiselect(
            "Select models to overlay on plot",
            list(results.keys()),
            default=summary_df["Model"].head(3).tolist(),
        )
        fig_r = go.Figure()
        fig_r.add_trace(
            go.Scatter(
                x=df_rel["Time"],
                y=df_rel["Release_pct"],
                mode="markers",
                name="Observed Data",
                marker=dict(size=10, color="black"),
            )
        )
        for mname in selected_models:
            info = results[mname]
            fig_r.add_trace(
                go.Scatter(
                    x=info["t_smooth"],
                    y=info["y_smooth"],
                    mode="lines",
                    name=f"{mname} (R²={info['R²']:.3f})",
                )
            )
        fig_r.update_layout(
            title="Drug Release Profile & Kinetic Model Fits",
            xaxis_title="Time (h)",
            yaxis_title="Cumulative Drug Release (%)",
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_r, use_container_width=True)
    else:
        st.error("CSV must contain 'Time' and 'Release_pct' columns.")

# ==========================================================
# TAB 3: ISHIKAWA (FISHBONE) DIAGRAM
# ==========================================================
with main_tab3:
    st.subheader("Ishikawa (Fishbone) Diagram — Pharmaceutical Optimization")
    problem = st.text_input("Target Response / Problem Statement (Fish Head)", "Optimize Sustained-Release Dissolution")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        mat = st.text_area("Material (API / Excipients)", "Polymer grade\nDrug solubility\nParticle size\nPlasticizer %")
        meth = st.text_area("Method (Process)", "Granulation time\nCompression force\nDrying temp\nCoating speed")
    with col_b:
        mach = st.text_area("Machine (Equipment)", "Tablet press speed\nBlender RPM\nFluid bed airflow\nDie/punch wear")
        meas = st.text_area("Measurement (QC / Analytical)", "Dissolution apparatus\nRPM & media pH\nUV/HPLC calibration\nSampling time")
    with col_c:
        env = st.text_area("Environment", "Relative humidity\nRoom temperature\nAirflow / dust")
        man = st.text_area("Manpower (Operator)", "Analyst training\nSOP adherence\nBatch sampling")

    categories = {
        "Material": [x.strip() for x in mat.splitlines() if x.strip()],
        "Method": [x.strip() for x in meth.splitlines() if x.strip()],
        "Machine": [x.strip() for x in mach.splitlines() if x.strip()],
        "Measurement": [x.strip() for x in meas.splitlines() if x.strip()],
        "Environment": [x.strip() for x in env.splitlines() if x.strip()],
        "Manpower": [x.strip() for x in man.splitlines() if x.strip()],
    }

    fig_fish = go.Figure()
    # Main spine
    fig_fish.add_trace(
        go.Scatter(x=[0, 10], y=[0, 0], mode="lines", line=dict(color="#1f2937", width=4), showlegend=False)
    )
    # Fish head box
    fig_fish.add_annotation(
        x=10.2,
        y=0,
        text=f"<b>{problem}</b>",
        showarrow=False,
        xanchor="left",
        align="left",
        bgcolor="#dbeafe",
        bordercolor="#1d4ed8",
        borderwidth=2,
        borderpad=8,
        font=dict(size=13, color="#1e3a8a"),
    )

    bones = [
        ("Material", 2.0, 1),
        ("Method", 5.2, 1),
        ("Machine", 8.4, 1),
        ("Measurement", 2.0, -1),
        ("Environment", 5.2, -1),
        ("Manpower", 8.4, -1),
    ]

    for cat, x_end, direction in bones:
        x_start, y_start = x_end - 1.2, 3.2 * direction
        fig_fish.add_trace(
            go.Scatter(
                x=[x_start, x_end], y=[y_start, 0], mode="lines", line=dict(color="#374151", width=2.5), showlegend=False
            )
        )
        fig_fish.add_annotation(
            x=x_start,
            y=y_start + 0.35 * direction,
            text=f"<b>{cat}</b>",
            showarrow=False,
            font=dict(size=13, color="#111827"),
        )
        items = categories.get(cat, [])
        for i, item in enumerate(items[:5]):
            frac = (i + 1) / (len(items[:5]) + 1)
            bx = x_start + frac * (x_end - x_start)
            by = y_start * (1 - frac)
            fig_fish.add_trace(
                go.Scatter(
                    x=[bx - 0.9, bx], y=[by, by], mode="lines", line=dict(color="#6b7280", width=1.2), showlegend=False
                )
            )
            fig_fish.add_annotation(
                x=bx - 0.95, y=by, text=item, showarrow=False, xanchor="right", font=dict(size=10.5, color="#374151")
            )

    fig_fish.update_layout(
        title="Ishikawa (Fishbone) Diagram",
        xaxis=dict(visible=False, range=[-1.5, 13.8]),
        yaxis=dict(visible=False, range=[-4.2, 4.2]),
        height=540,
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig_fish, use_container_width=True)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from models import (
    calculate_f1_f2,
    calculate_main_effects,
    calculate_nca,
    calculate_validation_metrics,
    fit_arrhenius,
    fit_freundlich,
    fit_quadratic_rsm,
    fit_release_models,
    generate_bbd,
    generate_ccd,
    generate_doehlert,
    generate_fractional_factorial,
    generate_full_factorial,
    generate_plackett_burman,
    generate_taguchi_array,
    simulate_monte_carlo,
    simulate_pkpd,
    wagner_nelson_fa,
)

st.set_page_config(page_title="Pharma Modeling & QbD Studio", layout="wide")
st.title("Pharmaceutical PK/PD, Release Kinetics, QbD & Pre-Formulation Studio")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. PK/PD, Multi-Dose & IVIVC",
    "2. Release Kinetics & f1/f2",
    "3. QbD: Fishbone, FMEA & DoE",
    "4. Pre-Formulation & Stability",
])

# ==========================================================
# TAB 1: ADVANCED PK/PD, MULTI-DOSE, MONTE CARLO & IVIVC
# ==========================================================
with tab1:
    c_ctrl, c_plot = st.columns([1, 2.7])
    with c_ctrl:
        st.subheader("PK/PD & Regimen")
        model_type = st.selectbox("PK Model", ["1-Compartment", "2-Compartment"])
        dose = st.slider("Dose (mg)", 10.0, 1000.0, 250.0, step=10.0)
        f_bio = st.slider("Bioavailability (F)", 0.1, 1.0, 0.85, step=0.05)
        n_doses = st.slider("Number of Doses", 1, 10, 4)
        tau = st.slider("Dosing Interval τ (h)", 4.0, 24.0, 12.0, step=2.0)
        t_end = st.slider("Duration (h)", 12, 120, int(max(24, n_doses * tau)), step=6)
        ka = st.slider("ka (1/h)", 0.1, 5.0, 1.2, step=0.1)
        cl = st.slider("CL (L/h)", 0.5, 30.0, 5.0, step=0.5)
        vd = st.slider("Vd (L)", 5.0, 100.0, 20.0, step=1.0)
        q, v2 = 0.0, 10.0
        if model_type == "2-Compartment":
            q = st.slider("Q (L/h)", 0.5, 20.0, 4.0, step=0.5)
            v2 = st.slider("V2 (L)", 5.0, 100.0, 30.0, step=1.0)
        emax = st.slider("Emax (%)", 10.0, 100.0, 100.0, step=5.0)
        ec50 = st.slider("EC50 (mg/L)", 0.5, 20.0, 4.0, step=0.5)
        hill = st.slider("Hill (n)", 0.5, 4.0, 1.5, step=0.1)
        ke0 = st.slider("ke0 (1/h)", 0.05, 5.0, 0.4, step=0.05)
        show_mc = st.checkbox("Show Virtual Population Band (Monte Carlo)", False)
        cv_pct = st.slider("Inter-individual %CV (CL & Vd)", 5, 50, 20) if show_mc else 20

    time_grid = np.linspace(0, t_end, 241)
    cp, ce, effect = simulate_pkpd(
        time_grid, dose, f_bio, ka, cl, vd, q, v2, emax, ec50, hill, ke0,
        model_type, n_doses=n_doses, tau=tau,
    )
    nca = calculate_nca(time_grid, cp)
    t_half = 0.693 * vd / cl

    with c_plot:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cmax (mg/L)", f"{nca['Cmax']:.2f}")
        m2.metric("Tmax (h)", f"{nca['Tmax']:.2f}")
        m3.metric("AUC(0-t)", f"{nca['AUC_0_t']:.2f}")
        m4.metric("Est. t½ (h)", f"{t_half:.2f}")

        st1, st2, st3, st4 = st.tabs([
            "PK/PD Profile",
            "Hysteresis Loop",
            "IVIVC (Wagner–Nelson)",
            "CSV Validation",
        ])
        with st1:
            mec = st.number_input("MEC (Min Effective Conc, mg/L)", 0.0, 50.0, 2.0)
            mtc = st.number_input("MTC (Min Toxic Conc, mg/L)", 0.0, 100.0, 15.0)
            log_scale = st.checkbox("Semi-Log Scale (Cp)")
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            if show_mc and n_doses == 1:
                p5, p50, p95 = simulate_monte_carlo(time_grid, dose, f_bio, ka, cl, vd, cv_pct=cv_pct)
                fig.add_trace(
                    go.Scatter(x=time_grid, y=p95, line=dict(width=0), showlegend=False),
                    secondary_y=False,
                )
                fig.add_trace(
                    go.Scatter(
                        x=time_grid, y=p5, fill="tonexty", fillcolor="rgba(31,119,180,0.18)",
                        line=dict(width=0), name="5th–95th %ile",
                    ),
                    secondary_y=False,
                )
            fig.add_trace(
                go.Scatter(x=time_grid, y=cp, name="Cp (mg/L)", line=dict(color="#1f77b4", width=3)),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=time_grid, y=effect, name="Effect (%)",
                    line=dict(color="#d62728", width=2.5, dash="dash"),
                ),
                secondary_y=True,
            )
            fig.add_hline(y=mec, line_dash="dot", line_color="green", annotation_text="MEC", secondary_y=False)
            fig.add_hline(y=mtc, line_dash="dot", line_color="red", annotation_text="MTC", secondary_y=False)
            fig.update_layout(
                title=f"{model_type} PK/PD ({n_doses} dose(s), τ={tau}h)",
                xaxis_title="Time (h)",
                height=430,
                hovermode="x unified",
            )
            fig.update_yaxes(title_text="Cp (mg/L)", type="log" if log_scale else "linear", secondary_y=False)
            fig.update_yaxes(title_text="Effect (%)", secondary_y=True)
            st.plotly_chart(fig, use_container_width=True)

            export_df = pd.DataFrame({
                "Time_h": time_grid,
                "Cp_mg_L": cp,
                "Ce_mg_L": ce,
                "Effect_pct": effect,
            })
            st.download_button(
                "Download PK/PD CSV",
                export_df.to_csv(index=False).encode("utf-8"),
                "pkpd_results.csv",
                "text/csv",
            )

        with st2:
            fig_h = go.Figure(go.Scatter(x=cp, y=effect, mode="lines+markers", line=dict(color="#2ca02c")))
            fig_h.update_layout(
                title="PK/PD Hysteresis Loop",
                xaxis_title="Cp (mg/L)",
                yaxis_title="Effect (%)",
                height=420,
            )
            st.plotly_chart(fig_h, use_container_width=True)

        with st3:
            st.write("Level A IVIVC using **Wagner–Nelson** deconvolution (`Fa` vs `Fd`).")
            default_ivivc = pd.DataFrame({
                "Time": [0.5, 1, 2, 4, 6, 8, 12],
                "Fd_pct": [15, 28, 45, 68, 82, 91, 98],
                "Cp_mg_L": [1.8, 3.2, 5.1, 6.4, 5.8, 4.7, 2.9],
            })
            up_iv = st.file_uploader("Upload IVIVC CSV (`Time`, `Fd_pct`, `Cp_mg_L`)", type=["csv"], key="iv_csv")
            df_iv = pd.read_csv(up_iv) if up_iv is not None else default_ivivc
            ke_iv = st.number_input("Elimination rate ke (1/h) for deconvolution", 0.01, 2.0, round(cl / vd, 3))
            if {"Time", "Fd_pct", "Cp_mg_L"}.issubset(df_iv.columns):
                fa = wagner_nelson_fa(df_iv["Time"], df_iv["Cp_mg_L"], ke_iv) * 100.0
                fd = df_iv["Fd_pct"].values
                slope, intercept = np.polyfit(fd, fa, 1)
                fa_pred = slope * fd + intercept
                ss_tot = np.sum((fa - np.mean(fa)) ** 2)
                r2_iv = 1.0 - np.sum((fa - fa_pred) ** 2) / ss_tot if ss_tot > 0 else 0.0
                st.metric("Level A IVIVC R²", f"{r2_iv:.4f}")
                fig_iv = go.Figure()
                fig_iv.add_trace(go.Scatter(x=fd, y=fa, mode="markers", name="Data (Fa vs Fd)", marker=dict(size=10)))
                fig_iv.add_trace(go.Scatter(x=fd, y=fa_pred, mode="lines", name=f"Linear Fit (R²={r2_iv:.3f})"))
                fig_iv.update_layout(
                    title="Level A IVIVC Correlation",
                    xaxis_title="Fraction Dissolved Fd (%)",
                    yaxis_title="Fraction Absorbed Fa (%)",
                    height=390,
                )
                st.plotly_chart(fig_iv, use_container_width=True)

        with st4:
            st.write("Upload observed plasma data (`Time`, `Conc`) to compute **R², RMSE, AFE, and AAFE**.")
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
                    df_obs["Predicted_Cp"] = pred
                    st.dataframe(df_obs, use_container_width=True)
                else:
                    st.error("CSV must contain 'Time' and 'Conc' columns.")

# ==========================================================
# TAB 2: RELEASE KINETICS (INDIVIDUAL GRAPHS) & f1 / f2
# ==========================================================
with tab2:
    sub_rk, sub_f2 = st.tabs(["Kinetic Model Fitting", "f1 / f2 Similarity Comparison"])
    with sub_rk:
        st.write(
            "Individual fit plots for **Zero-Order, First-Order, Higuchi, Korsmeyer–Peppas, Weibull, Gompertz, and Hopfenberg**."
        )
        sample_df = pd.DataFrame({
            "Time": [0.5, 1, 2, 4, 6, 8, 10, 12],
            "Release_pct": [18.5, 29.2, 43.8, 62.1, 74.5, 83.0, 89.4, 93.8],
        })
        up_rel = st.file_uploader("Upload Release CSV (`Time`, `Release_pct`)", type=["csv"], key="rel_csv")
        df_rel = pd.read_csv(up_rel) if up_rel is not None else sample_df

        if {"Time", "Release_pct"}.issubset(df_rel.columns):
            results = fit_release_models(df_rel["Time"], df_rel["Release_pct"])
            rows = [
                {
                    "Model": k,
                    "R²": round(v["R²"], 4),
                    "RMSE": round(v["RMSE"], 4),
                    "Parameters": v["Parameters"],
                }
                for k, v in results.items()
            ]
            sum_df = pd.DataFrame(rows).sort_values("R²", ascending=False).reset_index(drop=True)
            st.success(f"Best-Fit Model: **{sum_df.iloc[0]['Model']}** (R² = {sum_df.iloc[0]['R²']:.4f})")
            st.dataframe(sum_df, use_container_width=True)

            st.subheader("Individual Kinetic Model Plots")
            model_order = [
                "Zero-Order",
                "First-Order",
                "Higuchi",
                "Korsmeyer-Peppas",
                "Weibull",
                "Gompertz",
                "Hopfenberg",
            ]
            colors = {
                "Zero-Order": "#1f77b4",
                "First-Order": "#ff7f0e",
                "Higuchi": "#2ca02c",
                "Korsmeyer-Peppas": "#d62728",
                "Weibull": "#9467bd",
                "Gompertz": "#8c564b",
                "Hopfenberg": "#17becf",
            }

            cols = st.columns(2)
            for idx, mname in enumerate(model_order):
                info = results[mname]
                fig_ind = go.Figure()
                fig_ind.add_trace(
                    go.Scatter(
                        x=df_rel["Time"],
                        y=df_rel["Release_pct"],
                        mode="markers",
                        name="Observed",
                        marker=dict(size=8, color="black"),
                    )
                )
                fig_ind.add_trace(
                    go.Scatter(
                        x=info["t_smooth"],
                        y=info["y_smooth"],
                        mode="lines",
                        name=mname,
                        line=dict(color=colors[mname], width=2.8),
                    )
                )
                fig_ind.update_layout(
                    title=f"{mname}  |  R² = {info['R²']:.4f}  |  RMSE = {info['RMSE']:.2f}",
                    xaxis_title="Time (h)",
                    yaxis_title="Cumulative Release (%)",
                    height=320,
                    margin=dict(l=40, r=20, t=45, b=40),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )

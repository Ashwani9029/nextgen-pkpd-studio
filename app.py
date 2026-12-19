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

st.set_page_config(page_title="PharmIQ Studio", layout="wide")


def export_300dpi_button(fig, filename, label="📥 Download 300 DPI PNG"):
    """Renders a download button for a high-resolution (300 DPI-equivalent) PNG of any Plotly figure."""
    try:
        img_bytes = fig.to_image(format="png", scale=3, width=1000, height=600)
        st.download_button(
            label=label,
            data=img_bytes,
            file_name=f"{filename}.png",
            mime="image/png",
            key=f"dl_300_{filename}",
        )
    except Exception:
        st.caption("⚠️ Add `kaleido` to `requirements.txt` and reboot the app to enable 300 DPI PNG export.")


st.markdown(
    """
    <style>
    /* Faint molecular hexagon pattern on app canvas */
    .stApp {
        background-color: #F4F8FB;
        background-image: radial-gradient(rgba(13, 148, 136, 0.08) 1px, transparent 1px),
                          radial-gradient(rgba(15, 42, 68, 0.05) 1px, #F4F8FB 1px);
        background-size: 32px 32px;
        background-position: 0 0, 16px 16px;
    }

    /* Elevated white cards for KPI metrics */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #D9E6EE;
        border-top: 4px solid #0D9488;
        border-radius: 12px;
        padding: 14px 18px;
        box-shadow: 0 4px 12px rgba(15, 42, 68, 0.06);
    }
    [data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #0F2A44 !important;
    }

    /* Sleek pill-style tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E6F0F5;
        padding: 6px;
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        color: #0F2A44;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
    }

    /* Hero banner styling */
    .pharmiq-hero {
        background: linear-gradient(120deg, #0F2A44 0%, #0D6E7A 60%, #0D9488 100%);
        border-radius: 16px;
        padding: 26px 32px;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 10px 24px rgba(15, 42, 68, 0.16);
        margin-bottom: 18px;
    }
    .pharmiq-hero h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #FFFFFF;
    }
    .pharmiq-hero p {
        margin: 6px 0 0 0;
        font-size: 1rem;
        color: #CCFBF1;
    }
    .pharmiq-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.35);
        color: #FFFFFF;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-top: 10px;
        margin-right: 6px;
    }
    </style>

    <div class="pharmiq-hero">
      <div>
        <h1>PharmIQ Studio</h1>
        <p>Integrated PK/PD, Release Kinetics, QbD/DoE &amp; Pre-Formulation Workbench</p>
        <div>
          <span class="pharmiq-badge">PK/PD &amp; IVIVC</span>
          <span class="pharmiq-badge">7 Release Models</span>
          <span class="pharmiq-badge">Screening &amp; RSM DoE</span>
          <span class="pharmiq-badge">Stability &amp; Shelf-Life</span>
        </div>
      </div>
      <div style="min-width:190px; text-align:right;">
        <svg width="195" height="90" viewBox="0 0 195 90" fill="none" xmlns="http://www.w3.org/2000/svg">
          <polygon points="35,10 55,22 55,46 35,58 15,46 15,22" stroke="#99F6E4" stroke-width="2" fill="rgba(255,255,255,0.06)"/>
          <polygon points="75,32 95,44 95,68 75,80 55,68 55,44" stroke="#5EEAD4" stroke-width="2" fill="rgba(255,255,255,0.06)"/>
          <path d="M105 70 Q120 12, 138 30 T185 65" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" fill="none"/>
          <circle cx="122" cy="24" r="4" fill="#2DD4BF"/>
          <circle cx="145" cy="40" r="4" fill="#2DD4BF"/>
          <circle cx="170" cy="59" r="4" fill="#2DD4BF"/>
          <rect x="115" y="10" width="72" height="66" rx="8" stroke="rgba(255,255,255,0.28)" stroke-width="1.5"/>
        </svg>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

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

            b1, b2 = st.columns(2)
            with b1:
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
            with b2:
                export_300dpi_button(fig, "pharmiq_pkpd_profile", "📥 Export PK/PD (300 DPI PNG)")

        with st2:
            fig_h = go.Figure(go.Scatter(x=cp, y=effect, mode="lines+markers", line=dict(color="#2ca02c")))
            fig_h.update_layout(
                title="PK/PD Hysteresis Loop",
                xaxis_title="Cp (mg/L)",
                yaxis_title="Effect (%)",
                height=420,
            )
            st.plotly_chart(fig_h, use_container_width=True)
            export_300dpi_button(fig_h, "pharmiq_hysteresis", "📥 Export Hysteresis (300 DPI PNG)")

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
                export_300dpi_button(fig_iv, "pharmiq_ivivc_correlation", "📥 Export IVIVC (300 DPI PNG)")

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
                with cols[idx % 2]:
                    st.plotly_chart(fig_ind, use_container_width=True)
                    st.caption(f"**Fitted Parameters:** {info['Parameters']}")
                    export_300dpi_button(
                        fig_ind,
                        f"pharmiq_{mname.lower().replace('-', '_')}",
                        f"📥 {mname} (300 DPI)",
                    )
        else:
            st.error("CSV must contain 'Time' and 'Release_pct' columns.")

    with sub_f2:
        st.write("Compare Reference vs Test dissolution profiles using FDA/EMA-aligned **f1 (0–15)** and **f2 (50–100)**.")
        default_f2 = pd.DataFrame({
            "Time": [0.5, 1, 2, 4, 6, 8, 12],
            "Ref_pct": [18, 30, 46, 65, 78, 86, 95],
            "Test_pct": [16, 28, 43, 62, 75, 84, 93],
        })
        df_f2 = st.data_editor(default_f2, num_rows="dynamic", use_container_width=True)
        f1, f2 = calculate_f1_f2(df_f2["Ref_pct"], df_f2["Test_pct"])
        c1, c2, c3 = st.columns(3)
        c1.metric("f1 (Difference Factor)", f"{f1:.2f}")
        c2.metric("f2 (Similarity Factor)", f"{f2:.2f}")
        c3.metric("Assessment", "Similar" if (f1 <= 15 and f2 >= 50) else "Different")

# ==========================================================
# TAB 3: QbD — FISHBONE, FMEA & DoE (SCREENING + RSM + 4 PLOTS)
# ==========================================================
with tab3:
    q1, q2, q3 = st.tabs([
        "Ishikawa (Fishbone)",
        "FMEA Risk Matrix",
        "DoE Suite (Screening, RSM & 4 Plots)",
    ])

    with q1:
        problem = st.text_input("Target Response / Problem Statement", "Optimize Sustained-Release Dissolution")
        ca, cb, cc = st.columns(3)
        with ca:
            mat = st.text_area("Material", "Polymer grade\nDrug solubility\nParticle size\nPlasticizer %")
            meth = st.text_area("Method", "Granulation time\nCompression force\nDrying temp\nCoating speed")
        with cb:
            mach = st.text_area("Machine", "Tablet press speed\nBlender RPM\nAirflow\nDie/punch wear")
            meas = st.text_area("Measurement", "Dissolution RPM\nMedia pH\nUV/HPLC calibration\nSampling time")
        with cc:
            env = st.text_area("Environment", "Relative humidity\nRoom temperature\nAirflow / dust")
            man = st.text_area("Manpower", "Analyst training\nSOP adherence\nBatch sampling")
        cats = {
            k: [x.strip() for x in v.splitlines() if x.strip()]
            for k, v in [
                ("Material", mat), ("Method", meth), ("Machine", mach),
                ("Measurement", meas), ("Environment", env), ("Manpower", man),
            ]
        }
        fig_f = go.Figure(
            go.Scatter(x=[0, 10], y=[0, 0], mode="lines", line=dict(color="#1f2937", width=4), showlegend=False)
        )
        fig_f.add_annotation(
            x=10.2, y=0, text=f"<b>{problem}</b>", showarrow=False, xanchor="left",
            bgcolor="#dbeafe", bordercolor="#1d4ed8", borderwidth=2, borderpad=8,
            font=dict(size=13, color="#1e3a8a"),
        )
        for cat, xe, d in [
            ("Material", 2.0, 1), ("Method", 5.2, 1), ("Machine", 8.4, 1),
            ("Measurement", 2.0, -1), ("Environment", 5.2, -1), ("Manpower", 8.4, -1),
        ]:
            xs, ys = xe - 1.2, 3.0 * d
            fig_f.add_trace(go.Scatter(
                x=[xs, xe], y=[ys, 0], mode="lines", line=dict(color="#374151", width=2.5), showlegend=False,
            ))
            fig_f.add_annotation(x=xs, y=ys + 0.35 * d, text=f"<b>{cat}</b>", showarrow=False)
            for i, item in enumerate(cats[cat][:5]):
                fr = (i + 1) / (len(cats[cat][:5]) + 1)
                bx, by = xs + fr * (xe - xs), ys * (1 - fr)
                fig_f.add_trace(go.Scatter(
                    x=[bx - 0.9, bx], y=[by, by], mode="lines", line=dict(color="#6b7280", width=1.2), showlegend=False,
                ))
                fig_f.add_annotation(
                    x=bx - 0.95, y=by, text=item, showarrow=False, xanchor="right", font=dict(size=10.5),
                )
        fig_f.update_layout(
            title="Ishikawa (Fishbone) Diagram",
            xaxis=dict(visible=False, range=[-1.5, 13.8]),
            yaxis=dict(visible=False, range=[-4.0, 4.0]),
            height=480,
            plot_bgcolor="white",
        )
        st.plotly_chart(fig_f, use_container_width=True)
        export_300dpi_button(fig_f, "pharmiq_fishbone", "📥 Export Fishbone (300 DPI PNG)")

    with q2:
        st.write("Score **Severity (S)**, **Occurrence (O)**, and **Detection (D)** (1–10) to rank critical process parameters.")
        default_fmea = pd.DataFrame({
            "Variable": ["Polymer %", "Compression Force", "Media pH", "Particle Size"],
            "Severity (S)": [9, 7, 6, 8],
            "Occurrence (O)": [6, 5, 3, 5],
            "Detection (D)": [4, 4, 2, 5],
        })
        df_fmea = st.data_editor(default_fmea, num_rows="dynamic", use_container_width=True)
        df_fmea["RPN (S×O×D)"] = df_fmea["Severity (S)"] * df_fmea["Occurrence (O)"] * df_fmea["Detection (D)"]
        st.dataframe(df_fmea.sort_values("RPN (S×O×D)", ascending=False), use_container_width=True)

    with q3:
        st.subheader("DoE Suite: Screening, RSM & 4-Plot Optimization Dashboard")
        doe_category = st.radio(
            "Select DoE Phase",
            ["Screening Designs (Filter Variables)", "RSM Designs (Optimize Sweet Spot)"],
            horizontal=True,
        )

        if doe_category.startswith("Screening"):
            scr_type = st.selectbox(
                "Choose Screening Design",
                [
                    "Full Factorial (2^k)",
                    "Fractional Factorial (2^(k-1))",
                    "Plackett-Burman",
                    "Taguchi (L8 / L9)",
                ],
            )
            if scr_type == "Full Factorial (2^k)":
                k = st.slider("Number of Factors (k)", 2, 4, 3)
                df_design = generate_full_factorial(k)
            elif scr_type == "Fractional Factorial (2^(k-1))":
                k = st.slider("Number of Factors (k)", 3, 5, 4)
                df_design = generate_fractional_factorial(k)
            elif scr_type == "Plackett-Burman":
                k = st.slider("Number of Factors (k)", 3, 11, 6)
                df_design = generate_plackett_burman(k)
            else:
                arr = st.selectbox(
                    "Taguchi Orthogonal Array",
                    ["L8 (2-level, up to 7 factors)", "L9 (3-level, 4 factors)"],
                )
                df_design = generate_taguchi_array(arr)

            rng = np.random.default_rng(7)
            df_design["Response_Y"] = np.round(
                70
                + 8 * df_design["X1"]
                - 5 * df_design["X2"]
                + 3 * df_design["X1"] * df_design["X2"]
                + rng.normal(0, 1.5, len(df_design)),
                2,
            )
            edited_df = st.data_editor(df_design, num_rows="fixed", use_container_width=True)
            st.download_button(
                "Download Screening Matrix CSV",
                edited_df.to_csv(index=False).encode("utf-8"),
                "screening_design.csv",
                "text/csv",
            )
            factor_cols = [c for c in edited_df.columns if c != "Response_Y"]
            title_prefix = scr_type

        else:
            rsm_type = st.selectbox(
                "Choose RSM Design",
                [
                    "Central Composite Design (CCD)",
                    "Box-Behnken Design (BBD)",
                    "Doehlert Design (Hexagonal)",
                ],
            )
            if rsm_type.startswith("Central"):
                df_rsm = generate_ccd(n_factors=2, alpha=1.414, center_points=3)
            elif rsm_type.startswith("Box"):
                df_rsm = generate_bbd(center_points=3)
            else:
                df_rsm = generate_doehlert(center_points=2)

            df_rsm["Response_Y"] = np.round(
                82
                - 6 * df_rsm["X1"]
                - 4 * df_rsm["X2"]
                - 5 * (df_rsm["X1"] ** 2)
                - 4 * (df_rsm["X2"] ** 2)
                + 3 * df_rsm["X1"] * df_rsm["X2"],
                2,
            )
            edited_df = st.data_editor(df_rsm, num_rows="dynamic", use_container_width=True)
            st.download_button(
                "Download RSM Matrix CSV",
                edited_df.to_csv(index=False).encode("utf-8"),
                "rsm_design.csv",
                "text/csv",
            )
            factor_cols = [c for c in edited_df.columns if c != "Response_Y"]
            title_prefix = rsm_type

        if len(edited_df) >= 6 and {"X1", "X2"}.issubset(edited_df.columns):
            coeffs, r2_doe, _ = fit_quadratic_rsm(
                edited_df["X1"], edited_df["X2"], edited_df["Response_Y"]
            )
            st.success(f"Fitted Model (**{title_prefix}**, X1–X2) — **R² = {r2_doe:.4f}**")

            g1 = np.linspace(edited_df["X1"].min(), edited_df["X1"].max(), 35)
            g2 = np.linspace(edited_df["X2"].min(), edited_df["X2"].max(), 35)
            G1, G2 = np.meshgrid(g1, g2)
            Z = (
                coeffs[0]
                + coeffs[1] * G1
                + coeffs[2] * G2
                + coeffs[3] * G1**2
                + coeffs[4] * G2**2
                + coeffs[5] * G1 * G2
            )

            row1_col1, row1_col2 = st.columns(2)
            row2_col1, row2_col2 = st.columns(2)

            with row1_col1:
                fig_contour = go.Figure(
                    data=go.Contour(
                        x=g1, y=g2, z=Z, colorscale="Viridis",
                        contours=dict(showlabels=True, labelfont=dict(size=10, color="white")),
                    )
                )
                fig_contour.update_layout(
                    title="1. 2D Contour Plot (Design Space)",
                    xaxis_title="X1 (coded)", yaxis_title="X2 (coded)", height=400,
                )
                st.plotly_chart(fig_contour, use_container_width=True)
                export_300dpi_button(fig_contour, "pharmiq_contour", "📥 Contour (300 DPI)")

            with row1_col2:
                fig_3d = go.Figure(data=[go.Surface(x=G1, y=G2, z=Z, colorscale="Viridis")])
                fig_3d.update_layout(
                    title="2. 3D Response Surface Plot",
                    scene=dict(xaxis_title="X1 (coded)", yaxis_title="X2 (coded)", zaxis_title="Response_Y"),
                    height=400,
                )
                st.plotly_chart(fig_3d, use_container_width=True)
                export_300dpi_button(fig_3d, "pharmiq_3d_surface", "📥 3D Surface (300 DPI)")

            with row2_col1:
                x1_line = np.linspace(edited_df["X1"].min(), edited_df["X1"].max(), 25)
                x2_low = float(edited_df["X2"].min())
                x2_high = float(edited_df["X2"].max())
                y_low = (
                    coeffs[0] + coeffs[1] * x1_line + coeffs[2] * x2_low
                    + coeffs[3] * x1_line**2 + coeffs[4] * x2_low**2 + coeffs[5] * x1_line * x2_low
                )
                y_high = (
                    coeffs[0] + coeffs[1] * x1_line + coeffs[2] * x2_high
                    + coeffs[3] * x1_line**2 + coeffs[4] * x2_high**2 + coeffs[5] * x1_line * x2_high
                )
                fig_inter = go.Figure()
                fig_inter.add_trace(go.Scatter(
                    x=x1_line, y=y_low, mode="lines+markers",
                    name=f"X2 Low ({x2_low:.2f})", line=dict(color="#1f77b4", width=2.5),
                ))
                fig_inter.add_trace(go.Scatter(
                    x=x1_line, y=y_high, mode="lines+markers",
                    name=f"X2 High ({x2_high:.2f})", line=dict(color="#d62728", width=2.5, dash="dash"),
                ))
                fig_inter.update_layout(
                    title="3. Interaction Plot (X1 × X2)",
                    xaxis_title="X1 (coded)", yaxis_title="Predicted Response_Y",
                    height=380, hovermode="x unified",
                )
                st.plotly_chart(fig_inter, use_container_width=True)
                export_300dpi_button(fig_inter, "pharmiq_interaction", "📥 Interaction (300 DPI)")

            with row2_col2:
                if doe_category.startswith("Screening"):
                    effects = calculate_main_effects(edited_df[factor_cols], edited_df["Response_Y"])
                    pareto_x, pareto_y = effects.values, effects.index
                    pareto_title = "4. Pareto Chart (Main Effects)"
                else:
                    term_names = ["X1", "X2", "X1²", "X2²", "X1·X2"]
                    term_mags = [abs(float(c)) for c in coeffs[1:]]
                    order = np.argsort(term_mags)
                    pareto_x = [term_mags[i] for i in order]
                    pareto_y = [term_names[i] for i in order]
                    pareto_title = "4. Pareto Chart (|Model Coefficients|)"

                fig_pareto = go.Figure(
                    go.Bar(x=pareto_x, y=pareto_y, orientation="h", marker_color="#2563eb")
                )
                fig_pareto.update_layout(
                    title=pareto_title,
                    xaxis_title="|Effect Size / Coefficient|", yaxis_title="Term", height=380,
                )
                st.plotly_chart(fig_pareto, use_container_width=True)
                export_300dpi_button(fig_pareto, "pharmiq_pareto", "📥 Pareto (300 DPI)")

# ==========================================================
# TAB 4: PRE-FORMULATION & STABILITY
# ==========================================================
with tab4:
    p1, p2, p3 = st.tabs(["Spreading Coefficient", "Freundlich Adsorption", "Arrhenius Shelf-Life"])
    with p1:
        st.write("Formula: **$S = \\gamma_S - (\\gamma_L + \\gamma_{LS})$** (where $S > 0$ indicates spontaneous spreading).")
        ys = st.number_input("Surface Tension of Substrate γ_S (mN/m)", 0.0, 200.0, 72.0)
        yl = st.number_input("Surface Tension of Liquid γ_L (mN/m)", 0.0, 200.0, 25.0)
        yls = st.number_input("Interfacial Tension γ_LS (mN/m)", 0.0, 200.0, 12.0)
        s_val = ys - (yl + yls)
        st.metric("Spreading Coefficient (S)", f"{s_val:.2f} mN/m")
        if s_val > 0:
            st.success("S > 0: Liquid spreads spontaneously over the substrate.")
        elif s_val == 0:
            st.info("S = 0: Equilibrium state.")
        else:
            st.warning("S < 0: Liquid does NOT spread spontaneously (forms a lens/bead).")

    with p2:
        default_ads = pd.DataFrame({"Ce_mg_L": [5, 10, 20, 40, 80], "qe_mg_g": [1.8, 2.9, 4.7, 7.5, 11.9]})
        df_ads = st.data_editor(default_ads, num_rows="dynamic", use_container_width=True)
        kf, n_ads, r2_ads = fit_freundlich(df_ads["Ce_mg_L"], df_ads["qe_mg_g"])
        a1, a2, a3 = st.columns(3)
        a1.metric("Kf", f"{kf:.3f}")
        a2.metric("n (Intensity)", f"{n_ads:.3f}")
        a3.metric("R²", f"{r2_ads:.4f}")

    with p3:
        st.write("Input degradation rate constants **k (1/day)** at different temperatures (**°C**) to estimate **Ea** and **t₉₀**.")
        default_arr = pd.DataFrame({"Temp_C": [25, 40, 50, 60], "k_per_day": [0.0004, 0.0018, 0.0042, 0.0095]})
        df_arr = st.data_editor(default_arr, num_rows="dynamic", use_container_width=True)
        ea_kj, k25, t90, slope, intercept = fit_arrhenius(df_arr["Temp_C"], df_arr["k_per_day"])
        s1, s2, s3 = st.columns(3)
        s1.metric("Activation Energy Ea (kJ/mol)", f"{ea_kj:.2f}")
        s2.metric("Predicted k at 25°C (1/day)", f"{k25:.5f}")
        s3.metric("Est. Shelf-Life t₉₀ (days)", f"{t90:.1f}")
        inv_t = 1.0 / (df_arr["Temp_C"].values + 273.15)
        ln_k = np.log(np.maximum(df_arr["k_per_day"].values, 1e-12))
        fig_ar = go.Figure()
        fig_ar.add_trace(go.Scatter(x=inv_t, y=ln_k, mode="markers", name="Observed", marker=dict(size=10)))
        fig_ar.add_trace(go.Scatter(x=inv_t, y=intercept + slope * inv_t, mode="lines", name="Arrhenius Fit"))
        fig_ar.update_layout(
            title="Arrhenius Plot (ln k vs 1/T)",
            xaxis_title="1/T (K⁻¹)",
            yaxis_title="ln(k)",
            height=360,
        )
        st.plotly_chart(fig_ar, use_container_width=True)
        export_300dpi_button(fig_ar, "pharmiq_arrhenius", "📥 Export Arrhenius (300 DPI PNG)")
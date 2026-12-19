import itertools
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit


# ==========================================================
# 1. PK/PD, MULTIPLE-DOSE, MONTE CARLO & IVIVC
# ==========================================================
def simulate_pkpd(
    time_points,
    dose,
    f_bio,
    ka,
    cl,
    vd,
    q=0.0,
    v2=10.0,
    emax=100.0,
    ec50=5.0,
    hill=1.0,
    ke0=0.5,
    model_type="1-Compartment",
    n_doses=1,
    tau=12.0,
):
    """Simulates single or multiple-dose Cp(t), Ce(t), and Effect E(t)."""
    ke = cl / vd
    dt = float(time_points[1] - time_points[0]) if len(time_points) > 1 else 0.1
    dose_times = [i * tau for i in range(int(n_doses))]

    if model_type == "1-Compartment":
        y = np.array([0.0, 0.0, 0.0])  # [A_gut, Cp, Ce]

        def deriv(t, state):
            a_g, c_p, c_e = state
            return [
                -ka * a_g,
                (ka * a_g / vd) - ke * c_p,
                ke0 * (c_p - c_e),
            ]
    else:
        y = np.array([0.0, 0.0, 0.0, 0.0])  # [A_gut, Cp, Cperiph, Ce]
        k12 = q / vd
        k21 = q / v2

        def deriv(t, state):
            a_g, c_p, c_2, c_e = state
            return [
                -ka * a_g,
                (ka * a_g / vd) - (ke + k12) * c_p + k21 * (c_2 * v2 / vd),
                k12 * (c_p * vd / v2) - k21 * c_2,
                ke0 * (c_p - c_e),
            ]

    cp_out = np.zeros_like(time_points, dtype=float)
    ce_out = np.zeros_like(time_points, dtype=float)
    dose_idx = 0

    for i in range(len(time_points)):
        t_curr = float(time_points[i])
        while dose_idx < len(dose_times) and dose_times[dose_idx] <= t_curr + 1e-9:
            y[0] += dose * f_bio
            dose_idx += 1

        cp_out[i] = max(y[1], 0.0)
        ce_out[i] = max(y[-1], 0.0)

        if i < len(time_points) - 1:
            t_next = float(time_points[i + 1])
            sol = solve_ivp(deriv, (t_curr, t_next), y, method="RK45", max_step=max(dt, 0.25))
            y = sol.y[:, -1]

    effect = (emax * (ce_out**hill)) / ((ec50**hill) + (ce_out**hill) + 1e-12)
    return cp_out, ce_out, effect


def simulate_monte_carlo(
    time_points, dose, f_bio, ka, cl, vd, cv_pct=20.0, n_sim=60, seed=42
):
    """Generates virtual population 5th, 50th, and 95th percentile Cp bands."""
    rng = np.random.default_rng(seed)
    sigma = cv_pct / 100.0
    curves = []
    for _ in range(int(n_sim)):
        cl_i = max(cl * rng.lognormal(0.0, sigma), 0.1)
        vd_i = max(vd * rng.lognormal(0.0, sigma), 1.0)
        cp_i, _, _ = simulate_pkpd(
            time_points, dose, f_bio, ka, cl_i, vd_i, model_type="1-Compartment"
        )
        curves.append(cp_i)
    arr = np.vstack(curves)
    return (
        np.percentile(arr, 5, axis=0),
        np.percentile(arr, 50, axis=0),
        np.percentile(arr, 95, axis=0),
    )


def calculate_nca(time, conc):
    """Calculates basic Non-Compartmental Analysis (NCA) metrics."""
    idx_max = int(np.argmax(conc))
    return {
        "Cmax": float(conc[idx_max]),
        "Tmax": float(time[idx_max]),
        "AUC_0_t": float(np.trapezoid(conc, time)),
    }


def calculate_validation_metrics(observed, predicted):
    """Calculates R², RMSE, AFE (bias), and AAFE (accuracy)."""
    obs = np.array(observed, dtype=float)
    pred = np.array(predicted, dtype=float)
    mask = obs > 0
    obs_pos, pred_pos = obs[mask], np.maximum(pred[mask], 1e-9)

    ss_res = np.sum((obs - pred) ** 2)
    ss_tot = np.sum((obs - np.mean(obs)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean((obs - pred) ** 2)))
    log_ratios = np.log10(pred_pos / obs_pos)
    afe = float(10 ** np.mean(log_ratios))
    aafe = float(10 ** np.mean(np.abs(log_ratios)))
    return {"R²": r2, "RMSE": rmse, "AFE": afe, "AAFE": aafe}


def wagner_nelson_fa(time, cp, ke):
    """Computes Fraction Absorbed (Fa) via Wagner-Nelson deconvolution."""
    t = np.array(time, dtype=float)
    c = np.array(cp, dtype=float)
    auc_cum = np.zeros_like(t)
    for i in range(1, len(t)):
        auc_cum[i] = auc_cum[i - 1] + 0.5 * (c[i] + c[i - 1]) * (t[i] - t[i - 1])
    at_over_vd = c + ke * auc_cum
    max_val = np.max(at_over_vd) if np.max(at_over_vd) > 0 else 1.0
    return np.clip(at_over_vd / max_val, 0.0, 1.0)


# ==========================================================
# 2. RELEASE KINETICS & f1 / f2 DISSOLUTION COMPARISON
# ==========================================================
def zero_order(t, k0):
    return np.clip(k0 * t, 0, 100)


def first_order(t, k1):
    return 100.0 * (1.0 - np.exp(-k1 * t))


def higuchi(t, kh):
    return np.clip(kh * np.sqrt(np.maximum(t, 0)), 0, 100)


def korsmeyer_peppas(t, k_kp, n):
    return np.clip(k_kp * (np.maximum(t, 1e-9) ** n), 0, 100)


def weibull(t, a, b):
    return 100.0 * (1.0 - np.exp(-a * (np.maximum(t, 1e-9) ** b)))


def gompertz(t, alpha, beta):
    t_safe = np.maximum(t, 1e-6)
    return 100.0 * np.exp(-alpha * np.exp(-beta * np.log10(t_safe)))


def hopfenberg(t, k0, n):
    base = np.maximum(1.0 - k0 * t, 0.0)
    return 100.0 * (1.0 - (base**n))


def fit_release_models(time, release_pct):
    """Fits all 7 drug release kinetic models and returns R², RMSE, params, and curves."""
    t = np.array(time, dtype=float)
    y = np.array(release_pct, dtype=float)
    t_smooth = np.linspace(0.0, float(np.max(t)), 200)

    specs = {
        "Zero-Order": (zero_order, [5.0], ([0.0], [100.0]), ["K0"]),
        "First-Order": (first_order, [0.1], ([0.0], [10.0]), ["K1"]),
        "Higuchi": (higuchi, [15.0], ([0.0], [200.0]), ["KH"]),
        "Korsmeyer-Peppas": (
            korsmeyer_peppas,
            [20.0, 0.5],
            ([0.0, 0.01], [200.0, 2.0]),
            ["K_KP", "n"],
        ),
        "Weibull": (
            weibull,
            [0.2, 0.8],
            ([1e-4, 0.01], [10.0, 5.0]),
            ["a", "b"],
        ),
        "Gompertz": (
            gompertz,
            [1.0, 1.5],
            ([1e-3, 0.01], [20.0, 10.0]),
            ["alpha", "beta"],
        ),
        "Hopfenberg": (
            hopfenberg,
            [0.05, 1.0],
            ([1e-5, 0.5], [1.0, 5.0]),
            ["k0", "n"],
        ),
    }

    results = {}
    for name, (func, p0, bounds, pnames) in specs.items():
        try:
            popt, _ = curve_fit(func, t, y, p0=p0, bounds=bounds, maxfev=5000)
            y_pred = func(t, *popt)
            y_smooth = func(t_smooth, *popt)
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
            params_str = ", ".join(f"{pn}={pv:.4f}" for pn, pv in zip(pnames, popt))
            results[name] = {
                "R²": r2,
                "RMSE": rmse,
                "Parameters": params_str,
                "t_smooth": t_smooth,
                "y_smooth": y_smooth,
            }
        except Exception:
            results[name] = {
                "R²": 0.0,
                "RMSE": np.nan,
                "Parameters": "Fit failed",
                "t_smooth": t_smooth,
                "y_smooth": np.zeros_like(t_smooth),
            }
    return results


def calculate_f1_f2(ref_pct, test_pct):
    """Computes FDA/EMA-aligned similarity (f2) and difference (f1) factors."""
    r = np.array(ref_pct, dtype=float)
    t = np.array(test_pct, dtype=float)
    diff = np.abs(r - t)
    f1 = (np.sum(diff) / np.sum(r)) * 100.0 if np.sum(r) > 0 else 0.0
    n = len(r)
    sum_sq = np.sum((r - t) ** 2)
    f2 = 50.0 * np.log10(((1.0 + (sum_sq / n)) ** -0.5) * 100.0)
    return float(f1), float(f2)


# ==========================================================
# 3. QbD: QUADRATIC RESPONSE SURFACE (DoE)
# ==========================================================
def fit_quadratic_rsm(x1, x2, y):
    """Fits Y = b0 + b1*X1 + b2*X2 + b11*X1^2 + b22*X2^2 + b12*X1*X2."""
    x1 = np.array(x1, dtype=float)
    x2 = np.array(x2, dtype=float)
    y = np.array(y, dtype=float)
    X = np.column_stack([np.ones_like(x1), x1, x2, x1**2, x2**2, x1 * x2])
    coeffs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return coeffs, r2, y_pred


# ==========================================================
# 4. PRE-FORMULATION & PHYSICOCHEMICAL MODELS
# ==========================================================
def fit_freundlich(ce, qe):
    """Fits log10(qe) = log10(Kf) + (1/n)*log10(Ce)."""
    x = np.log10(np.maximum(ce, 1e-9))
    y = np.log10(np.maximum(qe, 1e-9))
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = slope * x + intercept
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    kf = 10**intercept
    n = 1.0 / slope if abs(slope) > 1e-9 else np.nan
    return float(kf), float(n), float(r2)


def fit_arrhenius(temp_c, k_vals):
    """Fits ln(k) = ln(A) - (Ea/R)*(1/T_K). Returns Ea (kJ/mol), k_25C, t90_days."""
    R = 8.314  # J/(mol*K)
    t_k = np.array(temp_c, dtype=float) + 273.15
    inv_t = 1.0 / t_k
    ln_k = np.log(np.maximum(k_vals, 1e-12))
    slope, intercept = np.polyfit(inv_t, ln_k, 1)
    ea_kj = -slope * R / 1000.0
    k_25 = np.exp(intercept + slope * (1.0 / 298.15))
    t90 = 0.105 / k_25 if k_25 > 0 else np.nan
    return float(ea_kj), float(k_25), float(t90), float(slope), float(intercept)


# ==========================================================
# 5. DoE GENERATOR: SCREENING & RSM DESIGNS
# ==========================================================
def generate_full_factorial(n_factors):
    levels = list(itertools.product([-1, 1], repeat=n_factors))
    cols = [f"X{i+1}" for i in range(n_factors)]
    return pd.DataFrame(levels, columns=cols)


def generate_fractional_factorial(n_factors):
    """Generates a 2^(k-1) half-fraction design using generator Xk = X1*X2*...*X(k-1)."""
    base = generate_full_factorial(n_factors - 1)
    gen_col = base.prod(axis=1)
    base[f"X{n_factors}"] = gen_col
    return base


def generate_plackett_burman(n_factors):
    """Generates an 8-run (<=7 factors) or 12-run (<=11 factors) Plackett-Burman matrix."""
    if n_factors <= 7:
        first_row = [1, 1, 1, -1, 1, -1, -1]
        n_runs = 8
    else:
        first_row = [1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1]
        n_runs = 12
    rows = []
    k = len(first_row)
    for i in range(k):
        rows.append(first_row[-i:] + first_row[:-i])
    rows.append([-1] * k)
    df = pd.DataFrame(rows, columns=[f"X{i+1}" for i in range(k)])
    return df.iloc[:n_runs, :n_factors].reset_index(drop=True)


def generate_taguchi_array(array_type="L8 (2-level)"):
    if "L8" in array_type:
        data = [
            [1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 2, 2, 2, 2],
            [1, 2, 2, 1, 1, 2, 2],
            [1, 2, 2, 2, 2, 1, 1],
            [2, 1, 2, 1, 2, 1, 2],
            [2, 1, 2, 2, 1, 2, 1],
            [2, 2, 1, 1, 2, 2, 1],
            [2, 2, 1, 2, 1, 1, 2],
        ]
        return pd.DataFrame(data, columns=[f"X{i+1}" for i in range(7)])
    else:
        data = [
            [1, 1, 1, 1],
            [1, 2, 2, 2],
            [1, 3, 3, 3],
            [2, 1, 2, 3],
            [2, 2, 3, 1],
            [2, 3, 1, 2],
            [3, 1, 3, 2],
            [3, 2, 1, 3],
            [3, 3, 2, 1],
        ]
        return pd.DataFrame(data, columns=[f"X{i+1}" for i in range(4)])


def generate_ccd(n_factors=2, alpha=1.414, center_points=3):
    fact = generate_full_factorial(n_factors)
    axial = []
    for i in range(n_factors):
        for sign in (-alpha, alpha):
            row = [0.0] * n_factors
            row[i] = round(sign, 3)
            axial.append(row)
    centers = [[0.0] * n_factors for _ in range(center_points)]
    cols = [f"X{i+1}" for i in range(n_factors)]
    return pd.concat(
        [fact, pd.DataFrame(axial + centers, columns=cols)], ignore_index=True
    )


def generate_bbd(center_points=3):
    """3-factor Box-Behnken Design (12 edge points + center points)."""
    edges = [
        [-1, -1, 0], [1, -1, 0], [-1, 1, 0], [1, 1, 0],
        [-1, 0, -1], [1, 0, -1], [-1, 0, 1], [1, 0, 1],
        [0, -1, -1], [0, 1, -1], [0, -1, 1], [0, 1, 1],
    ]
    centers = [[0, 0, 0] for _ in range(center_points)]
    return pd.DataFrame(edges + centers, columns=["X1", "X2", "X3"])


def generate_doehlert(center_points=2):
    """2-factor Doehlert hexagonal design (5 levels for X1, 3 levels for X2)."""
    pts = [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.5, 0.866],
        [-0.5, -0.866],
        [0.5, -0.866],
        [-0.5, 0.866],
    ]
    centers = [[0.0, 0.0] for _ in range(center_points)]
    return pd.DataFrame(pts + centers, columns=["X1", "X2"])


def calculate_main_effects(df_factors, response):
    """Computes standardized effect size for Pareto screening plot."""
    y = np.array(response, dtype=float)
    effects = {}
    for col in df_factors.columns:
        x = df_factors[col].values
        low_val, high_val = np.min(x), np.max(x)
        y_high = np.mean(y[x == high_val]) if np.any(x == high_val) else 0.0
        y_low = np.mean(y[x == low_val]) if np.any(x == low_val) else 0.0
        effects[col] = float(abs(y_high - y_low))
    return pd.Series(effects).sort_values(ascending=True)

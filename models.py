import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit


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
):
    """Simulates plasma concentration Cp(t), effect-site Ce(t), and effect E(t)."""
    t_span = (0.0, float(np.max(time_points)))
    ke = cl / vd

    def ode_system(t, y):
        if model_type == "1-Compartment":
            a_gut, c_plasma, c_effect = y
            da_gut = -ka * a_gut
            dc_plasma = (ka * a_gut / vd) - ke * c_plasma
            dc_effect = ke0 * (c_plasma - c_effect)
            return [da_gut, dc_plasma, dc_effect]
        else:
            a_gut, c_plasma, c_periph, c_effect = y
            k12 = q / vd
            k21 = q / v2
            da_gut = -ka * a_gut
            dc_plasma = (ka * a_gut / vd) - (ke + k12) * c_plasma + k21 * (c_periph * v2 / vd)
            dc_periph = k12 * (c_plasma * vd / v2) - k21 * c_periph
            dc_effect = ke0 * (c_plasma - c_effect)
            return [da_gut, dc_plasma, dc_periph, dc_effect]

    y0 = [dose * f_bio, 0.0, 0.0] if model_type == "1-Compartment" else [dose * f_bio, 0.0, 0.0, 0.0]
    sol = solve_ivp(ode_system, t_span, y0, t_eval=time_points, method="RK45")

    cp = np.maximum(sol.y[1], 0.0)
    ce = np.maximum(sol.y[-1], 0.0)
    effect = (emax * (ce**hill)) / ((ec50**hill) + (ce**hill) + 1e-12)
    return cp, ce, effect


def calculate_nca(time, conc):
    idx_max = int(np.argmax(conc))
    return {
        "Cmax": float(conc[idx_max]),
        "Tmax": float(time[idx_max]),
        "AUC_0_t": float(np.trapezoid(conc, time)),
    }


def calculate_validation_metrics(observed, predicted):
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


# --- RELEASE KINETICS MODELS ---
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
    """Fits all 7 drug release kinetic models and returns R², params, and predictions."""
    t = np.array(time, dtype=float)
    y = np.array(release_pct, dtype=float)
    t_smooth = np.linspace(0.0, float(np.max(t)), 200)

    specs = {
        "Zero-Order": (zero_order, [5.0], ([0.0], [100.0]), ["K0"]),
        "First-Order": (first_order, [0.1], ([0.0], [10.0]), ["K1"]),
        "Higuchi": (higuchi, [15.0], ([0.0], [200.0]), ["KH"]),
        "Korsmeyer-Peppas": (korsmeyer_peppas, [20.0, 0.5], ([0.0, 0.01], [200.0, 2.0]), ["K_KP", "n"]),
        "Weibull": (weibull, [0.2, 0.8], ([1e-4, 0.01], [10.0, 5.0]), ["a", "b"]),
        "Gompertz": (gompertz, [1.0, 1.5], ([1e-3, 0.01], [20.0, 10.0]), ["alpha", "beta"]),
        "Hopfenberg": (hopfenberg, [0.05, 1.0], ([1e-5, 0.5], [1.0, 5.0]), ["k0", "n"]),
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
                "popt": popt,
                "t_smooth": t_smooth,
                "y_smooth": y_smooth,
            }
        except Exception:
            results[name] = {
                "R²": 0.0,
                "RMSE": np.nan,
                "Parameters": "Fit failed",
                "popt": None,
                "t_smooth": t_smooth,
                "y_smooth": np.zeros_like(t_smooth),
            }
    return results

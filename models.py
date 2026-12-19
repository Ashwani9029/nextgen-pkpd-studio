import numpy as np
from scipy.integrate import solve_ivp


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
    """
    Simulates plasma concentration Cp(t), effect-site concentration Ce(t),
    and pharmacological effect E(t) using SciPy's ODE solver.
    """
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
            # 2-Compartment PK + Effect Compartment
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

    # Sigmoid Emax (Hill) PD equation driven by effect-site concentration Ce
    effect = (emax * (ce**hill)) / ((ec50**hill) + (ce**hill) + 1e-12)
    return cp, ce, effect


def calculate_nca(time, conc):
    """Calculates basic Non-Compartmental Analysis (NCA) metrics."""
    idx_max = int(np.argmax(conc))
    cmax = float(conc[idx_max])
    tmax = float(time[idx_max])
    auc_0_t = float(np.trapezoid(conc, time))
    return {"Cmax": cmax, "Tmax": tmax, "AUC_0_t": auc_0_t}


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

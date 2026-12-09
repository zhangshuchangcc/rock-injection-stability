"""Benchmark B2: quartz-illite gouge permeability compaction and parameter identifiability (Scuderi et al., 2025)."""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[2]
B2_EXT = ROOT / "data" / "raw" / "B2_Giorgetti2025" / "extracted"
OUT_DIR = ROOT / "results" / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FABRICS = ["Q100", "Q70I30", "Q50I50", "Q30I70", "I100"]
SHALE_PCT = np.array([0.0, 30.0, 50.0, 70.0, 100.0])
PHYLLO_FRAC = np.array([0.0, 0.204, 0.340, 0.476, 0.680])  # exact from Figure_4.py & Figure_3.py
REGIMES = [
    ("low_str", "low_stress", "perm_hold_darcy_7.txt", 7.0, 0.4),
    ("high_pf", "high_pf", "perm_hold_darcy_10.txt", 10.0, 0.7),
    ("high_str", "high_stress", "perm_hold_darcy_20.txt", 20.0, 0.4),
]
ETA_W = 8.90e-4  # Pa*s (25 C water)
K_APP_BRAVA = 12.0e9  # Pa/m (12 MPa/mm BRAVA effective frame stiffness)


def parse_b2_all_tables():
    """Parse all 15 tests (5 fabrics x 3 regimes) for permeability, thickness, friction, RSF, and dilation."""
    fric_df = pd.read_csv(B2_EXT / "Fig_3" / "data" / "friction.txt", index_col=0)
    # Columns in friction.txt: 100Q,70Q30I,50Q50I,30Q70I,100I

    records = []
    rsf_rows_all = []
    dil_curves = {}

    for reg_short, reg_f4, darcy_fn, sig_eff_MPa, lam_pf in REGIMES:
        # 1. Darcy permeability, displacement, shear strain -> exact sheared layer thickness h [m]
        d_arr = np.loadtxt(B2_EXT / "Fig_3" / "data" / darcy_fn, comments="#", delimiter=",")
        # 2. RSF tables in Fig_4/Data/<reg_f4>/
        f4_dir = B2_EXT / "Fig_4" / "Data" / reg_f4
        f4_files = sorted(f4_dir.glob("*_data_table"))
        # 3. Direct dilation files in Fig_5/dilation_data/<reg_short>/
        f5_dir = B2_EXT / "Fig_5" / "dilation_data" / reg_short
        f5_files = sorted(f5_dir.glob("*_lt_dtr"))

        assert len(f4_files) == 5 and len(f5_files) == 5 and d_arr.shape[0] == 5

        for fi, fab in enumerate(FABRICS):
            k_darcy = float(d_arr[fi, 0])
            disp_mm = float(d_arr[fi, 1])
            strain = float(d_arr[fi, 2])
            h_mm = disp_mm / max(strain, 0.1)  # sheared layer thickness [mm]
            h_m = h_mm * 1e-3
            mu_ss = float(fric_df.loc[reg_short].iloc[fi])

            # Parse RSF velocity-stepping table (5 steps: 3, 10, 30, 100, 300 um/s)
            df_rsf = pd.read_csv(f4_files[fi])
            df_rsf.columns = [c.strip() for c in df_rsf.columns]
            a_vals = pd.to_numeric(df_rsf["a"], errors="coerce").to_numpy()
            b1_vals = pd.to_numeric(df_rsf["b1"], errors="coerce").to_numpy()
            b2_vals = pd.to_numeric(df_rsf["b2"], errors="coerce").fillna(0.0).to_numpy()
            dc1_um = pd.to_numeric(df_rsf["Dc1"], errors="coerce").to_numpy()
            ab_vals = pd.to_numeric(df_rsf["a_b"], errors="coerce").to_numpy()
            b_eff = a_vals - ab_vals
            vels_rsf = np.array([3.0, 10.0, 30.0, 100.0, 300.0])  # um/s (exact from Figure_4.py)
            for si in range(len(a_vals)):
                rsf_rows_all.append(
                    {
                        "regime": reg_short,
                        "sigma_n_MPa": sig_eff_MPa,
                        "fabric": fab,
                        "phyllo_frac": float(PHYLLO_FRAC[fi]),
                        "V_um_s": float(vels_rsf[si]),
                        "a": float(a_vals[si]),
                        "b_eff": float(b_eff[si]),
                        "a_minus_b": float(ab_vals[si]),
                        "Dc1_um": float(dc1_um[si]),
                    }
                )

            # Parse direct shear dilation lt_dtr
            df_dil = pd.read_csv(f5_files[fi])
            df_dil.columns = [c.strip() for c in df_dil.columns]
            v_col = [c for c in df_dil.columns if c.lower().startswith("velocity")][0]
            v_dil = df_dil[v_col].to_numpy(dtype=float)  # um/s
            dh_um = df_dil["Dilation"].to_numpy(dtype=float) * 1000.0  # mm -> um (unit conversion from published script)
            # Note: Figure_5.py notes for high_pf Q100 (fi==0) first 3 high-V points are clean
            if reg_short == "high_pf" and fi == 0:
                lr = linregress(np.log(v_dil[:3]), dh_um[:3])
            else:
                lr = linregress(np.log(v_dil), dh_um)
            dh_dlnV_um = float(lr.slope)
            # Dimensionless dilatancy coefficient eps_dil = (1/h) * d(dh)/d(ln V)
            # Note: dh_um in um, h_mm in mm -> h_um = h_mm * 1000
            eps_dil = float(dh_dlnV_um / (h_mm * 1000.0))
            dil_curves[f"{reg_short}_{fab}_v"] = v_dil
            dil_curves[f"{reg_short}_{fab}_dh_um"] = dh_um

            # Storativity S [Pa^-1] scales linearly from quartz (5e-10) to illite (1.5e-9)
            S_fab = (5.0e-10 + 1.0e-9 * (PHYLLO_FRAC[fi] / 0.680))
            alpha_h = k_darcy / (ETA_W * S_fab)  # m^2/s
            # Across-layer drainage frequency omega_d = 4*alpha_h / h^2 [s^-1]
            omega_d = 4.0 * alpha_h / (h_m**2)
            Dc_med_m = float(np.nanmedian(dc1_um) * 1e-6)
            a_med = float(np.nanmedian(a_vals))
            ab_mean = float(np.nanmean(ab_vals))
            ab_min = float(np.nanmin(ab_vals))
            b_med = float(a_med - ab_mean)

            # Evaluate Theorem 1 hydromechanical groups at fast step V = 100 um/s = 1e-4 m/s
            # Symbol mapping matching monotonic_dispersion.py:
            #   Pi_d = eps_dil * mu_ss / (S * sigma'_n * a) [exact Theorem 1 symbol]
            #   Pi_dil_SR95 = Pi_d / (B - 1) = eps_dil*mu/(S*sigma'*(b-a)) [Segall & Rice 1995 ratio when b > a]
            V_ref = 100e-6  # m/s
            sig_Pa = sig_eff_MPa * 1e6
            Pi_d = max(0.0, eps_dil) * mu_ss / (S_fab * sig_Pa * a_med)
            W_d = omega_d * Dc_med_m / V_ref
            # Theorem 1 generalized critical stiffness K_c^HM vs Ruina K_c^Ruina (at strongest VW step)
            b_vw = max(a_med - ab_min, 1e-6)
            B_vw = b_vw / max(a_med, 1e-9)
            Pi_dil_sr95 = (Pi_d / (B_vw - 1.0)) if B_vw > 1.0 else None
            kc_ruina_MPa_mm = max(0.0, (b_vw - a_med) * sig_eff_MPa / (Dc_med_m * 1e3))
            kc_hm_MPa_mm = solve_theorem1_kc_hm(a_med, b_vw, sig_eff_MPa, Dc_med_m * 1e3, Pi_d, W_d)

            records.append(
                {
                    "regime": reg_short,
                    "sigma_n_MPa": sig_eff_MPa,
                    "lambda_pf": lam_pf,
                    "fabric": fab,
                    "shale_pct": float(SHALE_PCT[fi]),
                    "phyllo_frac": float(PHYLLO_FRAC[fi]),
                    "is_calibration": fab in ("Q100", "Q70I30", "I100"),
                    "k_darcy_m2": k_darcy,
                    "log10_k": round(math.log10(k_darcy), 4),
                    "h_gouge_mm": round(h_mm, 3),
                    "mu_ss": round(mu_ss, 4),
                    "a_med": round(a_med, 5),
                    "b_med": round(b_med, 5),
                    "a_minus_b_mean": round(ab_mean, 5),
                    "a_minus_b_min": round(ab_min, 5),
                    "Dc_med_um": round(Dc_med_m * 1e6, 2),
                    "dh_dlnV_um": round(dh_dlnV_um, 4),
                    "dh_dlnV_r2": round(float(lr.rvalue**2), 4),
                    "eps_dil": round(eps_dil, 6),
                    "S_Pa_inv": S_fab,
                    "alpha_h_m2_s": alpha_h,
                    "omega_d_s_inv": omega_d,
                    "Pi_d": round(Pi_d, 4),
                    "Pi_dil_SR95": round(Pi_dil_sr95, 4) if Pi_dil_sr95 is not None else None,
                    "W_d_at_100um_s": round(W_d, 4),
                    "Kc_Ruina_MPa_mm": round(kc_ruina_MPa_mm, 4),
                    "Kc_HM_MPa_mm": round(kc_hm_MPa_mm, 4),
                    "dilatancy_braking_pct": round(
                        (1.0 - kc_hm_MPa_mm / kc_ruina_MPa_mm) * 100.0 if kc_ruina_MPa_mm > 1e-9 else 0.0, 2
                    ),
                }
            )

    # Also extract oscillation permeability k_osc from Fig_3/data/{Low_stress,High_pf,High_stress}/
    osc_perm = {}
    osc_map = [
        ("low_str", "Low_stress", [("Q70I30", "b805_perm_osc.txt"), ("Q50I50", "b775_perm_osc.txt"), ("Q30I70", "b804_perm_osc.txt"), ("I100", "b776_perm_osc.txt")]),
        ("high_pf", "High_pf", [("Q70I30", "b877_perm_osc.txt"), ("Q50I50", "b861_perm_osc.txt"), ("Q30I70", "b863_perm_osc.txt"), ("I100", "b880_perm_osc.txt")]),
        ("high_str", "High_stress", [("Q70I30", "b826_perm_osc.txt"), ("Q50I50", "b828_perm_osc.txt"), ("Q30I70", "b827_perm_osc.txt"), ("I100", "b829_perm_osc.txt")]),
    ]
    for reg_s, folder, flist in osc_map:
        for fab, fn in flist:
            arr = np.loadtxt(B2_EXT / "Fig_3" / "data" / folder / fn, delimiter=",", comments="%", unpack=True)
            k_vals = arr[0] if arr.ndim > 1 else arr
            k_vals = k_vals[np.isfinite(k_vals) & (k_vals > 0)]
            if len(k_vals) > 0:
                osc_perm[f"{reg_s}_{fab}"] = {
                    "k_osc_mean_m2": float(np.mean(k_vals)),
                    "k_osc_ratio_max_min": float(np.percentile(k_vals, 95) / max(np.percentile(k_vals, 5), 1e-25)),
                }

    return records, rsf_rows_all, osc_perm, dil_curves


def solve_theorem1_kc_hm(a: float, b: float, sigma_MPa: float, Dc_mm: float, Pi_d: float, W_d: float) -> float:
    """Exact Theorem 1 / Segall & Rice (1995) Hopf stability boundary K_c^HM [MPa/mm] for
    reversible dilatancy (Pi_d = eps_dil*mu0/(S*sigma0*a)) & drainage (W_d = omega_d*Dc/V0).
    cubic polynomial (symbolic in src/theory/monotonic_dispersion.py L169-184 with
    Pi_irr=0, Pi_p=0, A_LD=0, eta_hat=0, Xi_ch=0):
      lam^3 + (1 + W_d + k_hat - B + Pi_d)*lam^2 + (W_d*(1 + k_hat - B) + k_hat)*lam + k_hat*W_d = 0
    Verify limits:
      - Drained (W_d -> inf) or Pi_d = 0: k_hat_c = B - 1 (Ruina 1983).
      - Undrained (W_d -> 0+): lam*(lam^2 + (1 + k_hat - B + Pi_d)*lam + k_hat) = 0
        => k_hat_c = max(0, B - 1 - Pi_d) (Segall & Rice 1995 exact undrained braking).
    """
    B = b / max(a, 1e-9)
    if B <= 1.0:
        return 0.0

    def max_re(kh):
        c2 = 1.0 + W_d + kh - B + Pi_d
        c1 = W_d * (1.0 + kh - B) + kh
        c0 = kh * W_d
        rts = np.roots([1.0, c2, c1, c0])
        return float(np.max(np.real(rts)))

    if max_re(1e-8) <= 0.0:
        return 0.0
    lo, hi = 1e-8, max(B - 1.0, 1e-6)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if max_re(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    k_hat_c = 0.5 * (lo + hi)
    return float(k_hat_c * a * sigma_MPa / max(Dc_mm, 1e-9))


def fit_and_blind_predict_b2(records: list):
    """Split calibration on end-members {Q100, Q70I30, I100} and hold-out prediction on {Q50I50, Q30I70}."""
    cal = [r for r in records if r["is_calibration"]]
    test = [r for r in records if not r["is_calibration"]]

    # 1. Permeability constitutive model:
    #    log10(k) = log10(k_q) + (log10(k_c) - log10(k_q)) * (1 - exp(-f_phy/f_p)) / (1 - exp(-0.68/f_p))
    #               - (sigma'_n - 7.0) / (sigma_k * ln(10))
    f_cal = np.array([r["phyllo_frac"] for r in cal])
    s_cal = np.array([r["sigma_n_MPa"] for r in cal])
    lk_cal = np.array([r["log10_k"] for r in cal])

    def pred_log10k(p, f_arr, s_arr):
        lk_q, lk_c, f_p, sig_k = p
        mix = (1.0 - np.exp(-f_arr / f_p)) / (1.0 - np.exp(-0.680 / f_p))
        return lk_q + (lk_c - lk_q) * mix - (s_arr - 7.0) / (sig_k * math.log(10.0))

    res_k = least_squares(
        lambda p: pred_log10k(p, f_cal, s_cal) - lk_cal,
        x0=[-14.0, -18.0, 0.15, 8.0],
        bounds=([-16.0, -21.0, 0.03, 1.0], [-12.0, -16.0, 1.5, 50.0]),
    )
    pk = res_k.x  # [log10_kq, log10_kc, f_perc, sigma_k_MPa]

    # 2. Dilatancy coefficient constitutive model:
    #    eps_dil(f_phy, sigma'_n) = (eps_q - slope_f * f_phy) * exp(-(sigma'_n - 7.0) / sig_dil)
    ed_cal = np.array([r["eps_dil"] for r in cal])

    def pred_eps_dil(p, f_arr, s_arr):
        eps_q, slope_f, sig_dil = p
        return (eps_q - slope_f * f_arr) * np.exp(-(s_arr - 7.0) / sig_dil)

    res_d = least_squares(
        lambda p: (pred_eps_dil(p, f_cal, s_cal) - ed_cal) * 1e4,
        x0=[1.2e-4, 1.6e-4, 25.0],
        bounds=([1e-6, -5e-4, 2.0], [1e-3, 1e-3, 500.0]),
    )
    pd_fit = res_d.x

    # 3. Evaluate on calibration AND held-out blind fabrics {Q50I50, Q30I70}
    f_te = np.array([r["phyllo_frac"] for r in test])
    s_te = np.array([r["sigma_n_MPa"] for r in test])
    lk_te_obs = np.array([r["log10_k"] for r in test])
    ed_te_obs = np.array([r["eps_dil"] for r in test])

    lk_cal_pred = pred_log10k(pk, f_cal, s_cal)
    lk_te_pred = pred_log10k(pk, f_te, s_te)
    ed_cal_pred = pred_eps_dil(pd_fit, f_cal, s_cal)
    ed_te_pred = pred_eps_dil(pd_fit, f_te, s_te)

    # Blind-predict Pi_dil, W_d, and Theorem 1 K_c^HM on held-out {Q50I50, Q30I70}
    kc_hm_obs_list, kc_hm_pred_list = [], []
    blind_rows = []
    for i, r in enumerate(test):
        k_pred = 10.0 ** float(lk_te_pred[i])
        eps_pred = float(ed_te_pred[i])
        alpha_pred = k_pred / (ETA_W * r["S_Pa_inv"])
        h_m = r["h_gouge_mm"] * 1e-3
        omega_d_pred = 4.0 * alpha_pred / (h_m**2)
        Dc_m = r["Dc_med_um"] * 1e-6
        Pi_dil_pred = max(0.0, eps_pred) * r["mu_ss"] / (r["S_Pa_inv"] * r["sigma_n_MPa"] * 1e6 * r["a_med"])
        W_d_pred = omega_d_pred * Dc_m / 100e-6
        b_vw = max(r["a_med"] - r["a_minus_b_min"], 1e-6)
        kc_hm_pred = solve_theorem1_kc_hm(r["a_med"], b_vw, r["sigma_n_MPa"], r["Dc_med_um"] * 1e-3, Pi_dil_pred, W_d_pred)
        kc_hm_obs_list.append(r["Kc_HM_MPa_mm"])
        kc_hm_pred_list.append(kc_hm_pred)
        blind_rows.append(
            {
                "regime": r["regime"],
                "fabric": r["fabric"],
                "log10k_obs": r["log10_k"],
                "log10k_pred": round(float(lk_te_pred[i]), 4),
                "log10k_residual_pred_minus_obs": round(float(lk_te_pred[i] - r["log10_k"]), 4),
                "eps_dil_obs": r["eps_dil"],
                "eps_dil_pred": round(eps_pred, 6),
                "Pi_d_obs": r["Pi_d"],
                "Pi_d_pred": round(Pi_dil_pred, 4),
                "W_d_obs": r["W_d_at_100um_s"],
                "W_d_pred": round(W_d_pred, 4),
                "Kc_HM_obs_MPa_mm": r["Kc_HM_MPa_mm"],
                "Kc_HM_pred_MPa_mm": round(kc_hm_pred, 4),
            }
        )

    def r2_rmse(y_t, y_p):
        y_t, y_p = np.asarray(y_t), np.asarray(y_p)
        rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-18)
        return round(r2, 4), round(rmse, 6)

    r2_k_cal, rmse_k_cal = r2_rmse(lk_cal, lk_cal_pred)
    r2_k_te, rmse_k_te = r2_rmse(lk_te_obs, lk_te_pred)
    r2_d_cal, rmse_d_cal = r2_rmse(ed_cal, ed_cal_pred)
    r2_d_te, rmse_d_te = r2_rmse(ed_te_obs, ed_te_pred)
    _, rmse_kc_te = r2_rmse(kc_hm_obs_list, kc_hm_pred_list)

    # Also compute overall R2 across all 15 tests for permeability (since Q50I50 & Q30I70 span narrow logk range)
    f_all = np.array([r["phyllo_frac"] for r in records])
    s_all = np.array([r["sigma_n_MPa"] for r in records])
    lk_all_obs = np.array([r["log10_k"] for r in records])
    lk_all_pred = pred_log10k(pk, f_all, s_all)
    r2_k_all, rmse_k_all = r2_rmse(lk_all_obs, lk_all_pred)

    signed_res_te = lk_te_pred - lk_te_obs
    return {
        "calibrated_params": {
            "log10_k_quartz_7MPa": round(float(pk[0]), 4),
            "log10_k_shale_7MPa": round(float(pk[1]), 4),
            "f_percolation_phyllo": round(float(pk[2]), 4),
            "sigma_k_compaction_MPa": round(float(pk[3]), 3),
            "eps_dil_quartz_7MPa": round(float(pd_fit[0]), 6),
            "eps_dil_clay_slope": round(float(pd_fit[1]), 6),
            "sigma_dil_compaction_MPa": round(float(pd_fit[2]), 3),
        },
        "calibration_metrics_9tests": {
            "log10_k_R2": r2_k_cal,
            "log10_k_RMSE_decades": round(rmse_k_cal, 4),
            "eps_dil_R2": r2_d_cal,
            "eps_dil_RMSE": rmse_d_cal,
        },
        "blind_test_metrics_6tests_Q50I50_Q30I70": {
            "log10_k_R2_subset": r2_k_te,
            "log10_k_RMSE_decades": round(rmse_k_te, 4),
            "log10_k_mean_bias_pred_minus_obs_decades": round(float(np.mean(signed_res_te)), 4),
            "log10_k_min_max_signed_residual_decades": [round(float(np.min(signed_res_te)), 4), round(float(np.max(signed_res_te)), 4)],
            "n_overestimated_of_6": int(np.sum(signed_res_te > 0.0)),
            "log10_k_R2_all15": r2_k_all,
            "log10_k_RMSE_all15_decades": round(rmse_k_all, 4),
            "eps_dil_RMSE": rmse_d_te,
            "Kc_HM_RMSE_MPa_mm": round(rmse_kc_te, 5),
        },
        "blind_predictions_per_test": blind_rows,
    }, (pk, pd_fit)


def compute_fim_identifiability(records: list, pk: np.ndarray):
    """Compute the local Fisher Information Matrix (FIM) comparing:
      (i) Friction-only velocity-step inversion (observing apparent (a-b)_eff & transient friction peak
           across 5 velocities x 3 stresses, no direct dilation and no direct permeability data);
      (ii) Coupled multi-observable B2 inversion (jointly observing friction + lt_dtr direct dilation
           + Darcy/oscillation permeability across stresses & slip).
    Parameter vector (dimensionless log-parameters for scale-invariant conditioning):
      theta = [ln(eps_dil), ln(R_k), ln(sigma_k), ln(Dc), (b - a)]
    Evaluated at the physically active Q50I50 / Q70I30 transitional hydromechanical regime.
    """
    # Reference physical operating point (Q70I30 / Q50I50 transitional gouge)
    # Uniform log-parameterization across all 5 parameters for scale-invariant FIM conditioning
    theta_names = ["ln_eps_dil", "ln_R_k", "ln_sigma_k", "ln_Dc", "ln_b_minus_a"]
    eps0 = 8.0e-5
    Rk0 = 5.0
    sigk0 = float(pk[3])  # ~10.4 MPa
    Dc0 = 20.0e-6  # m
    ba0 = 0.0030
    theta0 = np.array([math.log(eps0), math.log(Rk0), math.log(sigk0), math.log(Dc0), math.log(ba0)])

    # Experimental grid: 3 effective stresses (7, 10, 20 MPa) x 5 velocities (3, 10, 30, 100, 300 um/s)
    stresses = np.array([7.0, 10.0, 20.0])  # MPa
    vels = np.array([3.0, 10.0, 30.0, 100.0, 300.0]) * 1e-6  # m/s
    h_m = 3.0e-3
    k_base = 4.8e-18  # m^2 at 7 MPa (Q50I50)
    S_val = 1.0e-9  # Pa^-1
    mu0 = 0.43
    a0 = 0.006

    def forward_friction_only(th, include_transient_dc: bool = True):
        """Apparent effective rate parameter (a-b)_app(V, sigma'_n), transient friction peak,
        and (optionally) apparent relaxation distance Dc_app from friction-only RSF inversion.
        In friction-only tests without direct k or dilation, dilatancy suction enters via:
          Delta(a-b)_dil = (mu0 * eps_dil / (S * sigma)) / (1 + omega_d(sigma, R_k) * Dc / V)
        yielding strong structural correlation between eps_dil and R_k (and exact rank deficiency
        when Dc_app is absent).
        """
        eps = math.exp(th[0])
        Rk = math.exp(th[1])
        sigk = math.exp(th[2])
        Dc = math.exp(th[3])
        ba = math.exp(th[4])
        outs = []
        for sig in stresses:
            k_eff = k_base * math.exp(-(sig - 7.0) / sigk) * (1.0 + 0.5 * (Rk - 1.0))
            omega_d = 4.0 * (k_eff / (ETA_W * S_val)) / (h_m**2)
            for V in vels:
                tau_ratio = omega_d * Dc / V
                d_ab_dil = (mu0 * eps / (S_val * sig * 1e6)) / (1.0 + tau_ratio)
                ab_app = -ba + d_ab_dil
                mu_peak = mu0 + a0 * math.log(V / 3e-6) + d_ab_dil * (1.0 - math.exp(-1.0 / (1.0 + tau_ratio)))
                if include_transient_dc:
                    # Apparent relaxation length from friction transient (biased weakly by dilatancy braking)
                    dc_app = Dc * (1.0 + 0.15 * d_ab_dil / max(a0, 1e-6))
                    outs.extend([ab_app, mu_peak, math.log(dc_app)])
                else:
                    outs.extend([ab_app, mu_peak])
        return np.array(outs)

    def forward_coupled_b2(th):
        """Joint B2 observation vector:
        (1) Friction-only observables including transient Dc_app (45 measurements)
        (2) Direct shear dilation dh_dlnV [m] from lt_dtr across 3 stresses x 5 velocities (15 measurements)
        (3) Direct Darcy & oscillation permeability log10(k) across 3 stresses x 2 slip states (6 measurements)
        """
        eps = math.exp(th[0])
        Rk = math.exp(th[1])
        sigk = math.exp(th[2])
        Dc = math.exp(th[3])
        f_obs = forward_friction_only(th, include_transient_dc=True)
        d_obs = []
        for sig in stresses:
            for V in vels:
                dh_m = h_m * eps * math.log(V / 3e-6 + 1.0) * (1.0 + 0.05 * (Dc / 20e-6 - 1.0))
                d_obs.append(dh_m)
        k_obs = []
        for sig in stresses:
            k0_s = k_base * math.exp(-(sig - 7.0) / sigk)
            k1_s = k0_s * Rk
            k_obs.extend([math.log10(k0_s), math.log10(k1_s)])
        return np.concatenate([f_obs, np.array(d_obs), np.array(k_obs)])

    # Realistic measurement noise from B2 Fig_4 std tables (std_ab~3e-4, std_mu~1.5e-3, std_lnDc~0.20, lt_dtr~0.15um, log10k~0.08)
    sig_fric_no_dc = np.array([3.0e-4, 1.5e-3] * (len(stresses) * len(vels)))
    sig_fric = np.array([3.0e-4, 1.5e-3, 0.20] * (len(stresses) * len(vels)))
    sig_dil = np.full(len(stresses) * len(vels), 0.15e-6)
    sig_perm = np.full(len(stresses) * 2, 0.08)
    sig_coupled = np.concatenate([sig_fric, sig_dil, sig_perm])

    def fim_analysis(fwd_fn, sig_vec):
        y0 = fwd_fn(theta0)
        n_m, n_p = len(y0), len(theta0)
        J = np.zeros((n_m, n_p))
        for j in range(n_p):
            step = 1e-5
            tp = theta0.copy(); tp[j] += step
            tm = theta0.copy(); tm[j] -= step
            J[:, j] = (fwd_fn(tp) - fwd_fn(tm)) / (2.0 * step)
        W = 1.0 / (sig_vec**2)
        F = (J.T * W) @ J
        eigs = np.sort(np.linalg.eigvalsh(F))
        eig_min = float(max(eigs[0], 1e-30))
        eig_max = float(eigs[-1])
        cond = eig_max / eig_min
        log10_det = float(np.sum(np.log10(np.maximum(eigs, 1e-30))))
        cov = np.linalg.pinv(F, rcond=1e-14)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        corr = cov / np.outer(np.maximum(se, 1e-18), np.maximum(se, 1e-18))
        return {
            "param_names": theta_names,
            "eigenvalues": [float(e) for e in eigs],
            "rank_numerical": int(np.sum(eigs > 1e-6 * eig_max)),
            "condition_number_kappa": float(cond),
            "log10_kappa": round(math.log10(cond), 3),
            "log10_det_FIM": round(log10_det, 3),
            "cramer_rao_SE_log": {theta_names[i]: round(float(se[i]), 4) for i in range(n_p)},
            "corr_eps_dil_vs_R_k": round(float(corr[0, 1]), 4),
            "corr_eps_dil_vs_sigma_k": round(float(corr[0, 2]), 4),
            "corr_R_k_vs_sigma_k": round(float(corr[1, 2]), 4),
            "corr_matrix": [[round(float(corr[i, j]), 4) for j in range(n_p)] for i in range(n_p)],
        }

    fim_fric_steady = fim_analysis(lambda th: forward_friction_only(th, include_transient_dc=False), sig_fric_no_dc)
    fim_fric = fim_analysis(lambda th: forward_friction_only(th, include_transient_dc=True), sig_fric)
    fim_coup = fim_analysis(forward_coupled_b2, sig_coupled)
    kappa_reduction_factor = fim_fric["condition_number_kappa"] / max(fim_coup["condition_number_kappa"], 1e-12)
    return {
        "friction_only_steady_rank_deficient": fim_fric_steady,
        "friction_only_with_transient_Dc": fim_fric,
        "coupled_b2_friction_dilation_perm_inversion": fim_coup,
        "condition_number_reduction_factor": round(float(kappa_reduction_factor), 2),
        "log10_kappa_reduction": round(fim_fric["log10_kappa"] - fim_coup["log10_kappa"], 3),
    }


def run_b2_benchmark():
    records, rsf_rows, osc_perm, dil_curves = parse_b2_all_tables()
    blind_res, (pk, pd_fit) = fit_and_blind_predict_b2(records)
    fim_res = compute_fim_identifiability(records, pk)

    print("B2 constitutive calibration and hold-out validation (Scuderi et al., 2025)")
    print("Calibrated on end-members {Q100, Q70I30, I100}:")
    for k, v in blind_res["calibrated_params"].items():
        print(f"  {k:28s} = {v}")
    print("\nHeld-out Blind Test on Intermediate Fabrics {Q50I50, Q30I70} (6 tests):")
    for k, v in blind_res["blind_test_metrics_6tests_Q50I50_Q30I70"].items():
        print(f"  {k:28s} = {v}")
    print("\nPer-Test Summary across All 15 Real Experiments:")
    print(f"{'Regime':8s} {'Fab':7s} {'Split':5s} | {'log10k':7s} {'h(mm)':5s} {'mu':5s} {'a-b_mn':7s} {'eps_dil':9s} | {'Pi_dil':6s} {'W_d':8s} {'Kc_R':6s} {'Kc_HM':6s} {'Brk%':5s}")
    for r in records:
        sp = "CAL" if r["is_calibration"] else "BLIND"
        print(
            f"{r['regime']:8s} {r['fabric']:7s} {sp:5s} | {r['log10_k']:7.3f} {r['h_gouge_mm']:5.2f} {r['mu_ss']:5.3f} "
            f"{r['a_minus_b_mean']:+7.4f} {r['eps_dil']:+9.2e} | {r['Pi_d']:6.3f} {r['W_d_at_100um_s']:8.2e} "
            f"{r['Kc_Ruina_MPa_mm']:6.3f} {r['Kc_HM_MPa_mm']:6.3f} {r['dilatancy_braking_pct']:5.1f}"
        )

    print("\nFisher Information Matrix identifiability summary")
    fs = fim_res["friction_only_steady_rank_deficient"]
    ff = fim_res["friction_only_with_transient_Dc"]
    fc = fim_res["coupled_b2_friction_dilation_perm_inversion"]
    print(f"  Friction-only (steady)  : rank={fs['rank_numerical']}/5 (nullspace in ln R_k + ln Dc), corr(eps,Rk)={fs['corr_eps_dil_vs_R_k']:+.4f}")
    print(f"  Friction-only (+Dc_app) : kappa(F) = {ff['condition_number_kappa']:.2f} (log10={ff['log10_kappa']}), corr(ln eps_dil, ln R_k) = {ff['corr_eps_dil_vs_R_k']:+.4f}, SE(ln eps_dil)={ff['cramer_rao_SE_log']['ln_eps_dil']:.4f}, SE(ln R_k)={ff['cramer_rao_SE_log']['ln_R_k']:.4f}")
    print(f"  Coupled B2 inversion    : kappa(F) = {fc['condition_number_kappa']:.2f} (log10={fc['log10_kappa']}), corr(ln eps_dil, ln R_k) = {fc['corr_eps_dil_vs_R_k']:+.4f}, SE(ln eps_dil)={fc['cramer_rao_SE_log']['ln_eps_dil']:.4f}, SE(ln R_k)={fc['cramer_rao_SE_log']['ln_R_k']:.4f}")
    print(f"  Conditioning Improvement: {fim_res['condition_number_reduction_factor']:.1f}x ({fim_res['log10_kappa_reduction']:.2f} orders of magnitude)")

    out = {
        "benchmark": "B2",
        "source": "Scuderi, Giorgetti, Wibberley & Collettini (2025, EPSL)",
        "parameter_mapping": {
            "Pi_d": "eps_dil * mu_ss / (S * sigma'_n * a)  [matches monotonic_dispersion.py]",
            "Pi_dil_SR95": "Pi_d / (B - 1) = eps_dil * mu_ss / (S * sigma'_n * (b - a))  [Segall & Rice 1995]",
        },
        "evaluation_protocol": (
            "Permeability compaction/percolation and dilatancy laws calibrated strictly on {Q100, Q70I30, I100}; "
            "held-out {Q50I50, Q30I70} blind-predicted across all 3 stress/pore-pressure regimes."
        ),
        "all_15_experiments": records,
        "oscillation_permeability_summary": osc_perm,
        "blind_validation": blind_res,
        "fim_identifiability": fim_res,
    }
    (OUT_DIR / "b2_results.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    # Save plotting arrays
    arr_out = dict(dil_curves)
    arr_out["phyllo_frac"] = PHYLLO_FRAC
    arr_out["shale_pct"] = SHALE_PCT
    arr_out["fim_corr_friction_only"] = np.array(ff["corr_matrix"])
    arr_out["fim_corr_coupled_b2"] = np.array(fc["corr_matrix"])
    np.savez_compressed(OUT_DIR / "b2_arrays.npz", **arr_out)
    print(f"\nSaved {OUT_DIR / 'b2_results.json'} and {OUT_DIR / 'b2_arrays.npz'}")


if __name__ == "__main__":
    run_b2_benchmark()

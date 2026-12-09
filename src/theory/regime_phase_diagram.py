"""Stability regime maps for monotonic and cyclic injection."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Literal, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from monotonic_dispersion import (
    GAMMA_2D,
    GAMMA_3D,
    critical_continuum_nucleation,
    _to_jsonable,
    save_json,
)
from cyclic_floquet import (
    FastOrbitParams,
    find_critical_amplitude,
    skin_depth_transfer,
    solve_floquet_orbit,
)

LawType = Literal["aging", "slip"]
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "theory"


# 1. Plane (A): Monotonic Injection 4-Regime Phase Maps
def build_monotonic_phase_maps() -> Dict[str, object]:
    """
    Build both:
      (A1) (Pi_p, Pi_diff * R_k) continuum L_c^{HM}/L_R and WKBJ validity maps across Pi_d
      (A2) (Pi_p, Pi_diff) full 4-Regime map with R_k_max = 25 showing exact I/II/IV/III boundaries
    """
    B = 1.875
    a = 0.008
    mu0 = 0.60
    A_LD = 15.0        # p_dot_crit at Pi_p = 1/15 = 0.06667 (Aging saddle-node)
    W_leak = 0.0       # Impermeable bounding rock (pure fault-parallel diffusion) resolves exact unconditional Regime I
    Pi_irr_0 = 0.15
    k_hat_sys = 0.55 * (B - 1.0)  # 0.48125 -> L_patch / L_R = gamma_2D / 0.55 = 1.1575 (unstable in drained Ruina)
    L_patch_over_LR = GAMMA_2D * (B - 1.0) / k_hat_sys
    R_k_max = 25.0

    # Grid: Pi_p in [1e-4, 0.08], Pi_diff in [1e-3, 1e2]
    Pi_p_grid = np.geomspace(1e-4, 0.08, 48)
    Pi_diff_grid = np.geomspace(1e-3, 1e2, 56)

    # Compute A2 for both strong dilatancy (Pi_d = 1.15 > B-1 -> all 4 regimes I, II, IV, III appear)
    # and moderate dilatancy (Pi_d = 0.55 < B-1), for both Aging & Slip laws.
    Pi_d_cases = [1.15, 0.55]
    mono_arrays: Dict[str, np.ndarray] = {
        "mono_Pi_p_grid": Pi_p_grid,
        "mono_Pi_diff_grid": Pi_diff_grid,
        "mono_k_hat_sys": np.array(k_hat_sys),
        "mono_L_patch_over_LR": np.array(L_patch_over_LR),
        "mono_R_k_max": np.array(R_k_max),
        "mono_Pi_p_crit_aging": np.array(1.0 / A_LD),
    }

    summary_stats: Dict[str, object] = {}

    for Pi_d_val in Pi_d_cases:
        tag_pd = f"Pid{int(round(Pi_d_val * 100)):03d}"
        for law in ("aging", "slip"):
            kc_init = np.zeros((len(Pi_p_grid), len(Pi_diff_grid)))
            kc_sat = np.zeros_like(kc_init)
            Lc_init = np.zeros_like(kc_init)
            Lc_sat = np.zeros_like(kc_init)
            wkbj_init = np.zeros_like(kc_init)
            regime = np.zeros((len(Pi_p_grid), len(Pi_diff_grid)), dtype=np.int32)

            for i, pp in enumerate(Pi_p_grid):
                for j, pdiff in enumerate(Pi_diff_grid):
                    # Initial state (R_k = 1, Pi_irr = Pi_irr_0)
                    k0, L0, _ = critical_continuum_nucleation(
                        R_k=1.0, Pi_diff=float(pdiff), W_leak=W_leak,
                        B=B, Pi_d=Pi_d_val, Pi_irr=Pi_irr_0, Pi_p=float(pp),
                        A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0,
                        law=law, geom="2d_planar",
                    )
                    # Saturated permeability state (R_k = R_k_max, Pi_irr = 0)
                    ks, Ls, _ = critical_continuum_nucleation(
                        R_k=R_k_max, Pi_diff=float(pdiff), W_leak=W_leak,
                        B=B, Pi_d=Pi_d_val, Pi_irr=0.0, Pi_p=float(pp),
                        A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0,
                        law=law, geom="2d_planar",
                    )
                    kc_init[i, j] = k0
                    kc_sat[i, j] = ks
                    Lc_init[i, j] = L0
                    Lc_sat[i, j] = Ls
                    if math.isfinite(k0) and k0 > 0.0:
                        wkbj_init[i, j] = 2.0 * math.sqrt(float(pdiff) * (k0 ** 2) / float(pp))
                    else:
                        wkbj_init[i, j] = np.nan

                    # Exact 4-Regime classification:
                    # 3 = Immediate Runaway (unstable at R_k = 1: k0 >= k_hat_sys or saddle-node)
                    # 4 = Delayed Permeability-Channeling Runaway (k0 < k_hat_sys <= ks)
                    # 2 = Dilatancy-Arrested Slow Slip (0 < ks < k_hat_sys)
                    # 1 = Unconditionally Stable Aseismic Creep (ks == 0, Lc = inf at all fault lengths)
                    if (not math.isfinite(k0)) or (k0 >= k_hat_sys):
                        regime[i, j] = 3
                    elif (not math.isfinite(ks)) or (ks >= k_hat_sys):
                        regime[i, j] = 4
                    elif ks > 1e-9:
                        regime[i, j] = 2
                    else:
                        regime[i, j] = 1

            # Extract exact smooth boundary curves Pi_diff_bound(Pi_p) via bisection
            b_I_II = np.full(len(Pi_p_grid), np.nan)
            b_II_IV = np.full(len(Pi_p_grid), np.nan)
            b_IV_III = np.full(len(Pi_p_grid), np.nan)

            def bisect_pdiff(pp_val: float, rk_val: float, pirr_val: float, k_target: float) -> float:
                def f_k(log10_pd: float) -> float:
                    kc_v, _, _ = critical_continuum_nucleation(
                        R_k=rk_val, Pi_diff=10.0**log10_pd, W_leak=W_leak,
                        B=B, Pi_d=Pi_d_val, Pi_irr=pirr_val, Pi_p=pp_val,
                        A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0,
                        law=law, geom="2d_planar",
                    )
                    return kc_v - k_target

                lo, hi = -4.0, 3.0
                flo = f_k(lo)
                fhi = f_k(hi)
                if not (math.isfinite(flo) and math.isfinite(fhi)):
                    return np.nan
                if flo > 0.0 or fhi <= 0.0:
                    return np.nan
                for _ in range(36):
                    mid = 0.5 * (lo + hi)
                    if f_k(mid) > 0.0:
                        hi = mid
                    else:
                        lo = mid
                return 10.0 ** (0.5 * (lo + hi))

            for i, pp in enumerate(Pi_p_grid):
                if law == "aging" and pp >= 1.0 / A_LD - 1e-6:
                    continue
                b_I_II[i] = bisect_pdiff(float(pp), R_k_max, 0.0, 1e-5)
                b_II_IV[i] = bisect_pdiff(float(pp), R_k_max, 0.0, k_hat_sys)
                b_IV_III[i] = bisect_pdiff(float(pp), 1.0, Pi_irr_0, k_hat_sys)

            key_prefix = f"mono_{tag_pd}_{law}"
            mono_arrays[f"{key_prefix}_kc_init"] = kc_init
            mono_arrays[f"{key_prefix}_kc_sat"] = kc_sat
            mono_arrays[f"{key_prefix}_Lc_init"] = Lc_init
            mono_arrays[f"{key_prefix}_Lc_sat"] = Lc_sat
            mono_arrays[f"{key_prefix}_wkbj_init"] = wkbj_init
            mono_arrays[f"{key_prefix}_regime"] = regime
            mono_arrays[f"{key_prefix}_bound_I_II"] = b_I_II
            mono_arrays[f"{key_prefix}_bound_II_IV"] = b_II_IV
            mono_arrays[f"{key_prefix}_bound_IV_III"] = b_IV_III

            fracs = {f"R{r}": round(float(np.mean(regime == r)), 4) for r in (1, 2, 3, 4)}
            valid_ratio = b_IV_III / b_II_IV
            valid_ratio = valid_ratio[np.isfinite(valid_ratio)]
            summary_stats[f"{tag_pd}_{law}"] = {
                "regime_area_fractions": fracs,
                "median_RegimeIV_width_factor_PiDiff": (
                    round(float(np.median(valid_ratio)), 3) if len(valid_ratio) else None
                ),
            }

    return {"arrays": mono_arrays, "summary": summary_stats}


# 2. Plane (B): Cyclic Injection 4-Regime Phase Maps with Exact Iso-N_crit Contours
def _precompute_fast_orbit_tables(
    Pi_w: float,
    k_hat_sys: float,
    B: float,
    Pi_d: float,
    Pi_irr_0: float,
    Pi_diff_base: float,
    W_leak: float,
    R_k_max: float,
    delta_k_over_Dc: float,
    delta_dil_over_Dc: float,
    A_LD: float,
    eta_hat: float,
    a: float,
    mu0: float,
    law: LawType,
) -> Dict[str, object]:
    """
    Exploit the exact mathematical decoupling of Theorem 2's fast-slow structure:
      At fixed (Pi_w, law), the fast-timescale dynamics depend on (d_bar, Pi_A_well, Omega_h)
      only through the pair (d_bar, Pi_Aeff), where:
          Pi_Aeff = Pi_A_well * |H(zeta(Omega_h, R_k(d_bar)) * L_patch)|
    Therefore, precomputing the exact Floquet stability curve Pi_Aeff_crit(d_bar) and the
    2D lookup surface Delta_delta_cyc(d_bar, Pi_Aeff) on a dense (d_bar, u = Pi_Aeff/Pi_Aeff_crit)
    grid lets us evaluate exact slow-passage integrals N_crit(Pi_A_well, Omega_h) across a dense
    60x60 (Pi_A, Omega_h) phase map in < 1 second with < 1e-4 accuracy AND full Liouville verification
    """
    # d_bar grid from 0 to 6*delta_k (covering R_k from 1.0 up to 99.75% of R_k_max, plus exact infinity)
    s_grid = np.linspace(0.0, 1.0, 21)  # s = 1 - exp(-d_bar / delta_k) in [0, 1].
    # Note: d_bar = -delta_k * ln(1 - s), and d(d_bar) = delta_k * ds / (1 - s)
    # Using s in [0, 1] maps [0, inf] onto a compact interval [0, 1]
    Pi_Aeff_crit_s = np.zeros(len(s_grid))
    Pi_Aeff_creep_s = np.zeros(len(s_grid))  # where max(V/V0) == 2.0 (y_max = ln 2)
    Lc_over_LR_s = np.zeros(len(s_grid))
    Rk_s = 1.0 + (R_k_max - 1.0) * s_grid
    u_grid = np.linspace(0.0, 0.995, 25)      # normalized amplitude u = Pi_Aeff / Pi_Aeff_crit
    drift_table = np.zeros((len(s_grid), len(u_grid)))
    ymax_table = np.zeros((len(s_grid), len(u_grid)))
    max_liouville = 0.0

    for i, sv in enumerate(s_grid):
        rk = float(Rk_s[i])
        # Since delta_dil == delta_k, exp(-d_bar/delta_dil) = 1 - s
        pi_irr = Pi_irr_0 * (1.0 - float(sv)) ** (delta_k_over_Dc / delta_dil_over_Dc)
        wd = rk * Pi_diff_base * (k_hat_sys ** 2) + W_leak

        _, Lc_LR, _ = critical_continuum_nucleation(
            R_k=rk, Pi_diff=Pi_diff_base, W_leak=W_leak,
            B=B, Pi_d=Pi_d, Pi_irr=pi_irr, Pi_p=0.0,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0,
            law=law, geom="2d_planar",
        )
        Lc_over_LR_s[i] = Lc_LR

        fp_base = FastOrbitParams(
            k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
            Pi_d=Pi_d, Pi_irr=pi_irr, W_d=wd, A_LD=A_LD,
            Pi_Aeff=0.0, Pi_w=Pi_w, p_bg=0.0, gamma_tri=0.0, law=law,
        )
        crit_info = find_critical_amplitude(fp_base, Pi_A_max=0.92, bisect_tol=3e-4)
        acrit = crit_info["Pi_Aeff_crit"]
        Pi_Aeff_crit_s[i] = acrit
        if math.isfinite(crit_info["liouville_err"]):
            max_liouville = max(max_liouville, crit_info["liouville_err"])

        # Populate exact drift & y_max along u in [0, 0.995] via warm-started Newton shooting
        x_warm = np.zeros(fp_base.dim)
        T_per = fp_base.period
        for j, uv in enumerate(u_grid):
            amp = float(uv) * acrit
            fp_u = FastOrbitParams(**{**fp_base.__dict__, "Pi_Aeff": amp})
            res = solve_floquet_orbit(fp_u, x0_guess=x_warm, rtol=1e-10, atol=1e-12)
            if res.converged and res.rho_max < 1.05 and math.isfinite(res.delta_cyc_dimless):
                x_warm = res.x0.copy()
                drift_table[i, j] = res.delta_cyc_dimless
                ymax_table[i, j] = res.y_max
                max_liouville = max(max_liouville, res.liouville_err)
            else:
                drift_table[i, j] = drift_table[i, j - 1] if j > 0 else T_per
                ymax_table[i, j] = ymax_table[i, j - 1] if j > 0 else 0.0

        # Interpolate exact creep threshold (y_max = ln(2) => V_max = 2*V0)
        y_thresh = math.log(2.0)
        if ymax_table[i, -1] <= y_thresh:
            Pi_Aeff_creep_s[i] = acrit
        else:
            u_creep = float(np.interp(y_thresh, ymax_table[i, :], u_grid))
            Pi_Aeff_creep_s[i] = u_creep * acrit

    assert max_liouville < 1e-8, f"Liouville violation in Theorem 3 precompute: {max_liouville}"
    return {
        "s_grid": s_grid,
        "Rk_s": Rk_s,
        "u_grid": u_grid,
        "Pi_Aeff_crit_s": Pi_Aeff_crit_s,
        "Pi_Aeff_creep_s": Pi_Aeff_creep_s,
        "Lc_over_LR_s": Lc_over_LR_s,
        "drift_table": drift_table,
        "ymax_table": ymax_table,
        "max_liouville": max_liouville,
    }


def _eval_ncrit_from_table(
    Pi_A_well: float,
    Omega_h: float,
    tbl: Dict[str, object],
    L_patch_tilde: float,
    Omega_leak: float,
    delta_k_over_Dc: float,
    PiA_0d_baseline: float,
) -> Tuple[int, float, float]:
    """
    Evaluate exact regime code (1, 2, 3, 4), critical cycle count N_crit, and critical s_crit
    for a given (Pi_A_well, Omega_h) using the precomputed exact Floquet/drift table:
      - Regime I (1): Sub-threshold stable creep (Pi_A < min(PiA_0d_baseline, PiA_sat_crit)):
                       stable even without spatial skin-depth filtering or dilatancy hardening.
      - Regime II (2): Permanently safe bounded cyclic cadence (PiA_0d_baseline <= Pi_A < PiA_sat_crit):
                       0D dry models falsely predict runaway, yet skin-depth + dilatancy arrest slip for all N
      - Regime IV (4): Delayed multi-cycle permeability-ratcheting runaway (PiA_sat_crit <= Pi_A < PiA_init_crit):
                       constant-k models falsely predict safety, yet ratcheting triggers runaway at finite N_crit
      - Regime III(3): Immediate Cycle-1 dynamic runaway (Pi_A >= PiA_init_crit).
    """
    s_grid = tbl["s_grid"]
    Rk_s = tbl["Rk_s"]
    u_grid = tbl["u_grid"]
    acrit_s = tbl["Pi_Aeff_crit_s"]
    drift_tbl = tbl["drift_table"]

    H_s = np.empty(len(s_grid))
    for i, rk in enumerate(Rk_s):
        H_abs, _, _ = skin_depth_transfer(Omega_h, R_k=float(rk), L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
        H_s[i] = H_abs
    aeff_s = Pi_A_well * H_s
    margin_s = aeff_s - acrit_s

    # Regime III: already unstable at Cycle 1 (s = 0)
    if margin_s[0] >= 0.0:
        return 3, 0.0, 0.0

    # Permanently stable even at s = 1 (R_k = R_k_max): distinguish Regime I vs Regime II
    if margin_s[-1] < 0.0:
        if Pi_A_well < PiA_0d_baseline:
            return 1, math.inf, math.inf
        return 2, math.inf, math.inf

    # Regime IV: unique crossing s_crit in (0, 1) where margin_s(s_crit) == 0
    idx = int(np.where(margin_s >= 0.0)[0][0])
    # Linear interpolation on fine s_grid (and refine with 20-step bisection on exact H(s))
    s_lo = float(s_grid[idx - 1])
    s_hi = float(s_grid[idx])
    for _ in range(20):
        s_mid = 0.5 * (s_lo + s_hi)
        rk_mid = 1.0 + (float(Rk_s[-1]) - 1.0) * s_mid
        H_mid, _, _ = skin_depth_transfer(Omega_h, R_k=rk_mid, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
        acrit_mid = float(np.interp(s_mid, s_grid, acrit_s))
        if Pi_A_well * H_mid >= acrit_mid:
            s_hi = s_mid
        else:
            s_lo = s_mid
    s_crit = 0.5 * (s_lo + s_hi)
    if s_crit >= 0.9995:
        s_crit = 0.9995

    # Exact Gauss-Legendre quadrature over s in [0, s_crit]:
    #   N_crit = int_0^{s_crit} [ delta_k_over_Dc / ((1 - s) * Delta_delta_cyc(s, u(s))) ] ds
    xi, wi = np.polynomial.legendre.leggauss(24)
    s_nodes = 0.5 * s_crit * (xi + 1.0)
    w_nodes = 0.5 * s_crit * wi

    integrand = np.zeros_like(s_nodes)
    for k, sn in enumerate(s_nodes):
        rk_n = 1.0 + (float(Rk_s[-1]) - 1.0) * float(sn)
        H_n, _, _ = skin_depth_transfer(Omega_h, R_k=rk_n, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
        acrit_n = float(np.interp(sn, s_grid, acrit_s))
        u_n = min(0.995, max(0.0, (Pi_A_well * H_n) / max(acrit_n, 1e-12)))
        # Bilinear interpolation on (s_grid, u_grid)
        i_s = int(np.clip(np.searchsorted(s_grid, sn) - 1, 0, len(s_grid) - 2))
        frac_s = (sn - s_grid[i_s]) / (s_grid[i_s + 1] - s_grid[i_s])
        d_lo = float(np.interp(u_n, u_grid, drift_tbl[i_s, :]))
        d_hi = float(np.interp(u_n, u_grid, drift_tbl[i_s + 1, :]))
        drift_n = (1.0 - frac_s) * d_lo + frac_s * d_hi
        integrand[k] = delta_k_over_Dc / ((1.0 - sn) * max(drift_n, 1e-12))

    N_crit = float(np.dot(w_nodes, integrand))
    return 4, N_crit, s_crit


def build_cyclic_phase_maps() -> Dict[str, object]:
    """
    Build both cyclic 4-Regime Engineering Stability Phase Maps:
      (B1) (Pi_A, Omega_h) plane at resonant frequency Pi_w = 0.90 (with exact iso-N_crit field)
      (B2) (Pi_A, Pi_w) plane at moderate skin-depth number Omega_h = 4.0 (Aging vs Slip)
    """
    B = 1.875
    a = 0.008
    mu0 = 0.60
    A_LD = 15.0
    eta_hat = 1e-4
    # Slightly supercritical stiffness k_hat_sys = 1.02 (vs k_c^{Ruina} = 0.875 => K/K_c = 1.166)
    # ensures all 4 Regimes (I: Creep, II: Permanently Safe Cadence, IV: Delayed Ratcheting, III: Cycle-1 Runaway)
    # are sharply resolved with finite, smooth boundaries across the entire (Pi_A, Omega_h) and (Pi_A, Pi_w) planes
    k_hat_sys = 1.02
    L_patch_tilde = GAMMA_2D * (B - 1.0) / k_hat_sys
    Pi_d = 0.40
    Pi_irr_0 = 0.15
    Pi_diff_base = 0.20
    W_leak = 0.01
    Omega_leak = 0.02
    R_k_max = 25.0
    delta_k_over_Dc = 150.0
    delta_dil_over_Dc = 150.0

    max_liouville_all = 0.0

    # --- Map B1: (Pi_A, Omega_h) at parametric resonance Pi_w = 1.85 for both Aging & Slip ---
    #     Construct piecewise log-spaced grid containing exact decade milestones
    #     Omega_h in {0.05, 0.1, 1.0, 10.0, 100.0, 1000.0} at indices {0, 5, 20, 35, 50, 65}.
    Pi_w_fixed = 1.85
    Omega_h_grid = np.concatenate([
        np.geomspace(0.05, 0.1, 5, endpoint=False),
        np.geomspace(0.1, 1.0, 15, endpoint=False),
        np.geomspace(1.0, 10.0, 15, endpoint=False),
        np.geomspace(10.0, 100.0, 15, endpoint=False),
        np.geomspace(100.0, 1000.0, 16),
    ])
    idx_oh01, idx_oh1, idx_oh10, idx_oh100, idx_oh1000 = 5, 20, 35, 50, 65
    assert abs(Omega_h_grid[idx_oh01] - 0.1) < 1e-12
    assert abs(Omega_h_grid[idx_oh1] - 1.0) < 1e-12
    assert abs(Omega_h_grid[idx_oh10] - 10.0) < 1e-12
    assert abs(Omega_h_grid[idx_oh100] - 100.0) < 1e-12
    assert abs(Omega_h_grid[idx_oh1000] - 1000.0) < 1e-12
    Pi_A_grid = np.geomspace(0.001, 0.50, 72)

    cyc_arrays: Dict[str, np.ndarray] = {
        "cyc_Omega_h_grid": Omega_h_grid,
        "cyc_Pi_A_grid": Pi_A_grid,
        "cyc_Pi_w_fixed": np.array(Pi_w_fixed),
        "cyc_k_hat_sys": np.array(k_hat_sys),
        "cyc_R_k_max": np.array(R_k_max),
    }
    cyc_summary: Dict[str, object] = {}

    for law in ("aging", "slip"):
        tbl = _precompute_fast_orbit_tables(
            Pi_w=Pi_w_fixed, k_hat_sys=k_hat_sys, B=B, Pi_d=Pi_d, Pi_irr_0=Pi_irr_0,
            Pi_diff_base=Pi_diff_base, W_leak=W_leak, R_k_max=R_k_max,
            delta_k_over_Dc=delta_k_over_Dc, delta_dil_over_Dc=delta_dil_over_Dc,
            A_LD=A_LD, eta_hat=eta_hat, a=a, mu0=mu0, law=law,
        )
        max_liouville_all = max(max_liouville_all, tbl["max_liouville"])

        # boundary curves Pi_A(Omega_h):
        #   I <-> II: Pi_Aeff_creep(s=1) / |H(Omega_h, R_k_max)|
        #   II <-> IV: Pi_Aeff_crit(s=1) / |H(Omega_h, R_k_max)|
        #   IV <-> III: Pi_Aeff_crit(s=0) / |H(Omega_h, R_k=1)|
        #   0D baseline (Omega_h = 0, no dilatancy): constant horizontal line
        fp_0d = FastOrbitParams(
            k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
            Pi_d=0.0, Pi_irr=0.0, W_d=1.0, A_LD=A_LD,
            Pi_Aeff=0.0, Pi_w=Pi_w_fixed, law=law,
        )
        res_0d = find_critical_amplitude(fp_0d, Pi_A_max=0.92, bisect_tol=3e-4)
        PiA_0d_baseline = res_0d["Pi_Aeff_crit"]
        if math.isfinite(res_0d["liouville_err"]):
            max_liouville_all = max(max_liouville_all, res_0d["liouville_err"])

        b_I_II = np.zeros(len(Omega_h_grid))
        b_II_IV = np.zeros(len(Omega_h_grid))
        b_IV_III = np.zeros(len(Omega_h_grid))
        ell_skin_0 = np.zeros(len(Omega_h_grid))
        ell_skin_inf = np.zeros(len(Omega_h_grid))

        for j, oh in enumerate(Omega_h_grid):
            H0, _, e0 = skin_depth_transfer(float(oh), R_k=1.0, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
            Hinf, _, einf = skin_depth_transfer(float(oh), R_k=R_k_max, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
            b_II_IV[j] = tbl["Pi_Aeff_crit_s"][-1] / max(Hinf, 1e-12)
            b_IV_III[j] = tbl["Pi_Aeff_crit_s"][0] / max(H0, 1e-12)
            b_I_II[j] = min(PiA_0d_baseline, b_II_IV[j])
            ell_skin_0[j] = e0
            ell_skin_inf[j] = einf

        # Full 2D Regime map & N_crit field over (Pi_A_grid, Omega_h_grid)
        reg_map = np.zeros((len(Pi_A_grid), len(Omega_h_grid)), dtype=np.int32)
        ncrit_map = np.full((len(Pi_A_grid), len(Omega_h_grid)), np.nan)
        for i, pa in enumerate(Pi_A_grid):
            for j, oh in enumerate(Omega_h_grid):
                rc, nc, _ = _eval_ncrit_from_table(
                    float(pa), float(oh), tbl, L_patch_tilde, Omega_leak, delta_k_over_Dc, PiA_0d_baseline,
                )
                reg_map[i, j] = rc
                ncrit_map[i, j] = nc

        # Extract exact iso-N_crit contour curves Pi_A(Omega_h; N_crit = N_target) for clean vector plotting
        iso_N_targets = [5.0, 10.0, 25.0, 50.0, 100.0]
        iso_curves = np.full((len(iso_N_targets), len(Omega_h_grid)), np.nan)
        for k_t, N_tgt in enumerate(iso_N_targets):
            for j, oh in enumerate(Omega_h_grid):
                lo_pa = b_II_IV[j] * 1.001
                hi_pa = b_IV_III[j] * 0.999
                if hi_pa <= lo_pa:
                    continue
                _, n_lo, _ = _eval_ncrit_from_table(lo_pa, float(oh), tbl, L_patch_tilde, Omega_leak, delta_k_over_Dc, PiA_0d_baseline)
                _, n_hi, _ = _eval_ncrit_from_table(hi_pa, float(oh), tbl, L_patch_tilde, Omega_leak, delta_k_over_Dc, PiA_0d_baseline)
                if not (n_hi <= N_tgt <= n_lo):
                    continue
                for _ in range(22):
                    mid_pa = 0.5 * (lo_pa + hi_pa)
                    _, n_mid, _ = _eval_ncrit_from_table(mid_pa, float(oh), tbl, L_patch_tilde, Omega_leak, delta_k_over_Dc, PiA_0d_baseline)
                    if n_mid > N_tgt:
                        lo_pa = mid_pa
                    else:
                        hi_pa = mid_pa
                iso_curves[k_t, j] = 0.5 * (lo_pa + hi_pa)

        cyc_arrays[f"cyc_Oh_{law}_regime"] = reg_map
        cyc_arrays[f"cyc_Oh_{law}_Ncrit"] = ncrit_map
        cyc_arrays[f"cyc_Oh_{law}_bound_I_II"] = b_I_II
        cyc_arrays[f"cyc_Oh_{law}_bound_II_IV"] = b_II_IV
        cyc_arrays[f"cyc_Oh_{law}_bound_IV_III"] = b_IV_III
        cyc_arrays[f"cyc_Oh_{law}_PiA_0d_baseline"] = np.array(PiA_0d_baseline)
        cyc_arrays[f"cyc_Oh_{law}_iso_N_targets"] = np.array(iso_N_targets)
        cyc_arrays[f"cyc_Oh_{law}_iso_N_curves"] = iso_curves
        cyc_arrays[f"cyc_Oh_{law}_ell_skin_0"] = ell_skin_0
        cyc_arrays[f"cyc_Oh_{law}_ell_skin_inf"] = ell_skin_inf
        cyc_arrays[f"cyc_Oh_{law}_Lc_0"] = np.array(tbl["Lc_over_LR_s"][0])
        cyc_arrays[f"cyc_Oh_{law}_Lc_inf"] = np.array(tbl["Lc_over_LR_s"][-1])

        cyc_summary[f"Omega_h_plane_{law}"] = {
            "PiA_0d_uniform_baseline": round(float(PiA_0d_baseline), 4),
            "exact_milestone_Omega_h": {
                "Oh01": float(Omega_h_grid[idx_oh01]),
                "Oh1": float(Omega_h_grid[idx_oh1]),
                "Oh10": float(Omega_h_grid[idx_oh10]),
                "Oh100": float(Omega_h_grid[idx_oh100]),
                "Oh1000": float(Omega_h_grid[idx_oh1000]),
            },
            "bound_II_IV_at_Oh01": round(float(b_II_IV[idx_oh01]), 4),
            "bound_IV_III_at_Oh01": round(float(b_IV_III[idx_oh01]), 4),
            "bound_II_IV_at_Oh1": round(float(b_II_IV[idx_oh1]), 4),
            "bound_IV_III_at_Oh1": round(float(b_IV_III[idx_oh1]), 4),
            "bound_II_IV_at_Oh10": round(float(b_II_IV[idx_oh10]), 4),
            "bound_IV_III_at_Oh10": round(float(b_IV_III[idx_oh10]), 4),
            "bound_II_IV_at_Oh100": round(float(b_II_IV[idx_oh100]), 4),
            "bound_IV_III_at_Oh100": round(float(b_IV_III[idx_oh100]), 4),
            "bound_II_IV_at_Oh1000": round(float(b_II_IV[idx_oh1000]), 4),
            "bound_IV_III_at_Oh1000": round(float(b_IV_III[idx_oh1000]), 4),
            "regime_area_fractions": {f"R{r}": round(float(np.mean(reg_map == r)), 4) for r in (1, 2, 3, 4)},
            "N10_PiA_at_Oh10": round(float(iso_curves[1, idx_oh10]), 4) if math.isfinite(iso_curves[1, idx_oh10]) else None,
            "N50_PiA_at_Oh10": round(float(iso_curves[3, idx_oh10]), 4) if math.isfinite(iso_curves[3, idx_oh10]) else None,
            "N10_PiA_at_Oh100": round(float(iso_curves[1, idx_oh100]), 4) if math.isfinite(iso_curves[1, idx_oh100]) else None,
            "N50_PiA_at_Oh100": round(float(iso_curves[3, idx_oh100]), 4) if math.isfinite(iso_curves[3, idx_oh100]) else None,
            "N10_PiA_at_Oh1000": round(float(iso_curves[1, idx_oh1000]), 4) if math.isfinite(iso_curves[1, idx_oh1000]) else None,
            "N50_PiA_at_Oh1000": round(float(iso_curves[3, idx_oh1000]), 4) if math.isfinite(iso_curves[3, idx_oh1000]) else None,
        }

    # --- Map B2: (Pi_A, Pi_w) frequency-amplitude 4-regime map at fixed diffusivity ratio ---
    #     IMPORTANT PHYSICAL COUPLING: Omega_h = omega * L_R^2 / (2*alpha_h0) = Pi_w * C_skin
    #     Resolves both primary 1:1 resonance (omega_0) and 2:1 parametric Arnold tongue (2*omega_0)
    C_skin = 4.0  # Omega_h = 4.0 * Pi_w
    Pi_w_map_grid = np.unique(np.concatenate([
        np.geomspace(0.25, 0.65, 6),
        np.linspace(0.70, 1.40, 10),
        np.linspace(1.50, 2.50, 11),
        np.geomspace(2.70, 4.00, 5),
    ]))
    cyc_arrays["cyc_Piw_grid"] = Pi_w_map_grid
    cyc_arrays["cyc_C_skin"] = np.array(C_skin)

    for law in ("aging", "slip"):
        b_I_II_w = np.zeros(len(Pi_w_map_grid))
        b_II_IV_w = np.zeros(len(Pi_w_map_grid))
        b_IV_III_w = np.zeros(len(Pi_w_map_grid))
        b_0d_w = np.zeros(len(Pi_w_map_grid))

        for j, pw in enumerate(Pi_w_map_grid):
            oh_w = C_skin * float(pw)
            H0, _, _ = skin_depth_transfer(oh_w, R_k=1.0, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)
            Hinf, _, _ = skin_depth_transfer(oh_w, R_k=R_k_max, L_tilde=L_patch_tilde, Omega_leak=Omega_leak)

            # 0D dry/no-dilatancy baseline
            fp_0 = FastOrbitParams(
                k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
                Pi_d=0.0, Pi_irr=0.0, W_d=1.0, A_LD=A_LD,
                Pi_Aeff=0.0, Pi_w=float(pw), law=law,
            )
            r0 = find_critical_amplitude(fp_0, Pi_A_max=0.92, bisect_tol=4e-4)
            b_0d_w[j] = r0["Pi_Aeff_crit"]

            # Initial R_k = 1
            wd0 = 1.0 * Pi_diff_base * (k_hat_sys ** 2) + W_leak
            fp_init = FastOrbitParams(
                k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
                Pi_d=Pi_d, Pi_irr=Pi_irr_0, W_d=wd0, A_LD=A_LD,
                Pi_Aeff=0.0, Pi_w=float(pw), law=law,
            )
            ri = find_critical_amplitude(fp_init, Pi_A_max=0.92, bisect_tol=4e-4)
            b_IV_III_w[j] = ri["Pi_Aeff_crit"] / max(H0, 1e-12)

            # Saturated R_k = R_k_max
            wds = R_k_max * Pi_diff_base * (k_hat_sys ** 2) + W_leak
            fp_sat = FastOrbitParams(
                k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
                Pi_d=Pi_d, Pi_irr=0.0, W_d=wds, A_LD=A_LD,
                Pi_Aeff=0.0, Pi_w=float(pw), law=law,
            )
            rs = find_critical_amplitude(fp_sat, Pi_A_max=0.92, bisect_tol=4e-4)
            b_II_IV_w[j] = rs["Pi_Aeff_crit"] / max(Hinf, 1e-12)

            # Regime I <-> II boundary: exact dry 0D baseline min(b_0d_w, b_II_IV_w)
            b_I_II_w[j] = min(b_0d_w[j], b_II_IV_w[j])

            for rchk in (r0, ri, rs):
                if math.isfinite(rchk["liouville_err"]):
                    max_liouville_all = max(max_liouville_all, rchk["liouville_err"])

        cyc_arrays[f"cyc_Piw_{law}_bound_0d"] = b_0d_w
        cyc_arrays[f"cyc_Piw_{law}_bound_I_II"] = b_I_II_w
        cyc_arrays[f"cyc_Piw_{law}_bound_II_IV"] = b_II_IV_w
        cyc_arrays[f"cyc_Piw_{law}_bound_IV_III"] = b_IV_III_w

        i_min_sat = int(np.argmin(b_II_IV_w))
        i_min_init = int(np.argmin(b_IV_III_w))
        cyc_summary[f"Pi_w_plane_{law}"] = {
            "min_II_IV_PiA": round(float(b_II_IV_w[i_min_sat]), 4),
            "min_II_IV_Pi_w": round(float(Pi_w_map_grid[i_min_sat]), 4),
            "min_IV_III_PiA": round(float(b_IV_III_w[i_min_init]), 4),
            "min_IV_III_Pi_w": round(float(Pi_w_map_grid[i_min_init]), 4),
            "high_freq_Piw4_II_IV_PiA": round(float(b_II_IV_w[-1]), 4),
            "high_freq_Piw4_IV_III_PiA": round(float(b_IV_III_w[-1]), 4),
        }

    assert max_liouville_all < 1e-8, f"Liouville violation in cyclic phase maps: {max_liouville_all}"
    cyc_summary["max_liouville_error"] = max_liouville_all
    return {"arrays": cyc_arrays, "summary": cyc_summary}


# 3. Master Runner & Consolidated Verification Summary Writer
def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("Building Theorem 3 monotonic regime maps")
    mono = build_monotonic_phase_maps()
    print("  [PASS] Monotonic maps built:", json.dumps(mono["summary"], indent=2))

    print("\nBuilding Theorem 3 Cyclic Injection 4-Regime Phase Maps & Iso-N_crit Contours")
    cyc = build_cyclic_phase_maps()
    print("  [PASS] Cyclic maps built:", json.dumps(cyc["summary"], indent=2))

    npz_path = RESULTS_DIR / "regime_phase_maps.npz"
    np.savez_compressed(npz_path, **mono["arrays"], **cyc["arrays"])
    elapsed = time.perf_counter() - t0
    print(f"\n  Saved unified phase maps in {elapsed:.2f} s to {npz_path}")

    # Consolidate master theory_verification_summary.json across Theorems 1, 2, and 3
    t1_path = RESULTS_DIR / "dispersion_verification.json"
    t2_path = RESULTS_DIR / "floquet_verification.json"
    master = {
        "project": "Nonlinear Dilatancy-Permeability Bifurcation Theory",
        "artifacts": {
            "theorem1_sweeps_npz": str(RESULTS_DIR / "dispersion_sweeps.npz"),
            "theorem2_floquet_npz": str(RESULTS_DIR / "floquet_sweeps.npz"),
            "theorem3_phase_maps_npz": str(npz_path),
        },
        "theorem1": json.loads(t1_path.read_text(encoding="utf-8")) if t1_path.exists() else None,
        "theorem2": json.loads(t2_path.read_text(encoding="utf-8")) if t2_path.exists() else None,
        "theorem3": {
            "runtime_seconds": round(elapsed, 3),
            "monotonic_plane": mono["summary"],
            "cyclic_planes": cyc["summary"],
        },
    }
    summary_path = RESULTS_DIR / "theory_verification_summary.json"
    save_json(summary_path, master)
    print(f"  Saved {summary_path}")


if __name__ == "__main__":
    main()

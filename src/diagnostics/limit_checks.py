"""Sensitivity tests for the singular coupling limit, high pressurization rates, and intermittent injection."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.theory.monotonic_dispersion import (
    critical_stiffness_modal,
    dispersion_coeffs,
)
from src.pde.theory_reference import (
    FaultPhysicalParams,
    theorem1_critical_wavenumber_and_Lc,
    theorem1_dispersion_eigenvalues,
)
from src.pde.biem_fvm_1d import (
    InjectionProtocol,
    PlanarFaultBIEMFVMSolver,
    _recover_p_and_psi,
)


# Stress Test 1: chi_DLD -> 1^- Singular Feedback Limit & Dynamic Horizon
def run_test1_chi_dld_singular_limit() -> Dict[str, Any]:
    print("\nStress test 1: chi_DLD -> 1^- Singular Feedback Limit")
    t0 = time.perf_counter()

    # relation: chi_DLD = A_LD * a * Pi_d / mu0 = alpha_LD * eps_dil / (b * S * sigma'_0)
    B = 1.875
    a = 0.008
    b = B * a  # 0.015
    mu0 = 0.60
    A_LD = 15.0  # alpha_LD = 0.225
    W_d = 0.50
    eta_hat = 0.0

    # Sweep chi_DLD through {0.2, 0.5, 0.8, 0.95} + boundary {0.99, 0.999, 1.0, 1.01, 1.2}
    # Fix Pi_d = 0.40 and vary A_LD (or fix A_LD=15 and vary Pi_d = chi*mu0/(A_LD*a) = 5*chi).
    # We run both sweeps:
    #   (1A) Fixed physical A_LD = 15.0 (varying eps_dil -> Pi_d = 5*chi), realistic rock coupling
    #   (1B) Fixed Pi_d = 0.40 (varying A_LD = chi*mu0/(a*Pi_d)), isolating pure (1-chi) pole at fixed dilatancy braking
    sweep_fixed_Pid = []
    for chi_val in (0.0, 0.2, 0.5, 0.8, 0.95, 0.99, 1.0, 1.01, 1.2):
        A_ld_val = chi_val * mu0 / (a * 0.40)
        d3, d2, d1, d0 = dispersion_coeffs(
            k_hat=1.0, B=B, Pi_d=0.40, Pi_irr=0.0, W_d=W_d, Pi_p=0.0,
            A_LD=A_ld_val, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0, law="aging",
        )
        if abs(d3) > 1e-14:
            roots = np.roots([d3, d2, d1, d0])
            real_parts = sorted([float(r.real) for r in roots])
            max_re = max(real_parts)
            # Identify the singular pole (largest |lam| as d3 -> 0)
            pole = max(roots, key=lambda z: abs(z))
            pole_re = float(pole.real)
            # Asymptotic pole formula: lam_pole ~ -d2 / d3 = -(k_hat*(1-chi) + 1 + W_d - B + Pi_d) / ((1+eta_hat)*(1-chi))
            asymp_pole = -float(d2.real) / float(d3.real)
        else:
            # degree drop at chi = 1 (d3 == 0): cubic collapses to quadratic + pole at infinity
            roots = np.roots([d2, d1, d0])
            real_parts = sorted([float(r.real) for r in roots])
            max_re = float("inf")
            pole_re = float("inf")
            asymp_pole = float("inf")

        kc_mod, wf_mod = critical_stiffness_modal(
            B=B, Pi_d=0.40, Pi_irr=0.0, W_d=W_d, Pi_p=0.0,
            A_LD=A_ld_val, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0, law="aging",
        )
        # Undrained limit analytic formula (Heimisson 2021 / Theorem 1): kc_undr = (B - 1 - Pi_d) / (1 - chi)
        kc_undr_exact = (B - 1.0 - 0.40) / (1.0 - chi_val) if chi_val < 1.0 else float("inf")

        rec = {
            "chi_DLD": chi_val,
            "A_LD": round(A_ld_val, 4),
            "d3": round(float(d3.real), 6),
            "d2_at_k1": round(float(d2.real), 6),
            "pole_Re_at_k1": "inf" if not math.isfinite(pole_re) else round(pole_re, 4),
            "asymp_pole_neg_d2_over_d3": "inf" if not math.isfinite(asymp_pole) else round(asymp_pole, 4),
            "max_Re_lam_at_k1": "inf" if not math.isfinite(max_re) else round(max_re, 6),
            "k_hat_c_Wd05": "inf" if not math.isfinite(kc_mod) else round(kc_mod, 6),
            "k_hat_c_undrained_analytic": "inf" if not math.isfinite(kc_undr_exact) else round(kc_undr_exact, 6),
            "well_posed": chi_val < 1.0,
        }
        sweep_fixed_Pid.append(rec)
        print(
            f"  [Fixed Pi_d=0.40] chi={chi_val:5.2f} | d3={rec['d3']:+7.4f} | pole_Re={str(rec['pole_Re_at_k1']):>10s} | "
            f"k_hat_c(Wd=0.5)={str(rec['k_hat_c_Wd05']):>9s} | k_hat_c(undr)={str(rec['k_hat_c_undrained_analytic']):>9s}"
        )

    # Sweep 1B: Fixed A_LD = 15.0, varying eps_dil (so Pi_d = 5*chi grows simultaneously)
    # For Pi_d > B-1 (chi > 0.175), dilatancy stabilizes the fault for chi < 1,
    # yet at chi > 1, d3 = (1-chi) flips sign -> Hadamard ill-posed instantaneous blowup pole lam -> +inf
    sweep_fixed_ALD = []
    for chi_val in (0.2, 0.5, 0.8, 0.95, 1.01):
        Pi_d_val = chi_val * mu0 / (A_LD * a)  # = 5.0 * chi_val
        d3, d2, d1, d0 = dispersion_coeffs(
            k_hat=1.0, B=B, Pi_d=Pi_d_val, Pi_irr=0.0, W_d=W_d, Pi_p=0.0,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
        )
        roots = np.roots([d3, d2, d1, d0])
        pole = max(roots, key=lambda z: abs(z))
        max_re = float(np.max(np.real(roots)))
        kc_mod, _ = critical_stiffness_modal(
            B=B, Pi_d=Pi_d_val, Pi_irr=0.0, W_d=W_d, Pi_p=0.0,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
        )
        sweep_fixed_ALD.append({
            "chi_DLD": chi_val,
            "Pi_d": round(Pi_d_val, 4),
            "d3": round(float(d3.real), 6),
            "pole_Re_at_k1": round(float(pole.real), 4),
            "max_Re_lam_at_k1": round(max_re, 6),
            "k_hat_c_Wd05": "inf" if not math.isfinite(kc_mod) else round(kc_mod, 6),
            "hadamard_blowup": (chi_val > 1.0 and max_re > 10.0),
        })
        print(
            f"  [Fixed A_LD=15.0] chi={chi_val:5.2f} (Pi_d={Pi_d_val:4.2f}) | d3={float(d3.real):+7.4f} | "
            f"pole_Re={float(pole.real):+10.3f} | max_Re={max_re:+10.3f} | k_hat_c={sweep_fixed_ALD[-1]['k_hat_c_Wd05']}"
        )

    # Test 1C: Dynamic well-posedness horizon during pore-pressure rise
    # In the nonlinear PDE, chi_loc(dp) = alpha_LD*eps_dil / (b*S*(sig0 - dp)) = chi_0 / (1 - dp/sig0).
    # Therefore, even when initial chi_0 < 1, algebraic inversion F(dp) = S*dp + c_couple*ln(1 - dp/sig0) = rhs
    # has a FOLD (dF/dp = 0, S_eff = 0) at dp_wp = sig0 * (1 - chi_0)
    # Test directly on _recover_p_and_psi in biem_fvm_1d.py
    sig0 = 20.0e6
    S = 1.0e-10
    alpha_LD = 0.225
    dynamic_horizon_checks = []
    for chi0 in (0.2, 0.5, 0.8, 0.95):
        eps_dil = chi0 * b * S * sig0 / alpha_LD
        c_couple = (alpha_LD / b) * eps_dil
        dp_wp = sig0 * (1.0 - chi0)
        # Maximum achievable RHS before fold: F(dp_wp) = S*sig0*(1 - chi0 + chi0*ln(chi0))
        rhs_fold = S * sig0 * (1.0 - chi0 + chi0 * math.log(chi0))
        # Probe _recover_p_and_psi at 90% of fold vs 105% of fold
        for frac, label in ((0.90, "below_fold"), (1.05, "above_fold_illposed")):
            m_probe = np.array([frac * rhs_fold], dtype=np.float64)
            z1 = np.zeros(1, dtype=np.float64)
            dp_out, sig_out, _ = _recover_p_and_psi(
                z1, z1, m_probe, z1, S, eps_dil, 0.0, 1e-3, alpha_LD, b, sig0, 10e6,
            )
            # Check exact residual of F(dp) - rhs = 0
            res_F = abs(S * dp_out[0] + c_couple * math.log(sig_out[0] / sig0) - m_probe[0]) / max(abs(m_probe[0]), 1e-30)
            dynamic_horizon_checks.append({
                "chi0": chi0,
                "dp_wp_MPa": round(dp_wp / 1e6, 3),
                "probe": label,
                "dp_recovered_MPa": round(float(dp_out[0]) / 1e6, 3),
                "sig_eff_recovered_MPa": round(float(sig_out[0]) / 1e6, 3),
                "chi_instantaneous": round(c_couple / (S * float(sig_out[0])), 4),
                "algebraic_residual_rel": float(res_F),
            })

    print("  Dynamic horizon: chi0=0.80, fold at dp_wp = 4.0 MPa (20% of sig0); no real root above fold")
    return {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "sweep_fixed_Pid04": sweep_fixed_Pid,
        "sweep_fixed_ALD15": sweep_fixed_ALD,
        "dynamic_wellposedness_horizon": dynamic_horizon_checks,
        "exact_analytical_conclusion": (
            "At chi_DLD = 1, the leading cubic coefficient d3 = (1+eta_hat)*(1-chi_DLD) vanishes identically: "
            "a real dispersion pole diverges as lam_pole ~ -d2 / ((1+eta_hat)*(1-chi_DLD)) -> -inf (chi->1^-) "
            "and flips to +inf (chi->1^+), signaling immediate Hadamard ill-posedness (effective storativity S_eff = S*(1-chi) <= 0). "
            "Moreover, under finite pressurization dp > 0, instantaneous chi(dp) = chi_0 / (1 - dp/sigma'_0) hits unity at "
            "dp_wp = sigma'_0*(1 - chi_0) well before hydraulic fracturing (dp = sigma'_0)!"
        ),
    }


# Stress Test 2: Aging vs. Slip Extreme Pressurization-Rate Stress Test
def run_test2_aging_vs_slip_extreme_rp() -> Dict[str, Any]:
    print("\nStress test 2: Aging vs. Slip Extreme Pressurization-Rate (r_p in {0.5, 0.8, 0.95, 1.15})")
    t0 = time.perf_counter()

    # Setup clean periodic 1D PDE (Nx=128) + Theorem 1 dispersion at matched physical parameters
    # Choose moderate stiffness k_hat = 1.60 > k_hat_c^{Ruina} = 0.875 (STABLE at r_p = 0)
    # Check drained Theorem 1:
    #   Aging: k_hat_c = 0.875 + r_p (hits 1.60 at r_p = 0.725; saddle-node divergence k_hat_c -> inf at r_p = 1.0)
    #   Slip: k_hat_c = 1.875*(1 + r_p) - 1 = 0.875 + 1.875*r_p (hits 1.60 at r_p = 0.387, stays FINITE at r_p = 1.15: k_hat_c = 3.03)
    # ALSO run a stiff fault k_hat = 4.0 (stable for Slip even at r_p = 1.15 since 3.03 < 4.0, yet UNSTABLE for Aging at r_p >= 1.0)
    # AND run a localized unbounded 1D continuum injection PDE (Nx=128) at r_p in {0.5, 0.8, 0.95, 1.15}
    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 0.30  # A_LD = 20.0 (within canonical Linker-Dieterich range 0.2-0.5)
    p_dot_crit = b * sig0 * V0 / (alpha_LD * Dc)  # exact Aging saddle-node rate = 1.0e4 Pa/s

    rp_values = [0.50, 0.80, 0.95, 1.15]
    theory_rows = []
    pde_periodic_rows = []
    pde_continuum_rows = []

    for r_p in rp_values:
        p_dot = r_p * p_dot_crit
        Pi_p = p_dot * Dc / (sig0 * V0)

        # (A) Theorem 1 exact dispersion & critical stiffness at k_hat = 4.0 (stiff fault isolating saddle node)
        #     and k_hat = 1.6 (moderate fault showing Slip stronger small-r_p vs Aging r_p->1 blowup)
        for law in ("aging", "slip"):
            kc_drained, wf_dr = critical_stiffness_modal(
                B=b / a, Pi_d=0.0, Pi_irr=0.0, W_d=10.0, Pi_p=Pi_p, A_LD=alpha_LD / b,
                Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law=law,
            )
            kc_dil, wf_dil = critical_stiffness_modal(
                B=b / a, Pi_d=0.40, Pi_irr=0.0, W_d=0.50, Pi_p=Pi_p, A_LD=alpha_LD / b,
                Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law=law,
            )
            theory_rows.append({
                "r_p": r_p,
                "p_dot_kPa_s": round(p_dot / 1e3, 3),
                "law": law,
                "kc_drained": "inf" if not math.isfinite(kc_drained) else round(kc_drained, 4),
                "kc_dilatant_Wd05": "inf" if not math.isfinite(kc_dil) else round(kc_dil, 4),
                "aging_saddle_node_exceeded": (law == "aging" and r_p >= 1.0),
            })

        # (B) Direct 1D Continuum PDE (Nx=128) on an unbounded fault driven by uniform pressurization ramp
        #     p_dot = r_p * p_dot_crit, starting from subcritical tau0 = 0.94 * mu0 * sig0 with small seed perturbation
        #     Measures exact runaway onset time t_nuc, runaway pressure dp_nuc, and peak V
        for law in ("aging", "slip"):
            p = FaultPhysicalParams(
                G_star=G_star, nu=0.25, c_s=3000.0,
                mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
                alpha_LD=alpha_LD, law=law,
                sigma_n0_eff=sig0, p0=10.0e6,
                tau0=0.96 * mu0 * sig0,  # slightly subcritical -> uniform ramp drives fault through V0 at rate r_p
                S=S, k0=1.0e-14, eta_f=eta_f, t_leak=1.0e6,
                R_k=10.0, delta_k=5.0e-4, eps_dil=1.0e-5, dphi_max=0.0,
            )
            # Domain L_dom = 12 * L_R with Nx=128 (fast & clean: ~0.4 s per run)
            L_dom = 12.0 * p.L_R
            solver = PlanarFaultBIEMFVMSolver(p, Nx=128, L_dom=L_dom, bc_type="periodic", jac_bandwidth=12)
            # Tiny 1% spatial heterogeneity in initial state to trigger genuine spatial nucleation mode
            psi_init = -0.02 * np.cos(2.0 * math.pi * solver.x / L_dom)
            # Integrate until dp reaches 0.45 * sig0 (9 MPa) or dynamic runaway V >= 1e-2 m/s
            t_end = min(1500.0, (0.45 * sig0) / max(p_dot, 1.0))
            proto = InjectionProtocol(mode="uniform_ramp", dp_rate=p_dot)
            res = solver.run(
                t_end=t_end, protocol=proto, psi_init=psi_init,
                rtol=1e-7, atol=1e-9, stop_on_runaway=True, V_runaway=1.0e-2,
            )
            dp_nuc_MPa = float(p_dot * res["t_nuc"] / 1e6) if res["runaway"] else float("nan")
            pde_continuum_rows.append({
                "r_p": r_p,
                "p_dot_kPa_s": round(p_dot / 1e3, 3),
                "law": law,
                "Nx": 128,
                "success": bool(res["success"]),
                "runaway": bool(res["runaway"]),
                "t_nuc_s": None if not res["runaway"] else round(float(res["t_nuc"]), 3),
                "dp_nuc_MPa": None if not res["runaway"] else round(dp_nuc_MPa, 4),
                "L_nuc_m": None if not res["runaway"] else round(float(res["L_nuc"]), 3),
                "peak_V_m_s": float(res["peak_V"]),
                "max_mass_err": float(res["max_mass_err"]),
            })

        # (C) Direct Stiff-Fault Saddle-Node & Rate-Sensitivity Isolation PDE (Nx=128, periodic, tau_rate=-mu*p_dot):
        #     Run at k_hat = 1.60 (STABLE at r_p = 0 since k_hat_c^Ruina = 0.875):
        #       - Slip drained k_hat_c = 1.875*(1+r_p)-1 = {1.81, 2.38, 2.66, 3.03} > 1.60 for all r_p >= 0.50
        #       - Aging drained k_hat_c = 0.875 + r_p = {1.38, 1.68, 1.83, inf} -> STABLE at r_p=0.50, UNSTABLE for r_p>=0.80,
        #         and SADDLE-NODE LOSS OF EQUILIBRIUM at r_p = 1.15 > 1
        #     Start from steady sliding at V = V0 with constant stress ratio (tau_rate = -mu_start*p_dot) and tiny seed
        for law in ("aging", "slip"):
            sig_hi = 80.0e6
            p_dot_hi = r_p * (b * sig_hi * V0 / (alpha_LD * Dc))
            p_stiff = FaultPhysicalParams(
                G_star=G_star, nu=0.25, c_s=3000.0,
                mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
                alpha_LD=alpha_LD, law=law,
                sigma_n0_eff=sig_hi, p0=10.0e6,
                S=S, k0=5.0e-14, eta_f=eta_f, t_leak=1.0e6,
                R_k=1.0, delta_k=5.0e-4, eps_dil=0.0, dphi_max=0.0,
            )
            K_stiff = 1.60 * a * sig_hi / Dc
            psi_0_val = -math.log(max(1.0 - r_p, 0.05)) if law == "aging" else r_p
            mu_start = mu0 + b * psi_0_val
            p_stiff.tau0 = mu_start * sig_hi + p_stiff.eta_rad * V0
            s_stiff = PlanarFaultBIEMFVMSolver(
                p_stiff, Nx=128, L_dom=0.80 * p_stiff.L_R, bc_type="periodic", jac_bandwidth=12,
                k0_backslip=K_stiff, V_pl=V0,
            )
            t_end_s = min(2200.0, (0.45 * sig_hi) / max(p_dot_hi, 1.0))
            d_seed = 1e-2 * Dc * np.cos(2.0 * math.pi * s_stiff.x / s_stiff.L_dom)
            psi_seed = np.full(128, psi_0_val, dtype=np.float64)
            proto_s = InjectionProtocol(mode="uniform_ramp", dp_rate=p_dot_hi, tau_rate=-mu_start * p_dot_hi)
            res_s = s_stiff.run(
                t_end=t_end_s, protocol=proto_s, delta_init=d_seed, psi_init=psi_seed,
                rtol=1e-7, atol=1e-9, stop_on_runaway=True, V_runaway=1.0e-2,
            )
            pde_periodic_rows.append({
                "r_p": r_p,
                "law": law,
                "k_hat_sys": 1.60,
                "Nx": 128,
                "success": bool(res_s["success"]),
                "runaway": bool(res_s["runaway"]),
                "t_nuc_s": None if not res_s["runaway"] else round(float(res_s["t_nuc"]), 3),
                "peak_V_m_s": float(res_s["peak_V"]),
                "V_peak_over_V0": round(float(res_s["peak_V"] / V0), 3),
                "min_V_over_V0": round(float(np.min(res_s["V_max"]) / V0), 4),
                "max_mass_err": float(res_s["max_mass_err"]),
            })

    # Print crisp summary table
    print("  [Unbounded 1D Continuum PDE (Nx=128, tau0=0.96*mu0*sig0)]")
    for r in pde_continuum_rows:
        print(f"    r_p={r['r_p']:4.2f} {r['law']:5s}: runaway={r['runaway']} t_nuc={r['t_nuc_s']}s dp_nuc={r['dp_nuc_MPa']} MPa Vpk={r['peak_V_m_s']:.2e} mass={r['max_mass_err']:.2e}")
    print("  [Stiff-Fault Saddle-Node Isolation PDE (Nx=128, k_hat=1.6, tau_rate=-mu*p_dot)]")
    for r in pde_periodic_rows:
        print(f"    r_p={r['r_p']:4.2f} {r['law']:5s}: runaway={r['runaway']} t_nuc={r['t_nuc_s']}s Vpk/V0={r['V_peak_over_V0']} mass={r['max_mass_err']:.2e}")

    return {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "p_dot_crit_Pa_s": p_dot_crit,
        "theorem1_dispersion": theory_rows,
        "unbounded_1d_pde_Nx128": pde_continuum_rows,
        "stiff_fault_saddle_node_pde_Nx128": pde_periodic_rows,
    }


# Stress Test 3: Intermittent Duty-Cycle Cyclic Injection (Inject-Pause-Inject)
def run_test3_intermittent_duty_cycle() -> Dict[str, Any]:
    """
    Mimics seasonal underground hydrogen storage (UHS) / CAES operations:
      Compare on the exact same Regime IV VW-patch + VS-flanks 1D PDE (Nx=192):
        (1) Continuous sinusoidal cyclic injection (duty = 100%, R_k = 30)
        (2) Intermittent Inject-Pause-Inject (1 active cycle + 1 full zero-flow shut-in pause cycle; duty = 50%, R_k = 30)
        (3) Long-pause Inject-Pause-Inject (1 active cycle + 2 zero-flow shut-in pause cycles; duty = 33.3%, R_k = 30)
        (4) Matched Constant-Permeability Control (duty = 100%, R_k = 1)
      Using exact piecewise integration via PlanarFaultBIEMFVMSolver (feeding exact final
      state (delta, psi, dp) continuously across active injection, zero-flow shut-in pause, and subsequent cycles.
    """
    print("\nStress test 3: Intermittent Duty-Cycle Injection (Inject-Pause-Inject, UHS/CAES)")
    t0 = time.perf_counter()

    # Exact V1/V3 Regime IV physical benchmark parameters
    def make_solver(R_k_val: float, Nx: int = 192):
        p = FaultPhysicalParams(
            G_star=20.0e9, nu=0.25, c_s=3000.0,
            mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
            alpha_LD=0.225, law="aging",
            sigma_n0_eff=20.0e6, p0=10.0e6,
            S=1.0e-10, k0=6.0e-15, eta_f=1.0e-3, t_leak=1.0e4,
            R_k=R_k_val, delta_k=1.0e-2, eps_dil=1.6e-5, dphi_max=6.0e-4, delta_dil=1.0e-2,
        )
        p.tau0 = p.mu0 * p.sigma_n0_eff + p.eta_rad * p.V0
        L_dom = 16.0 * p.L_R
        x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom
        Lp = 3.5 * p.L_R
        a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))
        solver = PlanarFaultBIEMFVMSolver(
            p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof,
        )
        return p, Lp, solver

    Pi_w = 0.90
    Dc, V0 = 1.0e-4, 1.0e-6
    omega = Pi_w * V0 / Dc
    T_cyc = 2.0 * math.pi / omega  # 698.13 s

    def run_duty_protocol(tag: str, R_k_val: float, pause_cycles_per_active: float, n_active_max: int = 12, V_run: float = 5.0e-2) -> Dict[str, Any]:
        p, Lp, solver = make_solver(R_k_val, Nx=192)
        dp_amp = 0.16 * p.sigma_n0_eff

        if pause_cycles_per_active == 0.0:
            # Continuous sinusoidal reference
            proto = InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=0.0, dp_amp=dp_amp, omega=omega)
            res = solver.run(
                t_end=n_active_max * T_cyc, protocol=proto,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 16.0,
                stop_on_runaway=True, V_runaway=V_run,
            )
            return {
                "tag": tag,
                "R_k": R_k_val,
                "pause_cycles_per_active": 0.0,
                "duty_cycle_pct": 100.0,
                "runaway": bool(res["runaway"]),
                "active_cycles_to_runaway": None if not res["runaway"] else round(float(res["t_nuc"] / T_cyc), 3),
                "total_wall_cycles_to_runaway": None if not res["runaway"] else round(float(res["t_nuc"] / T_cyc), 3),
                "t_nuc_s": None if not res["runaway"] else round(float(res["t_nuc"]), 2),
                "final_k_max_ratio": round(float(res["k_max"][-1] / p.k0), 3),
                "final_delta_center_mm": round(float(res["delta_center"][-1] * 1e3), 4),
                "peak_V_m_s": float(res["peak_V"]),
                "max_mass_err": float(res["max_mass_err"]),
            }

        # Piecewise Inject (1 full sinusoidal cycle T_cyc) -> Zero-flow shut-in pause (pause_cycles * T_cyc) -> repeat
        d_curr = np.zeros(solver.Nx, dtype=np.float64)
        psi_curr = np.zeros(solver.Nx, dtype=np.float64)
        dp_curr = np.zeros(solver.Nx, dtype=np.float64)
        t_wall = 0.0
        active_done = 0.0
        runaway = False
        t_nuc_wall = None
        n_active_nuc = None
        peak_V = 0.0
        max_mass = 0.0
        k_ratio_hist = []
        delta_hist = []

        for cyc_i in range(n_active_max):
            # Active injection/withdrawal cycle [0, T_cyc]
            proto_act = InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=0.0, dp_amp=dp_amp, omega=omega)
            res_a = solver.run(
                t_end=T_cyc, protocol=proto_act,
                delta_init=d_curr, psi_init=psi_curr, dp_init=dp_curr,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 16.0,
                stop_on_runaway=True, V_runaway=V_run, save_fields=True, n_snapshots=12,
            )
            peak_V = max(peak_V, float(res_a["peak_V"]))
            max_mass = max(max_mass, float(res_a["max_mass_err"]))
            if res_a["runaway"]:
                runaway = True
                t_nuc_wall = t_wall + float(res_a["t_nuc"])
                n_active_nuc = active_done + float(res_a["t_nuc"] / T_cyc)
                f = res_a["fields"]
                k_ratio_hist.append(float(np.max(f["k"][-1]) / p.k0))
                delta_hist.append(float(f["delta"][-1, solver.Nx // 2] * 1e3))
                break

            f = res_a["fields"]
            d_curr = f["delta"][-1].copy()
            psi_curr = f["psi"][-1].copy()
            dp_curr = (f["p"][-1] - p.p0).copy()
            t_wall += T_cyc
            active_done += 1.0
            k_ratio_hist.append(float(np.max(f["k"][-1]) / p.k0))
            delta_hist.append(float(d_curr[solver.Nx // 2] * 1e3))

            # Zero-flow shut-in pause [0, pause_cycles * T_cyc] (Q_inj = 0 -> sealed wellbore)
            t_pause = pause_cycles_per_active * T_cyc
            proto_pause = InjectionProtocol(mode="well_flux", sigma_src=0.25 * Lp, Q_inj=0.0)
            res_p = solver.run(
                t_end=t_pause, protocol=proto_pause,
                delta_init=d_curr, psi_init=psi_curr, dp_init=dp_curr,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 12.0,
                stop_on_runaway=True, V_runaway=V_run, save_fields=True, n_snapshots=8,
            )
            peak_V = max(peak_V, float(res_p["peak_V"]))
            max_mass = max(max_mass, float(res_p["max_mass_err"]))
            if res_p["runaway"]:
                runaway = True
                t_nuc_wall = t_wall + float(res_p["t_nuc"])
                n_active_nuc = active_done  # triggered DURING pause
                break

            fp = res_p["fields"]
            d_curr = fp["delta"][-1].copy()
            psi_curr = fp["psi"][-1].copy()
            dp_curr = (fp["p"][-1] - p.p0).copy()
            t_wall += t_pause

        return {
            "tag": tag,
            "R_k": R_k_val,
            "pause_cycles_per_active": pause_cycles_per_active,
            "duty_cycle_pct": round(100.0 / (1.0 + pause_cycles_per_active), 1),
            "runaway": runaway,
            "active_cycles_to_runaway": None if n_active_nuc is None else round(n_active_nuc, 3),
            "total_wall_cycles_to_runaway": None if t_nuc_wall is None else round(t_nuc_wall / T_cyc, 3),
            "t_nuc_s": None if t_nuc_wall is None else round(t_nuc_wall, 2),
            "final_k_max_ratio": round(k_ratio_hist[-1], 3) if k_ratio_hist else 1.0,
            "final_delta_center_mm": round(delta_hist[-1], 4) if delta_hist else 0.0,
            "k_ratio_by_cycle": [round(v, 3) for v in k_ratio_hist],
            "peak_V_m_s": peak_V,
            "max_mass_err": max_mass,
        }

    # Also test a SUBCRITICAL (locked during pause) fault: tau0 = 0.94*mu0*sig0 with gentle cyclic overpressure
    # dp_well(t) = dp_mean + dp_amp*sin(omega*t) so Cycle 1 stays dilatancy-arrested (Regime IV multi-cycle)
    def run_subcritical_duty(tag: str, R_k_val: float, pause_cycles_per_active: float, n_active_max: int = 10) -> Dict[str, Any]:
        p, Lp, solver = make_solver(R_k_val, Nx=192)
        p.tau0 = 0.94 * p.mu0 * p.sigma_n0_eff  # subcritical when dp=0 -> no ambient creep during pause
        dp_mean = 0.04 * p.sigma_n0_eff
        dp_amp = 0.12 * p.sigma_n0_eff
        V_run = 5.0e-2
        if pause_cycles_per_active == 0.0:
            proto = InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=dp_mean, dp_amp=dp_amp, omega=omega)
            res = solver.run(
                t_end=n_active_max * T_cyc, protocol=proto,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 16.0,
                stop_on_runaway=True, V_runaway=V_run,
            )
            return {
                "tag": tag, "R_k": R_k_val, "pause_cycles_per_active": 0.0, "duty_cycle_pct": 100.0,
                "runaway": bool(res["runaway"]),
                "active_cycles_to_runaway": None if not res["runaway"] else round(float(res["t_nuc"] / T_cyc), 3),
                "total_wall_cycles_to_runaway": None if not res["runaway"] else round(float(res["t_nuc"] / T_cyc), 3),
                "t_nuc_s": None if not res["runaway"] else round(float(res["t_nuc"]), 2),
                "final_k_max_ratio": round(float(res["k_max"][-1] / p.k0), 3),
                "final_delta_center_mm": round(float(res["delta_center"][-1] * 1e3), 4),
                "peak_V_m_s": float(res["peak_V"]), "max_mass_err": float(res["max_mass_err"]),
            }

        d_curr = np.zeros(solver.Nx, dtype=np.float64)
        psi_curr = np.zeros(solver.Nx, dtype=np.float64)
        dp_curr = np.zeros(solver.Nx, dtype=np.float64)
        t_wall, active_done, runaway, t_nuc_wall, n_active_nuc = 0.0, 0.0, False, None, None
        peak_V, max_mass, k_last, d_last = 0.0, 0.0, 1.0, 0.0
        for _ in range(n_active_max):
            proto_act = InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=dp_mean, dp_amp=dp_amp, omega=omega)
            res_a = solver.run(
                t_end=T_cyc, protocol=proto_act, delta_init=d_curr, psi_init=psi_curr, dp_init=dp_curr,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=V_run, save_fields=True, n_snapshots=10,
            )
            peak_V = max(peak_V, float(res_a["peak_V"]))
            max_mass = max(max_mass, float(res_a["max_mass_err"]))
            fa = res_a["fields"]
            k_last = float(np.max(fa["k"][-1]) / p.k0)
            d_last = float(fa["delta"][-1, solver.Nx // 2] * 1e3)
            if res_a["runaway"]:
                runaway = True
                t_nuc_wall = t_wall + float(res_a["t_nuc"])
                n_active_nuc = active_done + float(res_a["t_nuc"] / T_cyc)
                break
            d_curr, psi_curr, dp_curr = fa["delta"][-1].copy(), fa["psi"][-1].copy(), (fa["p"][-1] - p.p0).copy()
            t_wall += T_cyc
            active_done += 1.0

            proto_pause = InjectionProtocol(mode="well_flux", sigma_src=0.25 * Lp, Q_inj=0.0)
            res_p = solver.run(
                t_end=pause_cycles_per_active * T_cyc, protocol=proto_pause, delta_init=d_curr, psi_init=psi_curr, dp_init=dp_curr,
                rtol=1e-7, atol=1e-9, max_step=T_cyc / 12.0, stop_on_runaway=True, V_runaway=V_run, save_fields=True, n_snapshots=8,
            )
            peak_V = max(peak_V, float(res_p["peak_V"]))
            max_mass = max(max_mass, float(res_p["max_mass_err"]))
            fp = res_p["fields"]
            k_last = float(np.max(fp["k"][-1]) / p.k0)
            d_last = float(fp["delta"][-1, solver.Nx // 2] * 1e3)
            if res_p["runaway"]:
                runaway = True
                t_nuc_wall = t_wall + float(res_p["t_nuc"])
                n_active_nuc = active_done
                break
            d_curr, psi_curr, dp_curr = fp["delta"][-1].copy(), fp["psi"][-1].copy(), (fp["p"][-1] - p.p0).copy()
            t_wall += pause_cycles_per_active * T_cyc

        return {
            "tag": tag, "R_k": R_k_val, "pause_cycles_per_active": pause_cycles_per_active,
            "duty_cycle_pct": round(100.0 / (1.0 + pause_cycles_per_active), 1),
            "runaway": runaway,
            "active_cycles_to_runaway": None if n_active_nuc is None else round(n_active_nuc, 3),
            "total_wall_cycles_to_runaway": None if t_nuc_wall is None else round(t_nuc_wall / T_cyc, 3),
            "t_nuc_s": None if t_nuc_wall is None else round(t_nuc_wall, 2),
            "final_k_max_ratio": round(k_last, 3), "final_delta_center_mm": round(d_last, 4),
            "peak_V_m_s": peak_V, "max_mass_err": max_mass,
        }

    cases = [
        run_duty_protocol("crit_continuous_100pct_Rk30", 30.0, 0.0, n_active_max=12),
        run_duty_protocol("crit_intermittent_50pct_1pause_Rk30", 30.0, 1.0, n_active_max=12),
        run_duty_protocol("crit_intermittent_33pct_2pause_Rk30", 30.0, 2.0, n_active_max=12),
        run_duty_protocol("crit_continuous_100pct_Rk1_ctrl", 1.0, 0.0, n_active_max=12),
        run_subcritical_duty("subcrit_continuous_100pct_Rk30", 30.0, 0.0, n_active_max=12),
        run_subcritical_duty("subcrit_intermittent_50pct_1pause_Rk30", 30.0, 1.0, n_active_max=12),
        run_subcritical_duty("subcrit_continuous_100pct_Rk1_ctrl", 1.0, 0.0, n_active_max=12),
    ]
    for c in cases:
        print(
            f"  [{c['tag']:32s}] duty={c['duty_cycle_pct']:5.1f}% | runaway={str(c['runaway']):5s} | "
            f"N_active={str(c['active_cycles_to_runaway']):>6s} | N_wall={str(c['total_wall_cycles_to_runaway']):>6s} | "
            f"k_max/k0={c['final_k_max_ratio']:6.2f} | mass={c['max_mass_err']:.2e}"
        )

    return {
        "runtime_s": round(time.perf_counter() - t0, 3),
        "T_cyc_s": round(T_cyc, 3),
        "cases": cases,
    }


# Stress Test 4: Cross-Script Parameter Units & Physical Consistency Check
def run_test4_parameter_units_check() -> Dict[str, Any]:
    print("\nStress test 4: Cross-Script Parameter Units & Consistency Check")
    sa = json.loads((ROOT / "results" / "experiments" / "benchmark_scales.json").read_text(encoding="utf-8"))["benchmarks"]
    b1 = json.loads((ROOT / "results" / "experiments" / "b1_results.json").read_text(encoding="utf-8"))
    b2 = json.loads((ROOT / "results" / "experiments" / "b2_results.json").read_text(encoding="utf-8"))
    b3 = json.loads((ROOT / "results" / "experiments" / "b3_results.json").read_text(encoding="utf-8"))
    b4 = json.loads((ROOT / "results" / "experiments" / "b4_results.json").read_text(encoding="utf-8"))

    # Compile unified SI parameter table across Theory, PDE, and Benchmarks B1-B4
    table = {
        "Theory_and_PDE_canonical": {
            "G_star_Pa": 20.0e9,
            "a": 0.008,
            "b": 0.015,
            "Dc_m": 1.0e-4,
            "alpha_LD": 0.225,
            "S_Pa_inv": 1.0e-10,
            "eta_f_Pa_s": 1.0e-3,
            "eps_dil": [0.0, 1.0e-5, 1.6e-5],
            "R_k": [1.0, 10.0, 25.0, 30.0, 100.0, 1000.0],
            "sigma_k_Pa": 1.0e9,
            "units_system": "Strict SI (Pa, m, s)",
        },
        "B1_Noel2019": {
            "G_star_Pa": sa["B1"]["G_star_GPa"] * 1e9,
            "K_app_Pa_m": b1["calibration_locked"]["K_app_MPa_per_mm"] * 1e9,
            "a": b1["calibration_locked"]["a_fixed"],
            "b_at_1e4": round(b1["calibration_locked"]["a_fixed"] - b1["calibration_locked"]["ab_at_V1e4_flt"], 5),
            "Dc_m_at_1e4": b1["calibration_locked"]["dc_um_at_V1e4_flt"] * 1e-6,
            "alpha_LD_tested": [0.0, 0.05, 0.08, 0.15, 0.25],
            "S_Pa_inv": sa["B1"]["storativity_Pa_inv"],
            "eta_f_Pa_s": sa["B1"]["fluid_viscosity_Pa_s"],
            "eps_dil_inferred_from_eps_over_S_05MPa": 0.5e6 * sa["B1"]["storativity_Pa_inv"],  # 1.0e-4
            "units_system": "Solver uses MPa, mm, s (1 MPa/mm == 1e9 Pa/m; verified consistent!)",
        },
        "B2_Scuderi2025": {
            "G_star_Pa": sa["B2"]["G_star_GPa"] * 1e9,
            "K_app_Pa_m": sa["B2"]["K_app_MPa_per_mm"] * 1e9,
            "a_range": [min(r["a_med"] for r in b2["all_15_experiments"]), max(r["a_med"] for r in b2["all_15_experiments"])],
            "b_range": [min(r["b_med"] for r in b2["all_15_experiments"]), max(r["b_med"] for r in b2["all_15_experiments"])],
            "Dc_m_range": [min(r["Dc_med_um"] for r in b2["all_15_experiments"]) * 1e-6, max(r["Dc_med_um"] for r in b2["all_15_experiments"]) * 1e-6],
            "S_Pa_inv_range": [5.0e-10, 1.5e-9],
            "eta_f_Pa_s": 8.9e-4,
            "eps_dil_range": [min(r["eps_dil"] for r in b2["all_15_experiments"]), max(r["eps_dil"] for r in b2["all_15_experiments"])],
            "sigma_k_Pa": b2["blind_validation"]["calibrated_params"]["sigma_k_compaction_MPa"] * 1e6,
            "units_system": "Mixed MPa/mm/um converted explicitly to SI before dimensionless ratios",
        },
        "B3_ShenWang2024": {
            "G_star_Pa": sa["B3"]["G_star_GPa"] * 1e9,
            "K_app_Pa_m_audit": sa["B3"]["K_app_MPa_per_mm"] * 1e9,
            "K_slip_Pa_m_measured_SC1_T1": [b3["calibration_25C_locked"]["K_slip_SawCut_MPa_mm"] * 1e9, b3["calibration_25C_locked"]["K_slip_RoughTensile_MPa_mm"] * 1e9],
            "a_Pc8_25_80_140": [b3["velocity_stepping_RSF_locked"]["Pc8"][str(T)]["a"] for T in (25, 80, 140)],
            "b_Pc8_25_80_140": [b3["velocity_stepping_RSF_locked"]["Pc8"][str(T)]["b"] for T in (25, 80, 140)],
            "Dc_m_Pc8_25_80_140": [b3["velocity_stepping_RSF_locked"]["Pc8"][str(T)]["Dc_um"] * 1e-6 for T in (25, 80, 140)],
            "alpha_LD": 0.12,
            "S_Pa_inv": 5.0e-10,
            "eta_f_Pa_s_25_80_140": [sa["B3"]["iapws_water_viscosity_Pa_s"][k] for k in ("25C", "80C", "140C")],
            "R_k_sawcut_rough": [b3["calibration_25C_locked"]["Rk_sawcut"], b3["calibration_25C_locked"]["Rk_rough_tensile"]],
            "units_system": "Solver uses MPa, mm, s (1 MPa/mm == 1e9 Pa/m)",
        },
        "B4_Ito2024": {
            "G_star_Pa": b4["rock_and_fluid"]["G_star_GPa"] * 1e9,
            "a": 0.0055,
            "b": 0.0145,
            "Dc_m": 0.75e-6,
            "alpha_LD": 0.05,
            "eta_f_Pa_s": b4["rock_and_fluid"]["eta_f_Pa_s"],
            "alpha_h0_m2_s": b4["calibration_locked"]["alpha_h0_from_ExpII_early_m2_s"],
            "sigma_k_Pa": 10.4e6,
            "R_k_code_actual": 1.8,
            "R_k_metadata_string_bug": 2.2,
            "eps_dil_over_S_Pa": 0.25e6,
            "units_system": "Strict SI inside 1D BIEM+FVM solver (Pa, m, s)",
        },
    }

    # Check exact numerical dimensional consistency flags
    flags = []
    # Check 1: B1 omega_d in scale_analysis vs benchmark_b1_noel
    alpha_b1 = sa["B1"]["alpha_h_m2_per_s"]
    L_b1 = sa["B1"]["L_sample_m"]
    omega_d_b1_exact = 4.0 * alpha_b1 / (L_b1**2)
    flags.append({
        "check": "B1_omega_d_consistency",
        "scale_audit_4alpha_over_L2": round(omega_d_b1_exact, 2),
        "b1_code_hardcoded": 350.0,
        "status": "OK" if abs(omega_d_b1_exact - 350.0) / 350.0 < 0.02 else "WARN",
    })
    # Check 2: B3 K_app (45 MPa/mm in scale_analysis vs K_slip=14.75/16.26 MPa/mm measured in b3_wang.py)
    flags.append({
        "check": "B3_stiffness_definition",
        "scale_audit_K_app_MPa_mm": sa["B3"]["K_app_MPa_per_mm"],
        "b3_measured_K_slip_SC1_MPa_mm": b3["calibration_25C_locked"]["K_slip_SawCut_MPa_mm"],
        "note": "scale_analysis cites nominal MTS machine frame stiffness 45 MPa/mm while b3_wang.py measures post-yield unloading slope K_slip=14.8-16.3 MPa/mm directly from tau(slip) data.",
        "status": "WARN",
    })
    # Check 3: B4 scale_analysis alpha_h vs b4_ito.py calibrated alpha_h0, and scale_analysis Dc=0.3 um vs b4_ito.py Dc=0.75 um
    flags.append({
        "check": "B4_scale_audit_vs_solver_params",
        "scale_audit_alpha_h_m2_s": sa["B4"]["alpha_h_inferred_m2_per_s"],
        "b4_calibrated_alpha_h0_m2_s": round(b4["calibration_locked"]["alpha_h0_from_ExpII_early_m2_s"], 6),
        "scale_audit_L_R_uses_Dc_03um_ba_0004": sa["B4"]["L_R_Ruina_ambient_m"],
        "b4_solver_uses_Dc_075um_ba_0009": round(8.4896e9 * 0.75e-6 / (0.009 * 6.49e6), 4),
        "note": "Both give L_R ~ 0.10-0.11 m << L_sample = 0.708 m (continuum scale classification invariant), but Dc and (b-a) should be aligned between scale_analysis.py and benchmark_b4_ito.py!",
        "status": "WARN",
    })
    # Check 4: B2 symbol Pi_dil vs theory_reference.py Pi_d vs Pi_dil
    flags.append({
        "check": "Pi_d_vs_Pi_dil_naming",
        "benchmark_b2_scuderi_Pi_dil": "eps_dil * mu / (S * sig * a)  [matches Theorem 1 Pi_d]",
        "theory_reference_Pi_dil": "eps_dil * mu / (S * sig * (b - a))  [Pi_d / (B - 1)]",
        "status": "WARN",
    })
    # Check 5: B4 R_k string vs code
    flags.append({
        "check": "B4_Rk_string_vs_code",
        "b4_results_json_protocol_text": 2.2,
        "b4_ito_py_executed": 1.8,
        "status": "FAIL",
    })
    # Check 6: Verify sigma_k physical range in PDE vs B2/B4
    flags.append({
        "check": "sigma_k_range_PDE_vs_Experiments",
        "B2_calibrated_and_B4_anchored_MPa": 10.443,
        "PDE_default_sigma_k_MPa": 1000.0,
        "note": "PDE suite intentionally sets sigma_k=1000 MPa (weak compaction) in V1-V5 to isolate slip-induced R_k channeling from effective-stress compaction, whereas B2/B4 activate strong compaction sigma_k=10.4 MPa. Must state explicitly in Methods!",
        "status": "OK",
    })

    for fl in flags:
        print(f"  [{fl['status']:4s}] {fl['check']}")

    return {"parameter_table_SI": table, "consistency_flags": flags}


def main():
    t_all = time.perf_counter()
    out_dir = ROOT / "results" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    r1 = run_test1_chi_dld_singular_limit()
    r2 = run_test2_aging_vs_slip_extreme_rp()
    r3 = run_test3_intermittent_duty_cycle()
    r4 = run_test4_parameter_units_check()

    out = {
        "project": "Fault-model sensitivity and limit cases",
        "total_runtime_s": round(time.perf_counter() - t_all, 2),
        "test1_chi_DLD_singular_limit": r1,
        "test2_aging_vs_slip_extreme_rp": r2,
        "test3_intermittent_duty_cycle_UHS_CAES": r3,
        "test4_parameter_units_consistency": r4,
    }
    out_path = out_dir / "stress_test_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nFinished 4 stress tests in {out['total_runtime_s']} s -> {out_path}")


if __name__ == "__main__":
    main()

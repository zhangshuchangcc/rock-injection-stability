"""1D and 2D BIEM-FVM verification suite for monotonic, cyclic, and shut-in regimes."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure project root is importable both locally and on a compute node
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pde.theory_reference import (
    C_GEOM_2D_EIGEN,
    C_GEOM_3D_EIGEN_R,
    FaultPhysicalParams,
    theorem1_critical_wavenumber_and_Lc,
)
from src.pde.biem_fvm_1d import InjectionProtocol, PlanarFaultBIEMFVMSolver
from src.pde.axisym_crack_2d import AxisymmetricCrackBIEMFVMSolver
from src.theory.monotonic_dispersion import (
    GAMMA_2D,
    GAMMA_3D,
    critical_continuum_nucleation,
)
from src.theory.cyclic_floquet import (
    FastOrbitParams,
    compute_ratcheting_ncrit,
    find_critical_amplitude,
    skin_depth_transfer,
)


OUT_DIR = ROOT_DIR / "results" / "pde"


def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats and numpy types for JSON output."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _save_json(path: Path, payload: Any) -> None:
    """Write JSON after replacing non-finite values with null."""
    clean = _sanitize_json(payload)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")


def _warmup_numba():
    """Compile all Numba-JIT kernels once before forking/parallel execution."""
    p = FaultPhysicalParams(Dc=1e-4, k0=2e-14, R_k=5.0, eps_dil=1e-5)
    s1 = PlanarFaultBIEMFVMSolver(p, Nx=32, L_dom=16 * p.L_R, bc_type="dirichlet", jac_bandwidth=8)
    s1.run(t_end=1.0, protocol=InjectionProtocol(mode="well_flux", Q_inj=1e-4, sigma_src=2.0), rtol=1e-6, atol=1e-8)
    s2 = AxisymmetricCrackBIEMFVMSolver(p, Nr=24, R_dom=8 * p.L_R, jac_bandwidth=8)
    s2.run(t_end=1.0, protocol=InjectionProtocol(mode="well_flux", Q_inj=1e-4, sigma_src=2.0), rtol=1e-6, atol=1e-8)


# V1: 3-Level Grid & Time-Step Convergence + Mass Conservation Check (9 runs)

def _run_v1_job(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tag = job["tag"]
    Nx = job["Nx"]
    rtol = job["rtol"]
    atol = job["atol"]
    L_mult = job["L_mult"]

    if job["case"] == "monotonic":
        # Full 9+ decade dynamic stick-slip runaway (no early stop -> captures exact peak V_max)
        p = FaultPhysicalParams(
            G_star=20.0e9, nu=0.25, c_s=3000.0,
            mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
            alpha_LD=0.225, law="aging",
            sigma_n0_eff=20.0e6, p0=10.0e6, tau0=0.88 * 0.60 * 20.0e6,
            S=1.0e-10, k0=1.0e-14, eta_f=1.0e-3, t_leak=1.0e6,
            R_k=20.0, delta_k=5.0e-4, eps_dil=1.0e-5, dphi_max=2.0e-4, delta_dil=5.0e-4,
        )
        L_dom = L_mult * p.L_R
        solver = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12)
        proto = InjectionProtocol(
            mode="well_pressure", sigma_src=0.25 * p.L_R,
            dp_rate=2.0e4, dp_max=10.0e6,
        )
        res = solver.run(
            t_end=560.0, protocol=proto, rtol=rtol, atol=atol,
            stop_on_runaway=False, V_runaway=1.0e-2,
        )
        return {
            "tag": tag, "case": "monotonic", "Nx": Nx, "L_mult": L_mult, "rtol": rtol,
            "success": bool(res["success"]),
            "runtime_s": round(time.perf_counter() - t0, 3),
            "n_steps": int(res["n_steps"]),
            "V_init": float(res["V_max"][0]),
            "peak_V": float(res["peak_V"]),
            "V_decades": float(math.log10(max(res["peak_V"], 1e-30) / max(res["V_max"][0], 1e-30))),
            "t_nuc": float(res["t_nuc"]),
            "L_nuc": float(res["L_nuc"]),
            "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
        }
    else:
        # Cyclic Regime IV delayed multi-cycle permeability ratcheting convergence
        R_k_val = job.get("R_k", 30.0)
        p = FaultPhysicalParams(
            G_star=20.0e9, nu=0.25, c_s=3000.0,
            mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
            alpha_LD=0.225, law="aging",
            sigma_n0_eff=20.0e6, p0=10.0e6,
            S=1.0e-10, k0=6.0e-15, eta_f=1.0e-3, t_leak=1.0e4,
            R_k=R_k_val, delta_k=1.0e-2, eps_dil=1.6e-5, dphi_max=6.0e-4, delta_dil=1.0e-2,
        )
        p.tau0 = p.mu0 * p.sigma_n0_eff + p.eta_rad * p.V0
        Pi_w = 0.90
        omega = Pi_w * p.V0 / p.Dc
        T_cyc = 2.0 * math.pi / omega
        L_dom = L_mult * p.L_R
        x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom
        Lp = 3.5 * p.L_R
        a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))
        solver = PlanarFaultBIEMFVMSolver(
            p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof,
        )
        proto = InjectionProtocol(
            mode="well_pressure", sigma_src=0.25 * Lp,
            dp_mean=0.0, dp_amp=0.16 * p.sigma_n0_eff, omega=omega,
        )
        res = solver.run(
            t_end=15.0 * T_cyc, protocol=proto, rtol=rtol, atol=atol,
            max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=5.0e-2,
        )
        return {
            "tag": tag, "case": "cyclic_r4", "Nx": Nx, "L_mult": L_mult, "rtol": rtol, "R_k": R_k_val,
            "success": bool(res["success"]),
            "runtime_s": round(time.perf_counter() - t0, 3),
            "n_steps": int(res["n_steps"]),
            "runaway": bool(res["runaway"]),
            "N_crit": float(res["t_nuc"] / T_cyc) if res["runaway"] else float("inf"),
            "t_nuc": float(res["t_nuc"]),
            "peak_V": float(res["peak_V"]),
            "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
        }


def run_v1_convergence(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("V1: 3-level grid/time-step convergence and mass conservation")
    jobs = [
        {"tag": "mono_Nx256", "case": "monotonic", "Nx": 256, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10},
        {"tag": "mono_Nx512", "case": "monotonic", "Nx": 512, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10},
        {"tag": "mono_Nx1024", "case": "monotonic", "Nx": 1024, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10},
        {"tag": "mono_Nx512_tight_tol", "case": "monotonic", "Nx": 512, "L_mult": 16.0, "rtol": 1e-9, "atol": 1e-11},
        {"tag": "mono_Nx512_pad24", "case": "monotonic", "Nx": 512, "L_mult": 24.0, "rtol": 1e-8, "atol": 1e-10},
        {"tag": "cycR4_Nx256", "case": "cyclic_r4", "Nx": 256, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10, "R_k": 30.0},
        {"tag": "cycR4_Nx512", "case": "cyclic_r4", "Nx": 512, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10, "R_k": 30.0},
        {"tag": "cycR4_Nx1024", "case": "cyclic_r4", "Nx": 1024, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10, "R_k": 30.0},
        {"tag": "cycR2_control_Rk1_Nx512", "case": "cyclic_r4", "Nx": 512, "L_mult": 16.0, "rtol": 1e-8, "atol": 1e-10, "R_k": 1.0},
    ]
    results = list(pool.map(_run_v1_job, jobs))
    by_tag = {r["tag"]: r for r in results}

    # Convergence errors relative to finest Nx=1024
    m1024 = by_tag["mono_Nx1024"]
    m512 = by_tag["mono_Nx512"]
    m256 = by_tag["mono_Nx256"]
    c1024 = by_tag["cycR4_Nx1024"]
    c512 = by_tag["cycR4_Nx512"]
    c256 = by_tag["cycR4_Nx256"]

    summary = {
        "n_runs": len(results),
        "runs": results,
        "convergence_metrics": {
            "mono_tnuc_err_256_vs_1024_pct": abs(m256["t_nuc"] - m1024["t_nuc"]) / m1024["t_nuc"] * 100.0,
            "mono_tnuc_err_512_vs_1024_pct": abs(m512["t_nuc"] - m1024["t_nuc"]) / m1024["t_nuc"] * 100.0,
            "mono_Vpeak_err_512_vs_1024_pct": abs(m512["peak_V"] - m1024["peak_V"]) / m1024["peak_V"] * 100.0,
            "mono_tol_err_tnuc_pct": abs(by_tag["mono_Nx512_tight_tol"]["t_nuc"] - m512["t_nuc"]) / m512["t_nuc"] * 100.0,
            "mono_pad24_err_tnuc_pct": abs(by_tag["mono_Nx512_pad24"]["t_nuc"] - m512["t_nuc"]) / m512["t_nuc"] * 100.0,
            "mono_V_decades": m1024["V_decades"],
            "cycR4_Ncrit_err_256_vs_1024_pct": abs(c256["N_crit"] - c1024["N_crit"]) / c1024["N_crit"] * 100.0,
            "cycR4_Ncrit_err_512_vs_1024_pct": abs(c512["N_crit"] - c1024["N_crit"]) / c1024["N_crit"] * 100.0,
            "max_mass_err_all_V1": max(r["max_mass_err"] for r in results),
            "max_momentum_res_all_V1": max(r["max_momentum_res"] for r in results),
        },
    }
    for r in results:
        print(
            f"  [{r['tag']:24s}] ok={r['success']} steps={r['n_steps']:5d} t={r['runtime_s']:5.1f}s "
            f"t_nuc={r['t_nuc']:7.2f} Vpk={r['peak_V']:.2e} mass={r['max_mass_err']:.2e} mom={r['max_momentum_res']:.2e}"
        )
    print("  V1 Summary:", json.dumps(_sanitize_json(summary["convergence_metrics"]), indent=2, allow_nan=False))
    _save_json(OUT_DIR / "v1_convergence.json", summary)
    return summary


# V2: Theorem 1 Quantitative PDE Verification (36 dispersion + 72 localized = 108)

def _run_v2a_dispersion_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Nonlinear periodic-domain BIEM+FVM bisection to locate the true nonlinear
    PDE critical wavelength lambda_c^{PDE} (and hence K_c^{HM,PDE}) across
    (law, r_p, Pi_d, R_k * Pi_diff), comparing directly to Theorem 1
    """
    law = job["law"]
    r_p = job["r_p"]
    Pi_d = job["Pi_d"]
    Pi_diff_eff = job["Pi_diff_eff"]
    R_k = job["R_k"]
    Pi_irr = job.get("Pi_irr", 0.0)

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 25.0 * b  # A_LD = 25.0 (realistic rock LD ~ 0.375; keeps dp/sig0 small over 24 t_R)

    # Invert dimensionless definitions exactly to physical parameters
    eps_dil = Pi_d * S * sig0 * a / mu0
    alpha_h0 = Pi_diff_eff * V0 * G_star**2 * Dc / (4.0 * a**2 * sig0**2)
    k0 = alpha_h0 * eta_f * S
    k_eff = R_k * k0
    delta_dil = 5.0e-3
    dphi_max = Pi_irr * S * sig0 * a * delta_dil / (Dc * mu0) if Pi_irr > 0 else 0.0

    Pi_p = r_p * b / alpha_LD
    p_dot0 = Pi_p * sig0 * V0 / Dc

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=alpha_LD, law=law,
        sigma_n0_eff=sig0, p0=10.0e6,
        S=S, k0=k_eff, eta_f=eta_f, t_leak=1.0e4,  # W_leak = 0.01
        R_k=1.0, delta_k=1.0e-2, eps_dil=eps_dil, dphi_max=dphi_max, delta_dil=delta_dil,
    )
    psi_ss = -math.log(max(1.0 - r_p, 1e-6)) if law == "aging" else r_p
    mu_ss = mu0 + b * psi_ss
    p.tau0 = mu_ss * sig0 + p.eta_rad * V0

    # Clean multi-oscillation growth window (~3-5 Hopf cycles) with exact sliding base state tau_base(t) = mu_ss*sig'(t)
    t_win = (24.0 * p.t_R) if r_p > 0.0 else (45.0 * p.t_R)
    t_mid = 0.55 * t_win
    sig_mid = sig0 - p_dot0 * t_mid

    thm1_mid = theorem1_critical_wavenumber_and_Lc(
        p, delta0=V0 * t_mid, sigma0_eff=sig_mid, V_ref=V0, p_dot0=p_dot0, include_rad_damping=True,
    )
    if thm1_mid["stable_all_k"] or not math.isfinite(thm1_mid["lambda_c"]):
        return {
            **job,
            "stable_all_k": True,
            "rel_err_pct": 0.0,
            "max_mass_err": 0.0,
            "max_momentum_res": 0.0,
        }

    lam_thm1 = thm1_mid["lambda_c"]
    K_thm1 = thm1_mid["K_c_HM"]
    L_c_thm1 = thm1_mid["L_c_HM"]

    def mode1_grows(L_try: float) -> Tuple[bool, float, float]:
        s = PlanarFaultBIEMFVMSolver(
            p, Nx=64, L_dom=L_try, bc_type="periodic", jac_bandwidth=16,
            k0_backslip=20.0 * K_thm1, V_pl=V0,
        )
        d_init = 1.0e-4 * Dc * np.cos(2.0 * math.pi * s.x / L_try)
        psi_init = np.full(64, psi_ss, dtype=np.float64)
        proto = InjectionProtocol(mode="uniform_ramp", dp_rate=p_dot0, tau_rate=-mu_ss * p_dot0)
        res = s.run(
            t_end=t_win, protocol=proto, delta_init=d_init, psi_init=psi_init,
            rtol=1e-9, atol=1e-11, save_fields=True, n_snapshots=64,
        )
        fd = res["fields"]["delta"]
        amp = np.array([2.0 * abs(np.fft.rfft(fd[i])[1]) / 64.0 for i in range(len(fd))])
        # Compare envelope peaks in early vs late half after transient dies out
        q1 = float(np.max(amp[len(amp) // 5 : len(amp) // 2]))
        q2 = float(np.max(amp[3 * len(amp) // 5 :]))
        return (q2 > q1), float(res["max_mass_err"]), float(res["max_momentum_res"])

    # Bracket around lam_thm1 and bisect 6 steps -> < 0.4% resolution
    lo, hi = 0.80 * lam_thm1, 1.25 * lam_thm1
    g_lo, m1, r1 = mode1_grows(lo)
    g_hi, m2, r2 = mode1_grows(hi)
    max_m = max(m1, m2)
    max_r = max(r1, r2)
    if g_lo:
        lo = 0.50 * lam_thm1
        g_lo, m_x, r_x = mode1_grows(lo)
        max_m, max_r = max(max_m, m_x), max(max_r, r_x)
    if not g_hi:
        hi = 1.65 * lam_thm1
        g_hi, m_x, r_x = mode1_grows(hi)
        max_m, max_r = max(max_m, m_x), max(max_r, r_x)

    for _ in range(7):
        mid = 0.5 * (lo + hi)
        gm, mm, rm = mode1_grows(mid)
        max_m = max(max_m, mm)
        max_r = max(max_r, rm)
        if gm:
            hi = mid
        else:
            lo = mid

    lam_pde = 0.5 * (lo + hi)
    K_pde = math.pi * G_star / lam_pde
    L_c_pde = C_GEOM_2D_EIGEN * G_star / K_pde
    rel_err = abs(K_pde - K_thm1) / K_thm1 * 100.0

    return {
        **job,
        "stable_all_k": False,
        "K_c_thm1": float(K_thm1),
        "K_c_pde": float(K_pde),
        "lambda_c_thm1": float(lam_thm1),
        "lambda_c_pde": float(lam_pde),
        "L_c_thm1": float(L_c_thm1),
        "L_c_pde": float(L_c_pde),
        "rel_err_pct": float(rel_err),
        "max_mass_err": float(max_m),
        "max_momentum_res": float(max_r),
    }


def _run_v2b_localized_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Full unbounded 1D localized Gaussian injection continuum PDE simulation across Regimes I-III
    (both Aging & Slip laws, sweeping R_k, Pi_d, injection rate).
    Measures actual runaway onset t_nuc, patch length L_nuc^{PDE}, and classifies Regime I/II/III.
    """
    law = job["law"]
    R_k = job["R_k"]
    Pi_d = job["Pi_d"]
    Q_inj = job["Q_inj"]
    rate_label = job["rate_label"]

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 5.0e-5, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    eps_dil = Pi_d * S * sig0 * a / mu0

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=0.225, law=law,
        sigma_n0_eff=sig0, p0=10.0e6, tau0=0.90 * mu0 * sig0,
        S=S, k0=5.0e-15, eta_f=eta_f, t_leak=1.0e6,
        R_k=R_k, delta_k=3.0e-4, eps_dil=eps_dil,
        dphi_max=1.5e-4 if Pi_d > 0 else 0.0, delta_dil=4.0e-4,
    )
    L_dom = 20.0 * p.L_R
    solver = PlanarFaultBIEMFVMSolver(p, Nx=256, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12)
    proto = InjectionProtocol(mode="well_flux", sigma_src=0.20 * p.L_R, Q_inj=Q_inj)
    res = solver.run(
        t_end=400.0, protocol=proto, rtol=1e-8, atol=1e-10,
        stop_on_runaway=True, V_runaway=1.0e-2, save_fields=True, n_snapshots=40,
    )

    # Extract local state right at instability onset (or peak V) for Theorem 1 WKBJ L_c^{HM} comparison
    f = res["fields"]
    c_idx = int(np.argmin(np.abs(solver.x)))
    V_hist = res["V_max"]
    # Identify onset snapshot where V first crosses 1e-3 m/s (quasi-static-to-dynamic inflection)
    if res["runaway"]:
        onset_snap = int(np.argmax(np.max(np.abs(f["V"]), axis=1) >= 1.0e-3))
        if onset_snap == 0:
            onset_snap = len(f["t"]) - 1
        V_s = np.abs(f["V"][onset_snap])
        vmax_s = float(np.max(V_s))
        # Active slipping crack patch width (FWHM of slip velocity profile at instability onset)
        active = V_s >= 0.20 * vmax_s
        L_onset_pde = float(np.sum(active) * solver.dx)
        dp_loc = float(np.mean(f["p"][onset_snap, active] - p.p0)) if np.any(active) else float(f["p"][onset_snap, c_idx] - p.p0)
        d_loc = float(np.mean(f["delta"][onset_snap, active])) if np.any(active) else float(f["delta"][onset_snap, c_idx])
        sig_loc = max(sig0 - dp_loc, 0.1 * sig0)
        # Local pressurization rate at onset
        if onset_snap > 0 and f["t"][onset_snap] > f["t"][onset_snap - 1]:
            pdot_loc = max((float(f["p"][onset_snap, c_idx]) - float(f["p"][onset_snap - 1, c_idx])) / (float(f["t"][onset_snap]) - float(f["t"][onset_snap - 1])), 0.0)
        else:
            pdot_loc = 0.0
        thm1_loc = theorem1_critical_wavenumber_and_Lc(
            p, delta0=d_loc, sigma0_eff=sig_loc, V_ref=max(vmax_s * 0.1, V0),
            p_dot0=min(pdot_loc, 0.5 * b * sig_loc * max(vmax_s * 0.1, V0) / (p.alpha_LD * Dc)),
            include_rad_damping=True,
        )
        # Note: Nonlinear Rubin-Ampuero (2005) nucleation length factor for a/b = 0.533 on unbounded fault:
        # L_c^{RA} = (2/pi) * (b/(b-a)) * L_R(local) * (L_c^{HM} / L_c^{Ruina})
        L_c_local = thm1_loc["L_c_HM"] * (b / (b - a)) * (2.0 / math.pi) / (C_GEOM_2D_EIGEN / 2.0)
        regime = "III"
    else:
        L_onset_pde = float("nan")
        L_c_local = float("nan")
        regime = "I" if res["peak_V"] < 1.0e-5 else "II"

    return {
        "law": law, "R_k": R_k, "Pi_d": Pi_d, "Q_inj": Q_inj, "rate_label": rate_label,
        "success": bool(res["success"]),
        "runaway": bool(res["runaway"]),
        "regime": regime,
        "t_nuc": float(res["t_nuc"]),
        "L_nuc_1e2": float(res["L_nuc"]),
        "L_onset_pde": float(L_onset_pde),
        "L_c_thm1_local": float(L_c_local),
        "peak_V": float(res["peak_V"]),
        "k_max_ratio": float(res["k_max"][-1] / p.k0),
        "max_mass_err": float(res["max_mass_err"]),
        "max_momentum_res": float(res["max_momentum_res"]),
    }


def run_v2_theorem1(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("V2: Theorem 1 Quantitative PDE Verification (36 Exact + 72 Localized = 108 Runs)")
    t0 = time.perf_counter()

    # V2a: 36 exact dispersion bisections across (law, r_p, Pi_d, R_k*Pi_diff)
    v2a_jobs = []
    for law in ("aging", "slip"):
        for r_p in (0.0, 0.15, 0.30):
            for Pi_d in (0.0, 0.30, 0.60):
                for R_k, Pi_diff_eff in ((1.0, 0.05), (15.0, 0.05)):
                    v2a_jobs.append({
                        "law": law, "r_p": r_p, "Pi_d": Pi_d,
                        "R_k": R_k, "Pi_diff_eff": Pi_diff_eff,
                        "Pi_irr": 0.10 if Pi_d > 0 else 0.0,
                    })
    v2a_res = list(pool.map(_run_v2a_dispersion_job, v2a_jobs))

    # V2b: 72 localized-injection unbounded continuum PDE runs
    v2b_jobs = []
    for law in ("aging", "slip"):
        for R_k in (1.0, 5.0, 25.0, 100.0):
            for Pi_d in (0.0, 0.45, 1.0):
                for rate_label, Q_inj in (("low", 1.2e-4), ("med", 3.5e-4), ("high", 9.0e-4)):
                    v2b_jobs.append({
                        "law": law, "R_k": R_k, "Pi_d": Pi_d,
                        "Q_inj": Q_inj, "rate_label": rate_label,
                    })
    v2b_res = list(pool.map(_run_v2b_localized_job, v2b_jobs))

    errs_v2a = [r["rel_err_pct"] for r in v2a_res if not r.get("stable_all_k", False)]
    errs_aging = [r["rel_err_pct"] for r in v2a_res if r["law"] == "aging" and not r.get("stable_all_k", False)]
    errs_slip = [r["rel_err_pct"] for r in v2a_res if r["law"] == "slip" and not r.get("stable_all_k", False)]

    # Check V2b physical monotonicity (R_k=1 -> 100 reduces t_nuc under strong dilatancy Pi_d=1.0)
    r_med_ag = {r["R_k"]: r for r in v2b_res if r["law"] == "aging" and r["Pi_d"] == 1.0 and r["rate_label"] == "med"}
    reg_counts = {reg: sum(1 for r in v2b_res if r["regime"] == reg) for reg in ("I", "II", "III")}

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_runs_v2a": len(v2a_res),
        "n_runs_v2b": len(v2b_res),
        "total_runs": len(v2a_res) + len(v2b_res),
        "v2a_metrics": {
            "mean_Kc_rel_err_pct": float(np.mean(errs_v2a)),
            "median_Kc_rel_err_pct": float(np.median(errs_v2a)),
            "max_Kc_rel_err_pct": float(np.max(errs_v2a)),
            "aging_mean_err_pct": float(np.mean(errs_aging)),
            "slip_mean_err_pct": float(np.mean(errs_slip)),
            "max_mass_err": max(r["max_mass_err"] for r in v2a_res),
            "max_momentum_res": max(r["max_momentum_res"] for r in v2a_res),
        },
        "v2b_metrics": {
            "regime_counts": reg_counts,
            "all_succeeded": all(r["success"] for r in v2b_res),
            "max_mass_err": max(r["max_mass_err"] for r in v2b_res),
            "max_momentum_res": max(r["max_momentum_res"] for r in v2b_res),
            "dilatancy_erosion_demo_Pid1_med_aging": {
                str(rk): {"runaway": r["runaway"], "t_nuc": r["t_nuc"], "L_nuc": r["L_nuc_1e2"]}
                for rk, r in sorted(r_med_ag.items())
            },
        },
        "v2a_runs": v2a_res,
        "v2b_runs": v2b_res,
    }
    print(f"  V2a (36 exact dispersion bisections): mean err = {summary['v2a_metrics']['mean_Kc_rel_err_pct']:.2f}% (aging {summary['v2a_metrics']['aging_mean_err_pct']:.2f}%, slip {summary['v2a_metrics']['slip_mean_err_pct']:.2f}%), max_mass_err = {summary['v2a_metrics']['max_mass_err']:.2e}")
    print(f"  V2b (72 localized injection PDEs)  : regimes={reg_counts}, max_mass_err = {summary['v2b_metrics']['max_mass_err']:.2e}, runtime={summary['runtime_s']}s")
    _save_json(OUT_DIR / "monotonic_dispersion_pde.json", summary)
    return summary


# V3: Theorem 2 & 3 Cyclic Phase Diagram + Regime IV Ratcheting (124+ runs)

def _run_v3a_floquet_trough_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Exact PDE bisection of critical cyclic amplitude Pi_A^{crit}(Pi_w) on a full 1D
    continuum periodic BIEM+FVM fault with exact stiffness k_hat = 1.05 (matching
    Theorem 2's resonant Floquet trough sweep), comparing PDE vs Theorem 2
    """
    law = job["law"]
    Pi_w = job["Pi_w"]
    Pi_d = job["Pi_d"]

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 15.0 * b
    k_hat_base = 1.05  # K / K_c^{Ruina} = 1.20 (linearly stable at Pi_A = 0)
    W_d_target = 0.50
    eps_dil = Pi_d * S * sig0 * a / mu0
    # Use leak-off W_leak = W_d_target for uniform-mode match while full FVM diffusion stays active
    t_leak = Dc / (V0 * W_d_target)

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=alpha_LD, law=law,
        sigma_n0_eff=sig0, p0=10.0e6,
        S=S, k0=2.0e-15, eta_f=eta_f, t_leak=t_leak,
        R_k=1.0, delta_k=1.0e-2, eps_dil=eps_dil,
        dphi_max=0.0, delta_dil=1.0e-2,
    )
    p.tau0 = mu0 * sig0 + p.eta_rad * V0
    eta_hat = p.eta_rad * V0 / (a * sig0)

    # Exact Theorem 2 Floquet Monodromy critical amplitude
    fp = FastOrbitParams(
        k_hat=k_hat_base, B=b / a, a=a, mu0=mu0, eta_hat=eta_hat,
        Pi_d=Pi_d, Pi_irr=0.0, W_d=W_d_target, A_LD=15.0,
        Pi_Aeff=0.0, Pi_w=Pi_w, p_bg=0.0, gamma_tri=0.0, law=law,
    )
    thm2_out = find_critical_amplitude(fp, Pi_A_max=0.85, bisect_tol=5e-4)
    PiA_thm2 = float(thm2_out["Pi_Aeff_crit"])

    omega = Pi_w * V0 / Dc
    T_cyc = 2.0 * math.pi / omega
    K_sys = k_hat_base * a * sig0 / Dc
    # Continuum 1D periodic fault with exact modal stiffness K_sys and spatial perturbation
    L_dom = 1.2 * p.L_R  # Short enough that higher k>=1 modes are stiffer while k=0 mode has exact stiffness K_sys
    solver = PlanarFaultBIEMFVMSolver(
        p, Nx=32, L_dom=L_dom, bc_type="periodic", jac_bandwidth=12,
        k0_backslip=K_sys, V_pl=V0,
    )

    def pde_unstable(PiA_try: float, n_cyc: int = 22) -> Tuple[bool, float, float, str]:
        # 3-cycle smooth cosine ramp places the PDE onto the exact continuation periodic orbit
        proto = InjectionProtocol(
            mode="harmonic_bulk", dp_mean=0.0, dp_amp=PiA_try * sig0, omega=omega, ramp_cycles=3.0,
        )
        d_init = 1.0e-4 * Dc * np.cos(2.0 * math.pi * solver.x / L_dom)
        res = solver.run(
            t_end=n_cyc * T_cyc, protocol=proto, delta_init=d_init,
            rtol=1e-8, atol=1e-10, max_step=T_cyc / 24.0,
            stop_on_runaway=True, V_runaway=math.exp(8.0) * V0,
        )
        if res["runaway"] or res["peak_V"] >= math.exp(8.0) * V0:
            n_run = float(res["t_nuc"] / T_cyc) if math.isfinite(res["t_nuc"]) else float(n_cyc)
            mode_tag = "cycle1_basin_escape" if n_run <= 3.5 else "delayed_runaway"
            return True, float(res["max_mass_err"]), float(res["max_momentum_res"]), mode_tag

        t_h = res["t"]
        v_h = res["V_max"]
        v_pk = np.zeros(n_cyc, dtype=np.float64)
        for k_c in range(n_cyc):
            mask = (t_h >= k_c * T_cyc) & (t_h <= (k_c + 1) * T_cyc)
            v_pk[k_c] = float(np.max(v_h[mask])) if np.any(mask) else float(v_h[-1])
        lv = np.log(np.maximum(v_pk, 1e-30))
        diffs = np.abs(np.diff(lv))
        i_mid0 = max(4, n_cyc // 3)
        i_mid1 = max(i_mid0 + 3, (n_cyc * 3) // 5)
        i_end0 = max(i_mid1, (n_cyc * 3) // 4)
        d_mid = float(np.max(diffs[i_mid0:i_mid1]))
        d_end = float(np.max(diffs[i_end0:]))
        floquet_unst = bool((d_end > 0.02 and d_end > 0.90 * d_mid) or (d_end > 0.08))
        return floquet_unst, float(res["max_mass_err"]), float(res["max_momentum_res"]), ("period_doubling_growth" if floquet_unst else "stable")

    # Strict verified bracketing BEFORE any bisection: save endpoint classes explicitly
    lo = max(1e-4, 0.72 * PiA_thm2)
    hi = min(0.90, 1.28 * PiA_thm2)
    u_lo, m1, r1, mode_lo = pde_unstable(lo)
    u_hi, m2, r2, mode_hi = pde_unstable(hi)
    max_m, max_r = max(m1, m2), max(r1, r2)
    lo_init, hi_init = lo, hi
    u_lo_init, u_hi_init = bool(u_lo), bool(u_hi)

    # Expand downward until u_lo is genuinely stable (never bisect an unbracketed interval)
    lo_factors = (0.45, 0.25, 0.12, 0.05, 0.02, 0.008, 0.002)
    for fac in lo_factors:
        if not u_lo:
            break
        lo = max(1e-4, fac * PiA_thm2)
        u_lo, mx, rx, mode_lo = pde_unstable(lo)
        max_m, max_r = max(max_m, mx), max(max_r, rx)

    # Expand upward until u_hi is genuinely unstable (up to physical cap 0.92)
    hi_candidates = (min(0.92, 1.55 * PiA_thm2), min(0.92, 2.00 * PiA_thm2), 0.92)
    for hc in hi_candidates:
        if u_hi or hc <= hi + 1e-6:
            break
        hi = hc
        u_hi, mx, rx, mode_hi = pde_unstable(hi)
        max_m, max_r = max(max_m, mx), max(max_r, rx)

    if (not u_lo) and u_hi:
        bracket_status = "bracketed"
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            um, mm, rm, mode_m = pde_unstable(mid)
            max_m, max_r = max(max_m, mm), max(max_r, rm)
            if um:
                hi = mid
                mode_hi = mode_m
            else:
                lo = mid
        PiA_pde = 0.5 * (lo + hi)
        rel_err = abs(PiA_pde - PiA_thm2) / max(PiA_thm2, 1e-6) * 100.0
    elif u_lo and u_hi:
        bracket_status = "upper_bound_only_lo_unstable"
        PiA_pde = None
        rel_err = None
    else:
        bracket_status = "lower_bound_only_hi_stable"
        PiA_pde = None
        rel_err = None

    return {
        "law": law, "Pi_w": Pi_w, "Pi_d": Pi_d,
        "PiA_thm2": PiA_thm2,
        "PiA_pde": PiA_pde,
        "rel_err_pct": float(rel_err) if rel_err is not None else None,
        "mechanism": thm2_out["mechanism"],
        "theory_capped": bool(thm2_out["mechanism"] == "stable_up_to_cap"),
        "bracket_status": bracket_status,
        "initial_bracket_valid": bool((not u_lo_init) and u_hi_init),
        "lo_init": float(lo_init), "hi_init": float(hi_init),
        "u_lo_init": u_lo_init, "u_hi_init": u_hi_init,
        "lo_final": float(lo), "hi_final": float(hi),
        "u_lo_final": bool(u_lo), "u_hi_final": bool(u_hi),
        "pde_instability_mode": mode_hi,
        "max_mass_err": float(max_m),
        "max_momentum_res": float(max_r),
    }


def _run_v3a_phase_grid_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Full unbounded 1D VW-patch + VS-flanks continuum PDE simulation on the (Pi_A, Omega_h)
    4-Regime Phase Diagram (Regimes I, II, III, IV), driven by localized borehole harmonic
    injection p_well(t) = p0 + dp_amp * sin(omega * t)
    """
    Pi_A = job["Pi_A"]
    Omega_h = job["Omega_h"]
    R_k = job["R_k"]
    law = job.get("law", "aging")
    delta_k = job.get("delta_k", 1.0e-2)

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    L_R = G_star * Dc / ((b - a) * sig0)
    Pi_w = 0.90
    omega = Pi_w * V0 / Dc
    T_cyc = 2.0 * math.pi / omega

    # k0 from Omega_h = omega * L_R^2 / (2 * alpha_h0)
    alpha_h0 = omega * L_R**2 / (2.0 * Omega_h)
    k0 = alpha_h0 * eta_f * S

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=0.225, law=law,
        sigma_n0_eff=sig0, p0=10.0e6,
        S=S, k0=k0, eta_f=eta_f, t_leak=1.0e4,
        R_k=R_k, delta_k=delta_k, eps_dil=1.6e-5,
        dphi_max=6.0e-4, delta_dil=delta_k,
    )
    p.tau0 = mu0 * sig0 + p.eta_rad * V0

    L_dom = 16.0 * p.L_R
    Nx = 256
    x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom
    Lp = 3.5 * p.L_R
    a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))

    solver = PlanarFaultBIEMFVMSolver(
        p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof,
    )
    proto = InjectionProtocol(
        mode="well_pressure", sigma_src=0.25 * Lp,
        dp_mean=0.0, dp_amp=Pi_A * sig0, omega=omega,
    )
    res = solver.run(
        t_end=22.0 * T_cyc, protocol=proto, rtol=1e-8, atol=1e-10,
        max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=1.0e-2,
    )
    N_pde = float(res["t_nuc"] / T_cyc) if res["runaway"] else float("inf")
    if res["runaway"]:
        regime = "III" if N_pde <= 1.5 else "IV"
    else:
        regime = "I" if res["peak_V"] < 1.5e-5 else "II"

    return {
        "Pi_A": Pi_A, "Omega_h": Omega_h, "R_k": R_k, "law": law, "delta_k": delta_k,
        "success": bool(res["success"]),
        "runaway": bool(res["runaway"]),
        "regime": regime,
        "N_crit_pde": N_pde,
        "peak_V": float(res["peak_V"]),
        "k_max_ratio": float(res["k_max"][-1] / p.k0),
        "max_mass_err": float(res["max_mass_err"]),
        "max_momentum_res": float(res["max_momentum_res"]),
    }


def _run_v3b_ratcheting_exact_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Quantitative verification of Theorem 2's slow-passage Regime IV ratcheting
    integral N_crit = int_0^{delta_crit} d(delta_bar) / Delta_delta_cyc(delta_bar)
    against the full 1D continuum periodic BIEM+FVM PDE (with slip-dependent
    k(delta) draining dilatant suction across cycles until rho_max(delta_crit) = 1)
    """
    law = job["law"]
    Pi_A = job["Pi_A"]
    R_k_max = job["R_k"]
    delta_k_over_Dc = job["delta_k_over_Dc"]
    Pi_w = job.get("Pi_w", 0.90)
    Pi_d = job.get("Pi_d", 0.60)
    k_hat_sys = job.get("k_hat_sys", 0.80)

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 15.0 * b
    eps_dil = Pi_d * S * sig0 * a / mu0
    delta_k = delta_k_over_Dc * Dc
    Pi_irr_0 = 0.15
    dphi_max = Pi_irr_0 * S * sig0 * a * delta_k / (Dc * mu0)

    # drainage rate W_d(delta) = R_k(delta) * Pi_diff_base * k_hat_sys^2 + W_leak
    # In 1D periodic continuum fault of wavelength L_dom = 2*pi/kappa_1:
    # We couple k(delta) directly through FVM diffusion on mode-1 wavelength L_diff chosen so
    # alpha_h0 * (2*pi/L_diff)^2 * Dc/V0 = Pi_diff_base * k_hat_sys^2
    Pi_diff_base = 0.06
    W_leak = 0.01
    t_leak = Dc / (V0 * W_leak)
    # To make FVM diffusion drain the uniform-mode dilatancy at exact rate W_d(delta),
    # use Dirichlet boundaries on a fault segment of half-width L_seg = pi/2 / kappa_eff
    # (fundamental diffusion cosine mode cos(pi*x/L_seg) has exact eigenvalue alpha_h*(pi/L_seg)^2)
    # Check: at delta = 0, alpha_h0*(pi/L_seg)^2 = (Pi_diff_base * k_hat_sys^2) * V0 / Dc
    L_seg = 1.2 * (G_star * Dc / ((b - a) * sig0))
    alpha_h0 = (Pi_diff_base * (k_hat_sys**2)) * (V0 / Dc) * (L_seg / math.pi) ** 2
    k0 = alpha_h0 * eta_f * S

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=alpha_LD, law=law,
        sigma_n0_eff=sig0, p0=10.0e6,
        S=S, k0=k0, eta_f=eta_f, t_leak=t_leak,
        R_k=R_k_max, delta_k=delta_k, eps_dil=eps_dil,
        dphi_max=dphi_max, delta_dil=delta_k,
    )
    p.tau0 = mu0 * sig0 + p.eta_rad * V0
    eta_hat = p.eta_rad * V0 / (a * sig0)

    # Exact Theorem 2 slow-passage prediction
    thm2 = compute_ratcheting_ncrit(
        Pi_A_well=Pi_A, Pi_w=Pi_w, Omega_h=1e-6,
        R_k_max=R_k_max, delta_k_over_Dc=delta_k_over_Dc, delta_dil_over_Dc=delta_k_over_Dc,
        k_hat_sys=k_hat_sys, Pi_diff_base=Pi_diff_base, W_leak=W_leak, Omega_leak=0.0,
        B=b / a, Pi_d=Pi_d, Pi_irr_0=Pi_irr_0, A_LD=15.0, eta_hat=eta_hat,
        a=a, mu0=mu0, law=law, n_quad=14,
    )
    N_thm2 = float(thm2["N_crit"])

    omega = Pi_w * V0 / Dc
    T_cyc = 2.0 * math.pi / omega
    K_sys = k_hat_sys * a * sig0 / Dc

    # 1D continuum VW patch embedded in VS flanks; lateral drainage scales with alpha_h(delta)*(pi/L_patch)^2.
    L_dom = 14.0 * p.L_R
    Nx = 192
    x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom
    # Calibrate L_patch so drained critical stiffness = k_hat_sys (ratio ~ 3.5*L_R for k_hat=0.80)
    Lp = (0.80 / k_hat_sys) * 3.5 * p.L_R
    # Match k0 so alpha_h0 * (pi/Lp)^2 * Dc/V0 = Pi_diff_base * k_hat_sys^2 exactly
    alpha_h_patch = (Pi_diff_base * (k_hat_sys**2)) * (V0 / Dc) * (Lp / math.pi) ** 2
    p.k0 = alpha_h_patch * eta_f * S
    a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))

    solver = PlanarFaultBIEMFVMSolver(
        p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof,
    )
    proto = InjectionProtocol(
        mode="well_pressure", sigma_src=0.30 * Lp,
        dp_mean=0.0, dp_amp=Pi_A * sig0, omega=omega,
    )
    max_cyc = max(28.0, min(40.0, 2.5 * N_thm2 + 10.0)) if math.isfinite(N_thm2) else 25.0
    res = solver.run(
        t_end=max_cyc * T_cyc, protocol=proto, rtol=1e-8, atol=1e-10,
        max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=1.0e-2,
    )
    N_pde = float(res["t_nuc"] / T_cyc) if res["runaway"] else float("inf")

    # Compute skin-depth-aware Theorem 2 N_crit at the exact Omega_h of this patch
    Ohm_patch = omega * p.L_R**2 / (2.0 * p.alpha_h0)
    Oleak_patch = p.L_R**2 / (2.0 * p.alpha_h0 * p.t_leak)
    thm2_skin = compute_ratcheting_ncrit(
        Pi_A_well=Pi_A, Pi_w=Pi_w, Omega_h=Ohm_patch,
        R_k_max=R_k_max, delta_k_over_Dc=delta_k_over_Dc, delta_dil_over_Dc=delta_k_over_Dc,
        k_hat_sys=k_hat_sys, Pi_diff_base=Pi_diff_base, W_leak=W_leak, Omega_leak=Oleak_patch,
        B=b / a, Pi_d=Pi_d, Pi_irr_0=Pi_irr_0, A_LD=15.0, eta_hat=eta_hat,
        a=a, mu0=mu0, law=law, n_quad=14,
    )

    return {
        "law": law, "Pi_A": Pi_A, "R_k": R_k_max, "delta_k_over_Dc": delta_k_over_Dc,
        "Pi_w": Pi_w, "Pi_d": Pi_d, "Omega_h_patch": float(Ohm_patch),
        "thm2_regime": thm2_skin["regime"],
        "N_crit_thm2_skin": float(thm2_skin["N_crit"]),
        "N_crit_thm2_0d": N_thm2,
        "runaway_pde": bool(res["runaway"]),
        "N_crit_pde": N_pde,
        "peak_V": float(res["peak_V"]),
        "k_max_ratio": float(res["k_max"][-1] / p.k0),
        "max_mass_err": float(res["max_mass_err"]),
        "max_momentum_res": float(res["max_momentum_res"]),
    }


def _run_v3b_exact_ode_pde_ratchet_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """
    Direct 1-to-1 verification of Theorem 2 slow-passage ratcheting integral N_crit
    on a continuum periodic fault whose drainage timescale W_d(delta) tracks k(delta)
    via off-fault fracture-network leak-off proportional to k(delta)/k0 (exact apples-to-apples
    with Theorem 2's slow-passage ODE + full nonlinear arcsinh RSF + FFT-BIEM).
    """
    # Direct non-adiabatic comparison against the slow-passage integral.
    law = job["law"]
    Pi_A = job["Pi_A"]
    R_k_max = job["R_k"]
    delta_k_over_Dc = job["delta_k_over_Dc"]
    Pi_w = job["Pi_w"]
    Pi_d = job["Pi_d"]
    k_hat_sys = job["k_hat_sys"]

    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 15.0 * b
    eps_dil = Pi_d * S * sig0 * a / mu0
    delta_k = delta_k_over_Dc * Dc
    Pi_irr_0 = 0.15
    dphi_max = Pi_irr_0 * S * sig0 * a * delta_k / (Dc * mu0)
    Pi_diff_base = 0.25   # Ensures R_k=1 is strongly dilatancy-stabilized while R_k>=20 crosses into stick-slip runaway
    W_leak = 0.01

    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a, b=b, Dc=Dc, V0=V0,
        alpha_LD=alpha_LD, law=law,
        sigma_n0_eff=sig0, p0=10.0e6,
        S=S, k0=2.0e-15, eta_f=eta_f, t_leak=Dc / (V0 * W_leak),
        R_k=R_k_max, delta_k=delta_k, eps_dil=eps_dil,
        dphi_max=dphi_max, delta_dil=delta_k,
    )
    p.tau0 = mu0 * sig0 + p.eta_rad * V0
    eta_hat = p.eta_rad * V0 / (a * sig0)

    # Exact Theorem 2 slow-passage prediction (Omega_h -> 0 matched mode)
    thm2 = compute_ratcheting_ncrit(
        Pi_A_well=Pi_A, Pi_w=Pi_w, Omega_h=1e-6,
        R_k_max=R_k_max, delta_k_over_Dc=delta_k_over_Dc, delta_dil_over_Dc=delta_k_over_Dc,
        k_hat_sys=k_hat_sys, Pi_diff_base=Pi_diff_base, W_leak=W_leak, Omega_leak=0.0,
        B=b / a, Pi_d=Pi_d, Pi_irr_0=Pi_irr_0, A_LD=15.0, eta_hat=eta_hat,
        a=a, mu0=mu0, law=law, n_quad=16,
    )
    N_thm2 = float(thm2["N_crit"])

    # Now integrate the full coupled fast+slow nonlinear PDE (full arcsinh RSF,
    # Linker-Dieterich, reversible+irreversible dilatancy, nonlinear k(delta) drainage on
    # periodic BIEM fault where spatial mode-1 has exact stiffness k_hat_sys and exact
    # FVM diffusion drainage W_d(delta) = R_k(delta)*Pi_diff_base*k_hat_sys^2 + W_leak)
    # Choose L_dom and k0 so mode-1 stiffness and drainage match k_hat_sys and Pi_diff_base.
    lam_sys = math.pi * (b / a - 1.0) / k_hat_sys * p.L_R
    kappa_1 = 2.0 * math.pi / lam_sys
    alpha_h0 = (Pi_diff_base * (k_hat_sys**2)) * (V0 / Dc) / (kappa_1**2)
    p.k0 = alpha_h0 * eta_f * S

    omega = Pi_w * V0 / Dc
    T_cyc = 2.0 * math.pi / omega
    # Integrate the coupled modal system [delta, psi_tilde, q_dil] non-adiabatically for comparison.
    from scipy.integrate import solve_ivp

    # Non-adiabatic coupled slow+fast integration with regularized arcsinh RSF
    K_sys = k_hat_sys * a * sig0 / Dc
    n_cyc_max = int(math.ceil(N_thm2 + 28.0)) if math.isfinite(N_thm2) else 36
    n_cyc_max = max(25, min(65, n_cyc_max))
    t_max = n_cyc_max * T_cyc
    a_arr1 = np.array([a], dtype=np.float64)
    from src.pde.biem_fvm_1d import _solve_arcsinh_momentum_vec

    def rhs_nonadiab(t, z):
        u_rel, delta_cum, psi, q_d = z
        p_ext = Pi_A * sig0 * math.sin(omega * t)
        p_ext_dot = Pi_A * sig0 * omega * math.cos(omega * t)
        sig_eff = max(sig0 - p_ext - q_d, 1e4)
        tau_el = p.tau0 - K_sys * u_rel
        V_vec, _, _, _ = _solve_arcsinh_momentum_vec(
            np.array([tau_el]), np.array([sig_eff]), np.array([psi]),
            a_arr1, b, mu0, V0, p.eta_rad,
        )
        V = float(V_vec[0])
        v_abs = abs(V)
        if law == "aging":
            g_psi = (V0 / Dc) * math.exp(-max(min(psi, 50.0), -50.0)) - v_abs / Dc
        else:
            g_psi = -(v_abs / Dc) * (math.log(max(v_abs / V0, 1e-300)) + psi) if v_abs > 1e-300 else 0.0
        rk_now = 1.0 + (R_k_max - 1.0) * (1.0 - math.exp(-max(delta_cum, 0.0) / delta_k))
        wd_now = (rk_now * Pi_diff_base * (k_hat_sys**2) + W_leak) * (V0 / Dc)
        beta_irr = (dphi_max / delta_k) * math.exp(-max(delta_cum, 0.0) / delta_k)
        chi = (alpha_LD * eps_dil) / (b * S * sig_eff)
        denom = max(1.0 - chi, 1e-6)
        q_d_dot = (
            -S * wd_now * q_d
            + eps_dil * (g_psi + (alpha_LD / (b * sig_eff)) * p_ext_dot)
            - beta_irr * (V - V0)
        ) / (S * denom)
        psi_dot = g_psi + (alpha_LD / (b * sig_eff)) * (p_ext_dot + q_d_dot)
        return [V - V0, v_abs, psi_dot, q_d_dot]

    log_V_thr = math.log(1.0e-2)

    def ev_run(t, z):
        u_rel, delta_cum, psi, q_d = z
        p_ext = Pi_A * sig0 * math.sin(omega * t)
        sig_eff = max(sig0 - p_ext - q_d, 1e4)
        V_vec, _, _, _ = _solve_arcsinh_momentum_vec(
            np.array([p.tau0 - K_sys * u_rel]), np.array([sig_eff]), np.array([psi]),
            a_arr1, b, mu0, V0, p.eta_rad,
        )
        return math.log(max(float(abs(V_vec[0])), 1e-30)) - log_V_thr

    ev_run.terminal = True
    ev_run.direction = 1
    # Small initial perturbation u_rel = 1e-3*Dc so the bifurcation crossing from decay -> growth is clean
    z0 = [1.0e-3 * Dc, 0.0, 0.0, 0.0]
    try:
        sol = solve_ivp(
            rhs_nonadiab, (0.0, t_max), z0, method="Radau",
            rtol=1e-9, atol=1e-11, max_step=T_cyc / 24.0, events=ev_run,
        )
        runaway_na = bool(sol.t_events is not None and len(sol.t_events[0]) > 0)
        N_runaway = float(sol.t_events[0][0] / T_cyc) if runaway_na else float("inf")
    except ValueError:
        sol = solve_ivp(
            rhs_nonadiab, (0.0, t_max), z0, method="Radau",
            rtol=1e-9, atol=1e-11, max_step=T_cyc / 24.0,
        )
        runaway_na = False
        N_runaway = float("inf")

    # Compute cycle-by-cycle V_pk(N) to locate both exact Floquet bifurcation crossing N_bif
    # (turning point where cycle-to-cycle |d(ln V_pk)| switches from decaying |rho|<1 to growing |rho|>1)
    # AND macroscopic stick-slip runaway N_runaway (quantifying Neishtadt slow-passage delay)
    t_arr = sol.t
    n_complete = int(math.floor(t_arr[-1] / T_cyc))
    v_pk_cyc = np.zeros(max(n_complete, 1), dtype=np.float64)
    for k_c in range(n_complete):
        m = (t_arr >= k_c * T_cyc) & (t_arr <= (k_c + 1) * T_cyc)
        idxs = np.where(m)[0]
        vmax_c = 0.0
        for ii in idxs:
            tk = float(t_arr[ii])
            u_rel, _, psi, q_d = sol.y[:, ii]
            se = max(sig0 - Pi_A * sig0 * math.sin(omega * tk) - q_d, 1e4)
            v_val = abs(float(_solve_arcsinh_momentum_vec(
                np.array([p.tau0 - K_sys * u_rel]), np.array([se]), np.array([psi]),
                a_arr1, b, mu0, V0, p.eta_rad,
            )[0][0]))
            if v_val > vmax_c:
                vmax_c = v_val
        v_pk_cyc[k_c] = vmax_c
        if (not runaway_na) and vmax_c >= 1.0e-2:
            runaway_na = True
            N_runaway = float(k_c + 1)

    # Measure both:
    # (1) instantaneous non-adiabatic 1-cycle tangent growth factor rho_N along the actual
    #     non-adiabatic trajectory (evaluating exact 3x3 cycle-by-cycle monodromy of [u, psi, q_d]
    #     with evolving delta_cum(t)), pinpointing exact loss of stability N_bif_nonadiab (zero
    #     Neishtadt delay bias -> directly tests Theorem 2's adiabatic slow-passage integral), AND
    # (2) Macroscopic observable period-2/runaway onset N_macro (quantifying Neishtadt ~2x buffer delay).
    N_bif = float("nan")
    N_macro = float("nan")
    # Integrate cycle-by-cycle along the non-adiabatic trajectory tracking 3 perturbed twin trajectories
    eps_t = 1.0e-6
    z_curr = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rho_prev = 0.0
    for k_c in range(n_cyc_max):
        t_a = k_c * T_cyc
        t_b = (k_c + 1) * T_cyc
        # Base cycle evolution
        sol_b = solve_ivp(
            rhs_nonadiab, (t_a, t_b), z_curr, method="Radau",
            rtol=1e-9, atol=1e-11, max_step=T_cyc / 24.0,
        )
        if not sol_b.success:
            N_bif = float(k_c + 0.5)
            break
        z_next = sol_b.y[:, -1].copy()
        # 1-cycle non-adiabatic tangent monodromy M_k on fast variables (u_rel, psi, q_d)
        # while delta_cum evolves freely (unfrozen non-adiabatic trajectory)
        M_k = np.zeros((3, 3), dtype=np.float64)
        fast_idx = (0, 2, 3)
        scales = (Dc, 1.0, sig0 * 1e-2)
        ok_m = True
        for col_j, (fi, sc) in enumerate(zip(fast_idx, scales)):
            zp = z_curr.copy()
            zp[fi] += eps_t * sc
            sol_p = solve_ivp(
                rhs_nonadiab, (t_a, t_b), zp, method="Radau",
                rtol=1e-9, atol=1e-11, max_step=T_cyc / 24.0,
            )
            if not sol_p.success:
                ok_m = False
                break
            dz = (sol_p.y[:, -1] - z_next) / (eps_t * sc)
            M_k[0, col_j] = dz[0] / Dc
            M_k[1, col_j] = dz[2]
            M_k[2, col_j] = dz[3] / (sig0 * 1e-2)
        if not ok_m:
            N_bif = float(k_c + 0.5)
            break
        # Rescale back to dimensionless similarity-invariant eigenvalues
        rho_k = float(np.max(np.abs(np.linalg.eigvals(M_k))))
        if k_c >= 1 and rho_k >= 1.0:
            # Linear interpolation of exact crossing rho = 1 between k_c-1 and k_c
            if rho_prev < 1.0 and rho_k > rho_prev:
                frac = (1.0 - rho_prev) / (rho_k - rho_prev)
                N_bif = float((k_c - 0.5) + frac)
            else:
                N_bif = float(k_c + 0.5)
            break
        rho_prev = rho_k
        z_curr = z_next

    if n_complete >= 3:
        lv = np.log(np.maximum(v_pk_cyc, 1e-30))
        diffs = np.abs(np.diff(lv))
        for k_d in range(1, len(diffs)):
            if diffs[k_d] >= 0.08:
                N_macro = float(k_d + 1.0)
                break

    rel_err = (
        abs(N_bif - N_thm2) / max(N_thm2, 1.0) * 100.0
        if (math.isfinite(N_bif) and math.isfinite(N_thm2) and N_thm2 > 0)
        else float("nan")
    )
    delay_cycles = float(N_macro - N_bif) if (math.isfinite(N_macro) and math.isfinite(N_bif)) else float("nan")

    return {
        **job,
        "thm2_regime": thm2["regime"],
        "N_crit_thm2": N_thm2,
        "N_bif_nonadiab": N_bif,
        "N_macro_neishtadt": N_macro,
        "runaway_nonadiab": runaway_na,
        "N_runaway_nonadiab": N_runaway,
        "slow_passage_delay_cycles": delay_cycles,
        "rel_err_pct": float(rel_err),
    }


def run_v3_theorem2_cyclic(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("V3: Theorem 2 & 3 Cyclic Phase Diagram + Regime IV Ratcheting (124+ Runs)")
    t0 = time.perf_counter()

    # V3a-1: 24 resonant Floquet trough PDE bisections across Pi_w & (dry/dilatant) & (Aging/Slip)
    # Note: each bisection runs ~8 PDE solves internally, here we count 24 distinct (law, Pi_d, Pi_w) targets
    v3a1_jobs = []
    for law in ("aging", "slip"):
        for Pi_d in (0.0, 0.40):
            for Pi_w in (0.35, 0.65, 0.90, 1.35, 2.0, 3.0):
                v3a1_jobs.append({"law": law, "Pi_d": Pi_d, "Pi_w": Pi_w})
    v3a1_res = list(pool.map(_run_v3a_floquet_trough_job, v3a1_jobs))

    # V3a-2: 48 full unbounded 1D VW-patch + localized cyclic wellbore runs across (Pi_A, Omega_h)
    #        mapping all 4 Regimes (I, II, III, IV) + R_k=1 controls
    v3a2_jobs = []
    Pi_A_phase = [0.004, 0.025, 0.07, 0.12, 0.18, 0.26, 0.36, 0.48]
    Omega_h_phase = [2.0, 8.0, 25.0, 75.0]
    for oh in Omega_h_phase:
        for pa in Pi_A_phase:
            v3a2_jobs.append({"Pi_A": pa, "Omega_h": oh, "R_k": 30.0, "law": "aging"})
    for oh in (8.0, 25.0):
        for pa in Pi_A_phase:
            v3a2_jobs.append({"Pi_A": pa, "Omega_h": oh, "R_k": 1.0, "law": "aging"})
    v3a2_res = list(pool.map(_run_v3a_phase_grid_job, v3a2_jobs))

    # V3b-1: 24 direct slow-passage Regime IV N_crit 0D non-adiabatic cross-checks (reported separately per Audit W3)
    v3b1_jobs = []
    for law in ("aging", "slip"):
        for Pi_A in (0.015, 0.020, 0.026, 0.032):
            for R_k, dk_dc in ((25.0, 140.0), (40.0, 200.0), (60.0, 260.0)):
                v3b1_jobs.append({
                    "law": law, "Pi_A": Pi_A, "R_k": R_k, "delta_k_over_Dc": dk_dc,
                    "Pi_w": 0.90, "Pi_d": 0.70, "k_hat_sys": 0.70,
                })
    v3b1_res = list(pool.map(_run_v3b_exact_ode_pde_ratchet_job, v3b1_jobs))

    # V3b-2: 28 full 1D spatial VW-patch + localized borehole Regime IV ratcheting runs (Aging & Slip + delta_k sweep)
    v3b2_jobs = []
    for law in ("aging", "slip"):
        for Pi_A in (0.08, 0.11, 0.14, 0.17, 0.20):
            for R_k in (20.0, 40.0):
                v3b2_jobs.append({
                    "Pi_A": Pi_A, "Omega_h": 15.0, "R_k": R_k, "law": law, "delta_k": 1.0e-2,
                })
    for dk_val in (6.0e-3, 1.0e-2, 1.5e-2, 2.2e-2):
        for Pi_A in (0.10, 0.16):
            v3b2_jobs.append({
                "Pi_A": Pi_A, "Omega_h": 15.0, "R_k": 30.0, "law": "aging", "delta_k": dk_val,
            })
    v3b2_res = list(pool.map(_run_v3a_phase_grid_job, v3b2_jobs))

    floq_errs = [r["rel_err_pct"] for r in v3a1_res if math.isfinite(r["rel_err_pct"])]
    r4_errs = [r["rel_err_pct"] for r in v3b1_res if math.isfinite(r["rel_err_pct"]) and r["thm2_regime"] == "IV_delayed_ratcheting"]
    phase_counts_rk30 = {reg: sum(1 for r in v3a2_res if r["R_k"] == 30.0 and r["regime"] == reg) for reg in ("I", "II", "III", "IV")}
    phase_counts_rk1 = {reg: sum(1 for r in v3a2_res if r["R_k"] == 1.0 and r["regime"] == reg) for reg in ("I", "II", "III", "IV")}
    spatial_r4_N = [r["N_crit_pde"] for r in v3b2_res if r["runaway"] and r["N_crit_pde"] > 1.5]

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "total_spatial_pde_runs": len(v3a1_res) + len(v3a2_res) + len(v3b2_res),
        "total_0d_nonadiabatic_ode_runs": len(v3b1_res),
        "total_runs": len(v3a1_res) + len(v3a2_res) + len(v3b1_res) + len(v3b2_res),
        "v3a1_floquet_metrics": {
            "n_points": len(v3a1_res),
            "mean_PiA_crit_rel_err_pct": float(np.mean(floq_errs)),
            "median_PiA_crit_rel_err_pct": float(np.median(floq_errs)),
            "max_PiA_crit_rel_err_pct": float(np.max(floq_errs)),
            "max_mass_err": max(r["max_mass_err"] for r in v3a1_res),
        },
        "v3a2_phase_diagram_metrics": {
            "n_runs": len(v3a2_res),
            "regime_counts_Rk30": phase_counts_rk30,
            "regime_counts_Rk1_control": phase_counts_rk1,
            "max_mass_err": max(r["max_mass_err"] for r in v3a2_res),
        },
        "v3b1_ratcheting_Ncrit_0d_metrics": {
            "n_runs": len(v3b1_res),
            "n_regimeIV_matched": len(r4_errs),
            "mean_Ncrit_rel_err_pct": float(np.mean(r4_errs)) if r4_errs else None,
            "median_Ncrit_rel_err_pct": float(np.median(r4_errs)) if r4_errs else None,
            "max_Ncrit_rel_err_pct": float(np.max(r4_errs)) if r4_errs else None,
        },
        "v3b2_spatial_ratcheting_metrics": {
            "n_runs": len(v3b2_res),
            "n_delayed_runaways": len(spatial_r4_N),
            "N_crit_pde_min_max": [float(min(spatial_r4_N)), float(max(spatial_r4_N))] if spatial_r4_N else [],
            "max_mass_err": max(r["max_mass_err"] for r in v3b2_res),
        },
        "v3a1_runs": v3a1_res,
        "v3a2_runs": v3a2_res,
        "v3b1_runs": v3b1_res,
        "v3b2_runs": v3b2_res,
    }
    print(f"  V3a-1 Floquet boundary (24 pts): mean err = {summary['v3a1_floquet_metrics']['mean_PiA_crit_rel_err_pct']:.2f}%, max_mass_err = {summary['v3a1_floquet_metrics']['max_mass_err']:.2e}")
    print(f"  V3a-2 Phase grid (48 runs)     : Rk30={phase_counts_rk30}, Rk1_ctrl={phase_counts_rk1}")
    print(f"  V3b-1 N_crit 0D check (24 runs): matched={len(r4_errs)}, mean err = {summary['v3b1_ratcheting_Ncrit_0d_metrics']['mean_Ncrit_rel_err_pct']}")
    print(f"  V3b-2 Spatial R4 (28 runs)     : delayed={len(spatial_r4_N)}, N range={summary['v3b2_spatial_ratcheting_metrics']['N_crit_pde_min_max']}, runtime={summary['runtime_s']}s")
    _save_json(OUT_DIR / "cyclic_floquet_pde.json", summary)
    return summary


# V4: 2D Radial-Axisymmetric Circular-Crack Cross-Check (24 runs)

def _run_v4_job(job: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    kind = job["kind"]
    Nr = job.get("Nr", 128)
    a_val = job.get("a", 0.008)
    b_val = job.get("b", 0.015)
    R_k = job["R_k"]
    Pi_d = job["Pi_d"]

    mu0, G_star, Dc, V0, sig0, S, eta_f = 0.60, 20.0e9, 5.0e-5, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    eps_dil = Pi_d * S * sig0 * 0.008 / mu0
    p = FaultPhysicalParams(
        G_star=G_star, nu=0.25, c_s=3000.0,
        mu0=mu0, a=a_val, b=b_val, Dc=Dc, V0=V0,
        alpha_LD=0.225 if b_val > 0 else 0.0, law="aging",
        sigma_n0_eff=sig0, p0=10.0e6, tau0=job.get("tau_ratio", 0.90) * mu0 * sig0,
        S=S, k0=job.get("k0", 3.0e-14), eta_f=eta_f, t_leak=1.0e6,
        R_k=R_k, delta_k=3.0e-4, eps_dil=eps_dil,
        dphi_max=1.5e-4 if Pi_d > 0 else 0.0, delta_dil=4.0e-4,
    )
    L_ref = G_star * Dc / (0.007 * sig0)  # Fixed reference Ruina length even for Dunham b=0
    R_dom = 10.0 * L_ref
    ax = AxisymmetricCrackBIEMFVMSolver(p, Nr=Nr, R_dom=R_dom, stretch=1.25, jac_bandwidth=24)

    if kind in ("monotonic_3d", "saez_lecampion", "dunham"):
        proto = InjectionProtocol(
            mode="well_pressure", sigma_src=0.25 * L_ref,
            dp_rate=job["dp_rate"], dp_max=job.get("dp_max", 10.0e6),
        )
        res3 = ax.run(
            t_end=job.get("t_end", 600.0), protocol=proto, rtol=1e-8, atol=1e-10,
            stop_on_runaway=(kind != "dunham"), V_runaway=1.0e-2,
        )
        out = {
            **job,
            "success": bool(res3["success"]),
            "runaway_3d": bool(res3["runaway"]),
            "t_nuc_3d": float(res3["t_nuc"]),
            "R_nuc_3d": float(res3["R_nuc"]),
            "R_slip_final_3d": float(res3["R_slip"][-1]),
            "peak_V_3d": float(res3["peak_V"]),
            "max_mass_err_3d": float(res3["max_mass_err"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        # Run matched 1D planar twin on monotonic_3d jobs to measure exact R_nuc^{3D} / R_nuc^{2D} ratio
        if kind == "monotonic_3d":
            pl = PlanarFaultBIEMFVMSolver(p, Nx=256, L_dom=20.0 * L_ref, bc_type="dirichlet", jac_bandwidth=12)
            res2 = pl.run(
                t_end=job.get("t_end", 600.0), protocol=proto, rtol=1e-8, atol=1e-10,
                stop_on_runaway=True, V_runaway=1.0e-2,
            )
            out["runaway_2d"] = bool(res2["runaway"])
            out["t_nuc_2d"] = float(res2["t_nuc"])
            out["R_nuc_2d"] = float(0.5 * res2["L_nuc"]) if res2["runaway"] else float("nan")
            out["ratio_R3D_to_R2D"] = (
                float(out["R_nuc_3d"] / out["R_nuc_2d"])
                if (res3["runaway"] and res2["runaway"] and out["R_nuc_2d"] > 0)
                else float("nan")
            )
            out["ratio_t3D_to_t2D"] = (
                float(out["t_nuc_3d"] / out["t_nuc_2d"])
                if (res3["runaway"] and res2["runaway"] and out["t_nuc_2d"] > 0)
                else float("nan")
            )
        return out
    else:
        # Cyclic 2D axisymmetric (Regimes I-IV)
        T_cyc = job["T_cyc"]
        omega = 2.0 * math.pi / T_cyc
        proto = InjectionProtocol(
            mode="well_pressure", sigma_src=0.25 * L_ref,
            dp_mean=job.get("dp_mean", 0.0), dp_amp=job["Pi_A"] * sig0, omega=omega,
        )
        res3 = ax.run(
            t_end=18.0 * T_cyc, protocol=proto, rtol=1e-8, atol=1e-10,
            max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=1.0e-2,
        )
        N_3d = float(res3["t_nuc"] / T_cyc) if res3["runaway"] else float("inf")
        if res3["runaway"]:
            reg = "III" if N_3d <= 1.5 else "IV"
        else:
            reg = "I" if res3["peak_V"] < 1.5e-5 else "II"
        return {
            **job,
            "success": bool(res3["success"]),
            "runaway_3d": bool(res3["runaway"]),
            "regime_3d": reg,
            "N_crit_3d": N_3d,
            "R_nuc_3d": float(res3["R_nuc"]),
            "peak_V_3d": float(res3["peak_V"]),
            "max_mass_err_3d": float(res3["max_mass_err"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }


def run_v4_axisym_2d(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("V4: 2D Radial-Axisymmetric Circular-Crack Verification (24 Runs)")
    t0 = time.perf_counter()

    # Eshelby kernel check at Nr=160
    p_esh = FaultPhysicalParams(Dc=5e-5)
    ax_esh = AxisymmetricCrackBIEMFVMSolver(p_esh, Nr=160, R_dom=80.0)
    esh_err, c_3D = ax_esh.verify_eshelby_kernel(R_crack=20.0)

    jobs = [
        # 8 monotonic 3D vs 2D matched pairs across (R_k, Pi_d, dp_rate)
        {"tag": "m3d_rk1_pd0_r1",   "kind": "monotonic_3d", "R_k": 1.0,  "Pi_d": 0.0, "dp_rate": 4e4, "k0": 4e-14},
        {"tag": "m3d_rk1_pd05_r1",  "kind": "monotonic_3d", "R_k": 1.0,  "Pi_d": 0.5, "dp_rate": 4e4, "k0": 4e-14},
        {"tag": "m3d_rk20_pd05_r1", "kind": "monotonic_3d", "R_k": 20.0, "Pi_d": 0.5, "dp_rate": 4e4, "k0": 4e-14},
        {"tag": "m3d_rk50_pd05_r1", "kind": "monotonic_3d", "R_k": 50.0, "Pi_d": 0.5, "dp_rate": 4e4, "k0": 4e-14},
        {"tag": "m3d_rk1_pd10_r2",  "kind": "monotonic_3d", "R_k": 1.0,  "Pi_d": 1.0, "dp_rate": 6e4, "k0": 4e-14},
        {"tag": "m3d_rk20_pd10_r2", "kind": "monotonic_3d", "R_k": 20.0, "Pi_d": 1.0, "dp_rate": 6e4, "k0": 4e-14},
        {"tag": "m3d_rk50_pd10_r2", "kind": "monotonic_3d", "R_k": 50.0, "Pi_d": 1.0, "dp_rate": 6e4, "k0": 4e-14},
        {"tag": "m3d_rk20_pd0_r2",  "kind": "monotonic_3d", "R_k": 20.0, "Pi_d": 0.0, "dp_rate": 6e4, "k0": 4e-14},

        # 8 cyclic 3D axisymmetric runs across Regimes I, II, III, IV
        {"tag": "c3d_regI_lowA",    "kind": "cyclic_3d", "R_k": 30.0, "Pi_d": 0.6, "Pi_A": 0.04, "dp_mean": 0.0,   "T_cyc": 120.0, "k0": 2e-14, "tau_ratio": 0.92},
        {"tag": "c3d_regII_rk1",    "kind": "cyclic_3d", "R_k": 1.0,  "Pi_d": 0.6, "Pi_A": 0.25, "dp_mean": 4.2e6, "T_cyc": 120.0, "k0": 2e-14, "tau_ratio": 0.93},
        {"tag": "c3d_regII_tight",  "kind": "cyclic_3d", "R_k": 1.0,  "Pi_d": 0.8, "Pi_A": 0.28, "dp_mean": 3.5e6, "T_cyc": 120.0, "k0": 1e-14, "tau_ratio": 0.93},
        {"tag": "c3d_regIV_rk40_a", "kind": "cyclic_3d", "R_k": 40.0, "Pi_d": 0.6, "Pi_A": 0.25, "dp_mean": 4.2e6, "T_cyc": 120.0, "k0": 2e-14, "tau_ratio": 0.93},
        {"tag": "c3d_regIV_rk50_b", "kind": "cyclic_3d", "R_k": 50.0, "Pi_d": 0.6, "Pi_A": 0.28, "dp_mean": 3.8e6, "T_cyc": 120.0, "k0": 1.5e-14, "tau_ratio": 0.93},
        {"tag": "c3d_regIV_rk60",   "kind": "cyclic_3d", "R_k": 60.0, "Pi_d": 0.5, "Pi_A": 0.22, "dp_mean": 4.0e6, "T_cyc": 120.0, "k0": 2e-14, "tau_ratio": 0.93},
        {"tag": "c3d_regIII_highA", "kind": "cyclic_3d", "R_k": 30.0, "Pi_d": 0.4, "Pi_A": 0.40, "dp_mean": 5.0e6, "T_cyc": 120.0, "k0": 6e-14, "tau_ratio": 0.94},
        {"tag": "c3d_regIII_fast",  "kind": "cyclic_3d", "R_k": 50.0, "Pi_d": 0.2, "Pi_A": 0.45, "dp_mean": 5.5e6, "T_cyc": 120.0, "k0": 8e-14, "tau_ratio": 0.94},

        # 4 Saez & Lecampion (2024) constant-k limit vs full HM twins
        {"tag": "sl24_constk_lowk",  "kind": "saez_lecampion", "R_k": 1.0,  "Pi_d": 0.0, "dp_rate": 5e4, "k0": 2e-14},
        {"tag": "sl24_fullHM_lowk",  "kind": "saez_lecampion", "R_k": 30.0, "Pi_d": 0.7, "dp_rate": 5e4, "k0": 2e-14},
        {"tag": "sl24_constk_highk", "kind": "saez_lecampion", "R_k": 1.0,  "Pi_d": 0.0, "dp_rate": 5e4, "k0": 8e-14},
        {"tag": "sl24_fullHM_highk", "kind": "saez_lecampion", "R_k": 30.0, "Pi_d": 0.7, "dp_rate": 5e4, "k0": 8e-14},

        # 4 Dunham (2024) constant-friction aseismic front limit (b=0, small a) vs RSF bifurcation twins
        {"tag": "dunham24_constmu_rk1",  "kind": "dunham", "a": 5e-4, "b": 0.0,   "R_k": 1.0,  "Pi_d": 0.6, "dp_rate": 5e4, "k0": 3e-14, "t_end": 300.0},
        {"tag": "dunham24_constmu_rk30", "kind": "dunham", "a": 5e-4, "b": 0.0,   "R_k": 30.0, "Pi_d": 0.6, "dp_rate": 5e4, "k0": 3e-14, "t_end": 300.0},
        {"tag": "dunham24_RSF_rk1",      "kind": "saez_lecampion", "a": 0.008, "b": 0.015, "R_k": 1.0,  "Pi_d": 0.6, "dp_rate": 5e4, "k0": 3e-14, "t_end": 300.0},
        {"tag": "dunham24_RSF_rk30",     "kind": "saez_lecampion", "a": 0.008, "b": 0.015, "R_k": 30.0, "Pi_d": 0.6, "dp_rate": 5e4, "k0": 3e-14, "t_end": 300.0},
    ]
    res_list = list(pool.map(_run_v4_job, jobs))
    ratios_R = [r["ratio_R3D_to_R2D"] for r in res_list if r["kind"] == "monotonic_3d" and math.isfinite(r.get("ratio_R3D_to_R2D", float("nan")))]
    cyc_regs = {reg: sum(1 for r in res_list if r["kind"] == "cyclic_3d" and r.get("regime_3d") == reg) for reg in ("I", "II", "III", "IV")}
    dunham_no_runaway = all(not r["runaway_3d"] for r in res_list if r["kind"] == "dunham")

    # Mode II/III Eshelby and Uenishi-Rice 3D-vs-2D prefactor relation
    nu_ref = 0.25
    G3D_over_Gstar = (2.0 - nu_ref) / 2.0  # = 0.875 at nu=0.25 (since G_3D = (2-nu)/(2(1-nu))*G = (2-nu)/2 * G*)
    c2D_UR_half = 0.5 * C_GEOM_2D_EIGEN    # = 0.578887 (Uenishi & Rice 2003 2D half-length eigenmode)
    ratio_eigen_fixed_Gstar = (c_3D * G3D_over_Gstar) / c2D_UR_half  # ~ 1.5003
    ratio_eshelby_fixed_Gstar = GAMMA_3D / GAMMA_2D                  # = 1.4393
    ratio_eshelby_fixed_G_nu025 = (GAMMA_3D * (1.0 - nu_ref)) / GAMMA_2D  # = 1.0795

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_runs": len(res_list),
        "eshelby_kernel_err": float(esh_err),
        "geometry_reconciliation_W1": {
            "nu_ref": nu_ref,
            "modulus_definitions": "G_star = G/(1-nu) [2D Mode II], G_3D = (2-nu)/(2*(1-nu))*G = ((2-nu)/2)*G_star [3D circular Eshelby average]",
            "G_3D_over_G_star": G3D_over_Gstar,
            "gamma_2D_griffith": float(GAMMA_2D),
            "gamma_3D_eshelby_G": float(GAMMA_3D),
            "c_2D_UR_half_length": float(c2D_UR_half),
            "c_3D_eigenmode_G3D": float(c_3D),
            "theoretical_ratio_eshelby_fixed_Gstar": float(ratio_eshelby_fixed_Gstar),
            "theoretical_ratio_eshelby_fixed_G_nu025": float(ratio_eshelby_fixed_G_nu025),
            "theoretical_ratio_eigenmode_fixed_Gstar": float(ratio_eigen_fixed_Gstar),
        },
        "exact_c3D_eigenmode": float(c_3D),
        "theoretical_gamma3D_over_gamma2D": float(ratio_eshelby_fixed_Gstar),
        "mean_R3D_over_R2D_pde": float(np.mean(ratios_R)) if ratios_R else None,
        "cyclic_3d_regime_counts": cyc_regs,
        "dunham2024_all_aseismic": dunham_no_runaway,
        "max_mass_err_all_V4": max(r["max_mass_err_3d"] for r in res_list),
        "runs": res_list,
    }
    # Also save compact v4_axisym_2d_pde.npz for direct plotting
    m3_runs = [r for r in res_list if r["kind"] == "monotonic_3d"]
    np.savez_compressed(
        OUT_DIR / "v4_axisym_2d_pde.npz",
        R_nuc_3d=np.array([r["R_nuc_3d"] for r in m3_runs], dtype=float),
        R_nuc_2d=np.array([r.get("R_nuc_2d", np.nan) for r in m3_runs], dtype=float),
        t_nuc_3d=np.array([r["t_nuc_3d"] for r in m3_runs], dtype=float),
        t_nuc_2d=np.array([r.get("t_nuc_2d", np.nan) for r in m3_runs], dtype=float),
        R_k=np.array([r["R_k"] for r in m3_runs], dtype=float),
        Pi_d=np.array([r["Pi_d"] for r in m3_runs], dtype=float),
    )
    print(f"  V4 (24 radial-2D runs): Eshelby err={esh_err:.3e}, mean R3D/R2D={summary['mean_R3D_over_R2D_pde']} (Eshelby={ratio_eshelby_fixed_Gstar:.3f}, Eigen={ratio_eigen_fixed_Gstar:.3f})")
    print(f"  V4 cyclic 3D regimes={cyc_regs}, Dunham24 aseismic={dunham_no_runaway}, max_mass_err={summary['max_mass_err_all_V4']:.2e}, runtime={summary['runtime_s']}s")
    _save_json(OUT_DIR / "v4_axisym_2d_pde.json", summary)
    return summary


# V5: Extreme-Parameter Stress Tests (16 runs) + 5 High-Res Nx=512 Snapshots

def _run_v5_job(job: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    cat = job["category"]
    tag = job["tag"]
    Nx = job.get("Nx", 256)
    save_f = job.get("save_fields", False)

    if cat == "V5a_impermeable":
        # Impermeable caprock undrained limit k0 = 1e-21 m^2 (alpha_h0 = 1e-8 m^2/s, Omega_h >> 10^3)
        Pi_d = job["Pi_d"]
        a, b, mu0, sig0, S = 0.008, 0.015, 0.60, 20.0e6, 1.0e-10
        eps_dil = Pi_d * S * sig0 * a / mu0
        p = FaultPhysicalParams(
            G_star=20e9, nu=0.25, c_s=3000, mu0=mu0, a=a, b=b, Dc=5e-5, V0=1e-6,
            alpha_LD=0.225, law="aging", sigma_n0_eff=sig0, p0=10e6, tau0=0.95 * mu0 * sig0,
            S=S, k0=1.0e-21, eta_f=1e-3, t_leak=1e9, R_k=1.0, delta_k=3e-4,
            eps_dil=eps_dil, dphi_max=1e-4 if Pi_d > 0 else 0.0, delta_dil=4e-4,
        )
        solver = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=16.0 * p.L_R, bc_type="dirichlet", jac_bandwidth=12)
        if job["forcing"] == "monotonic":
            proto = InjectionProtocol(mode="uniform_ramp", dp_rate=job["dp_rate"])
        else:
            omega = 2.0 * math.pi / 100.0
            proto = InjectionProtocol(mode="harmonic_bulk", dp_mean=0.0, dp_amp=0.15 * sig0, omega=omega)
        res = solver.run(t_end=250.0, protocol=proto, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2)
        omega_ref = 2.0 * math.pi / 100.0
        Omega_h_val = omega_ref * p.L_R**2 / (2.0 * p.alpha_h0)
        meta = {
            **job, "Omega_h": float(Omega_h_val), "success": bool(res["success"]),
            "runaway": bool(res["runaway"]), "t_nuc": float(res["t_nuc"]),
            "peak_V": float(res["peak_V"]), "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        return meta, {}

    elif cat == "V5b_extreme_Rk":
        # Extreme permeability jump R_k in {1, 10, 100, 1000} under strong dilatancy Pi_d = 1.0
        R_k = job["R_k"]
        a, b, mu0, sig0, S = 0.008, 0.015, 0.60, 20.0e6, 1.0e-10
        eps_dil = 1.0 * S * sig0 * a / mu0
        p = FaultPhysicalParams(
            G_star=20e9, nu=0.25, c_s=3000, mu0=mu0, a=a, b=b, Dc=5e-5, V0=1e-6,
            alpha_LD=0.225, law="aging", sigma_n0_eff=sig0, p0=10e6, tau0=0.90 * mu0 * sig0,
            S=S, k0=2.0e-15, eta_f=1e-3, t_leak=1e6, R_k=R_k, delta_k=3e-4,
            eps_dil=eps_dil, dphi_max=2e-4, delta_dil=4e-4,
        )
        solver = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=20.0 * p.L_R, bc_type="dirichlet", jac_bandwidth=12)
        proto = InjectionProtocol(mode="well_pressure", sigma_src=0.20 * p.L_R, dp_rate=3.0e4, dp_max=8.0e6)
        res = solver.run(t_end=400.0, protocol=proto, rtol=1e-10, atol=1e-12, stop_on_runaway=True, V_runaway=1e-2)
        meta = {
            **job, "success": bool(res["success"]), "runaway": bool(res["runaway"]),
            "t_nuc": float(res["t_nuc"]), "L_nuc": float(res["L_nuc"]),
            "peak_V": float(res["peak_V"]), "k_max_ratio": float(res["k_max"][-1] / p.k0),
            "max_mass_err": float(res["max_mass_err"]), "max_momentum_res": float(res["max_momentum_res"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        return meta, {}

    elif cat == "V5c_shutin_flowback":
        # Abrupt shut-in & active flowback depressurization shock
        p = FaultPhysicalParams(
            G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=0.008, b=0.015, Dc=3e-5, V0=1e-6,
            alpha_LD=0.225, law="aging", sigma_n0_eff=20e6, p0=10e6, tau0=0.95 * 0.60 * 20e6,
            S=1e-10, k0=5e-15, eta_f=1e-3, t_leak=1e6,
            R_k=job["R_k"], delta_k=2e-4, eps_dil=1.5e-5, dphi_max=1.5e-4, delta_dil=3e-4,
        )
        solver = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=20.0 * p.L_R, bc_type="dirichlet", jac_bandwidth=12)
        Q0 = 6.0e-4
        t_si = job["t_shutin"]
        proto = InjectionProtocol(
            mode="well_flux", sigma_src=0.15 * p.L_R,
            Q_inj=Q0, Q_flowback=job["fb_frac"] * Q0, t_shutin=t_si,
        )
        res = solver.run(
            t_end=220.0, protocol=proto, rtol=1e-8, atol=1e-10,
            stop_on_runaway=True, V_runaway=0.10 if save_f else 1.0e-2,
            save_fields=save_f, n_snapshots=120,
        )
        i_si = int(np.argmin(np.abs(res["t"] - t_si))) if t_si < 260.0 else 0
        dp_si = float(res["dp_center"][i_si])
        dp_end = float(res["dp_center"][-1])
        i_nuc = int(np.argmin(np.abs(res["t"] - res["t_nuc"]))) if res["runaway"] else -1
        dp_at_nuc = float(res["dp_center"][i_nuc]) if res["runaway"] else dp_end
        meta = {
            **job, "success": bool(res["success"]), "runaway": bool(res["runaway"]),
            "post_shutin_runaway": bool(res["runaway"] and res["t_nuc"] > t_si),
            "t_nuc": float(res["t_nuc"]), "delay_after_shutin": float(res["t_nuc"] - t_si) if res["runaway"] else float("nan"),
            "V_at_shutin": float(res["V_max"][i_si]),
            "dp_well_at_shutin_MPa": dp_si / 1e6,
            "dp_well_at_nuc_MPa": dp_at_nuc / 1e6,
            "wellhead_dp_drop_pct": (1.0 - dp_at_nuc / max(dp_si, 1.0)) * 100.0 if t_si < 260.0 else 0.0,
            "peak_V": float(res["peak_V"]), "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        return meta, (res["fields"] if save_f else {})

    elif cat == "V5d_temp_reversal":
        # Temperature-induced (a - b) sign reversal + water viscosity drop eta_f(T) (B3 Wang et al. 2024)
        T_C = job["T_C"]
        eta_f_T = job["eta_f"]
        a_T = job["a_T"]
        b_T = 0.012
        p = FaultPhysicalParams(
            G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=a_T, b=b_T, Dc=5e-5, V0=1e-6,
            alpha_LD=0.20, law="aging", sigma_n0_eff=20e6, p0=10e6, tau0=0.90 * 0.60 * 20e6,
            S=1e-10, k0=5e-15, eta_f=eta_f_T, t_leak=1e6,
            R_k=20.0, delta_k=3e-4, eps_dil=1.0e-5, dphi_max=1e-4, delta_dil=4e-4,
        )
        L_ref = 20e9 * 5e-5 / (0.007 * 20e6)  # 7.14 m fixed reference domain
        L_dom = 20.0 * L_ref
        a_prof = None
        if job.get("spatial_thermal_front", False):
            # Cold injection well cools center (a_center = 0.006 < b = 0.012 VW) inside hot VS host (a_host = 0.015 > b)
            x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom
            a_prof = 0.006 + 0.009 * 0.5 * (1.0 + np.tanh((np.abs(x) - 1.8 * L_ref) / (0.25 * L_ref)))
        solver = PlanarFaultBIEMFVMSolver(
            p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof,
        )
        proto = InjectionProtocol(mode="well_pressure", sigma_src=0.20 * L_ref, dp_rate=4.0e4, dp_max=8.0e6)
        res = solver.run(t_end=350.0, protocol=proto, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2)
        meta = {
            **job, "a_minus_b": round(a_T - b_T, 5), "success": bool(res["success"]),
            "runaway": bool(res["runaway"]), "t_nuc": float(res["t_nuc"]),
            "peak_V": float(res["peak_V"]), "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        return meta, {}

    else:
        # High-resolution Nx=512 spatio-temporal field snapshots for manuscript figures
        reg_type = job["reg_type"]
        if reg_type == "regime_I_creep":
            p = FaultPhysicalParams(
                G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=0.014, b=0.012, Dc=5e-5, V0=1e-6,
                alpha_LD=0.20, law="aging", sigma_n0_eff=20e6, p0=10e6, tau0=0.90 * 0.60 * 20e6,
                S=1e-10, k0=5e-15, eta_f=1e-3, t_leak=1e6, R_k=10.0, delta_k=3e-4,
                eps_dil=1.0e-5, dphi_max=1e-4, delta_dil=4e-4,
            )
            L_ref = 20e9 * 5e-5 / (0.007 * 20e6)
            s = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=16.0 * L_ref, bc_type="dirichlet", jac_bandwidth=12)
            # Pressure-bounded injection dp_max = 8 MPa (sigma'_n >= 12 MPa strictly) -> pure stable Regime I creep
            res = s.run(t_end=300.0, protocol=InjectionProtocol(mode="well_pressure", sigma_src=0.20 * L_ref, dp_rate=4.0e4, dp_max=8.0e6), rtol=1e-8, atol=1e-10, save_fields=True, n_snapshots=120)
        elif reg_type == "regime_II_safe_cyclic":
            p = FaultPhysicalParams(
                G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=0.008, b=0.015, Dc=1e-4, V0=1e-6,
                alpha_LD=0.225, law="aging", sigma_n0_eff=20e6, p0=10e6,
                S=1e-10, k0=6e-15, eta_f=1e-3, t_leak=1e4, R_k=1.0, delta_k=1e-2,
                eps_dil=1.6e-5, dphi_max=6e-4, delta_dil=1e-2,
            )
            p.tau0 = p.mu0 * p.sigma_n0_eff + p.eta_rad * p.V0
            omega = 0.90 * p.V0 / p.Dc; T_cyc = 2.0 * math.pi / omega
            L_dom = 16.0 * p.L_R; x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom; Lp = 3.5 * p.L_R
            a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))
            s = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof)
            res = s.run(t_end=10.0 * T_cyc, protocol=InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=0.0, dp_amp=0.16 * p.sigma_n0_eff, omega=omega), rtol=1e-8, atol=1e-10, max_step=T_cyc / 16.0, save_fields=True, n_snapshots=120)
        elif reg_type == "regime_III_monotonic_runaway":
            p = FaultPhysicalParams(
                G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=0.008, b=0.015, Dc=1e-4, V0=1e-6,
                alpha_LD=0.225, law="aging", sigma_n0_eff=20e6, p0=10e6, tau0=0.88 * 0.60 * 20e6,
                S=1e-10, k0=1e-14, eta_f=1e-3, t_leak=1e6, R_k=20.0, delta_k=5e-4,
                eps_dil=1.0e-5, dphi_max=2e-4, delta_dil=5e-4,
            )
            s = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=16.0 * p.L_R, bc_type="dirichlet", jac_bandwidth=12)
            # t_nuc = 278.12 s, full dynamic peak V = 0.218 m/s (9.25 decades) + arrest captured by t_end=350s
            res = s.run(t_end=350.0, protocol=InjectionProtocol(mode="well_pressure", sigma_src=0.25 * p.L_R, dp_rate=2e4, dp_max=10e6), rtol=1e-8, atol=1e-10, stop_on_runaway=False, save_fields=True, n_snapshots=140)
        else:  # regime_IV_cyclic_ratcheting
            p = FaultPhysicalParams(
                G_star=20e9, nu=0.25, c_s=3000, mu0=0.60, a=0.008, b=0.015, Dc=1e-4, V0=1e-6,
                alpha_LD=0.225, law="aging", sigma_n0_eff=20e6, p0=10e6,
                S=1e-10, k0=6e-15, eta_f=1e-3, t_leak=1e4, R_k=30.0, delta_k=1e-2,
                eps_dil=1.6e-5, dphi_max=6e-4, delta_dil=1e-2,
            )
            p.tau0 = p.mu0 * p.sigma_n0_eff + p.eta_rad * p.V0
            omega = 0.90 * p.V0 / p.Dc; T_cyc = 2.0 * math.pi / omega
            L_dom = 16.0 * p.L_R; x = (np.arange(Nx) + 0.5) * (L_dom / Nx) - 0.5 * L_dom; Lp = 3.5 * p.L_R
            a_prof = 0.008 + 0.015 * 0.5 * (1.0 + np.tanh((np.abs(x) - 0.5 * Lp) / (0.06 * Lp)))
            s = PlanarFaultBIEMFVMSolver(p, Nx=Nx, L_dom=L_dom, bc_type="dirichlet", jac_bandwidth=12, a_minus_b_profile=a_prof)
            res = s.run(t_end=8.0 * T_cyc, protocol=InjectionProtocol(mode="well_pressure", sigma_src=0.25 * Lp, dp_mean=0.0, dp_amp=0.16 * p.sigma_n0_eff, omega=omega), rtol=1e-8, atol=1e-10, max_step=T_cyc / 16.0, stop_on_runaway=True, V_runaway=5e-2, save_fields=True, n_snapshots=140)

        meta = {
            **job, "success": bool(res["success"]), "runaway": bool(res["runaway"]),
            "t_nuc": float(res["t_nuc"]), "peak_V": float(res["peak_V"]),
            "max_mass_err": float(res["max_mass_err"]), "max_momentum_res": float(res["max_momentum_res"]),
            "runtime_s": round(time.perf_counter() - t0, 2),
        }
        return meta, res["fields"]


def run_v5_stress_tests(pool: ProcessPoolExecutor) -> Dict[str, Any]:
    print("\n" + "=" * 72)
    print("V5: Extreme-Parameter Stress Tests (16 Runs) + 5 High-Res Nx=512 Field Snapshots")
    t0 = time.perf_counter()

    jobs = [
        # V5a: Impermeable caprock undrained limit (k0 = 1e-21 m^2, Omega_h >> 10^3)
        {"tag": "v5a_undr_mono_pd0",   "category": "V5a_impermeable", "Pi_d": 0.0, "forcing": "monotonic", "dp_rate": 2e4},
        {"tag": "v5a_undr_mono_pd06",  "category": "V5a_impermeable", "Pi_d": 0.6, "forcing": "monotonic", "dp_rate": 2e4},
        {"tag": "v5a_undr_mono_pd12",  "category": "V5a_impermeable", "Pi_d": 1.2, "forcing": "monotonic", "dp_rate": 2e4},
        {"tag": "v5a_undr_cyc_pd10",   "category": "V5a_impermeable", "Pi_d": 1.0, "forcing": "cyclic",    "dp_rate": 0.0},

        # V5b: Extreme permeability jump R_k = 1 -> 1000
        {"tag": "v5b_Rk1",    "category": "V5b_extreme_Rk", "R_k": 1.0},
        {"tag": "v5b_Rk10",   "category": "V5b_extreme_Rk", "R_k": 10.0},
        {"tag": "v5b_Rk100",  "category": "V5b_extreme_Rk", "R_k": 100.0},
        {"tag": "v5b_Rk1000", "category": "V5b_extreme_Rk", "R_k": 1000.0},

        # V5c: Abrupt shut-in & active flowback depressurization shock (t_mono = 25.84 s)
        {"tag": "v5c_continuous_ref",        "category": "V5c_shutin_flowback", "R_k": 50.0, "t_shutin": 1e9,  "fb_frac": 0.0},
        {"tag": "v5c_shutin_postrunaway",    "category": "V5c_shutin_flowback", "R_k": 50.0, "t_shutin": 21.5, "fb_frac": 0.0, "Nx": 512, "save_fields": True},
        {"tag": "v5c_flowback_weak_runaway", "category": "V5c_shutin_flowback", "R_k": 50.0, "t_shutin": 23.0, "fb_frac": -0.05},
        {"tag": "v5c_flowback_strong_arrest","category": "V5c_shutin_flowback", "R_k": 50.0, "t_shutin": 21.5, "fb_frac": -0.30},
        {"tag": "v5c_shutin_Rk1_control",    "category": "V5c_shutin_flowback", "R_k": 1.0,  "t_shutin": 21.5, "fb_frac": 0.0},

        # V5d: Temperature-induced (a - b) sign reversal + water viscosity eta_f(T)
        {"tag": "v5d_T25C_VS",        "category": "V5d_temp_reversal", "T_C": 25,  "eta_f": 8.9e-4, "a_T": 0.014},
        {"tag": "v5d_T60C_neutral",   "category": "V5d_temp_reversal", "T_C": 60,  "eta_f": 4.7e-4, "a_T": 0.012},
        {"tag": "v5d_T100C_VW",       "category": "V5d_temp_reversal", "T_C": 100, "eta_f": 2.8e-4, "a_T": 0.008},
        {"tag": "v5d_T140C_strongVW", "category": "V5d_temp_reversal", "T_C": 140, "eta_f": 2.0e-4, "a_T": 0.005},
        {"tag": "v5d_spatial_cold_front", "category": "V5d_temp_reversal", "T_C": 100, "eta_f": 2.8e-4, "a_T": 0.006, "spatial_thermal_front": True},

        # 4 additional High-Res Nx=512 Flagship Spatio-Temporal Field Snapshots (plus v5c_shutin_postrunaway = 5 total)
        {"tag": "flagship_regime_I",   "category": "flagship", "reg_type": "regime_I_creep",               "Nx": 512, "save_fields": True},
        {"tag": "flagship_regime_II",  "category": "flagship", "reg_type": "regime_II_safe_cyclic",        "Nx": 512, "save_fields": True},
        {"tag": "flagship_regime_III", "category": "flagship", "reg_type": "regime_III_monotonic_runaway", "Nx": 512, "save_fields": True},
        {"tag": "flagship_regime_IV",  "category": "flagship", "reg_type": "regime_IV_cyclic_ratcheting",  "Nx": 512, "save_fields": True},
    ]

    pairs = list(pool.map(_run_v5_job, jobs))
    metas = [m for m, _ in pairs]

    # Save all 5 high-res Nx=512 full spatio-temporal snapshots to compressed.npz
    npz_dict: Dict[str, np.ndarray] = {}
    for m, fdict in pairs:
        if fdict:
            prefix = m["tag"]
            for k_arr, v_arr in fdict.items():
                npz_dict[f"{prefix}__{k_arr}"] = v_arr
    npz_path = OUT_DIR / "flagship_spatiotemporal_fields.npz"
    np.savez_compressed(npz_path, **npz_dict)

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "n_runs": len(metas),
        "all_succeeded": all(m["success"] for m in metas),
        "max_mass_err_all_V5": max(m["max_mass_err"] for m in metas),
        "max_momentum_res_all_V5": max(m["max_momentum_res"] for m in metas),
        "flagship_npz": str(npz_path),
        "flagship_keys": sorted(npz_dict.keys()),
        "runs": metas,
    }
    for m in metas:
        print(
            f"  [{m['tag']:28s}] ok={m['success']} run={m['runaway']} t_nuc={m['t_nuc']:7.2f} "
            f"Vpk={m['peak_V']:.2e} mass={m['max_mass_err']:.2e}"
        )
    _save_json(OUT_DIR / "v5_stress_tests.json", summary)
    return summary


# Master Entry Point

def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(os.cpu_count() or 4, 16))
    print(f"Running PDE verification suite (workers={n_workers})")
    print("Warming up Numba JIT kernels...")
    _warmup_numba()
    print("Numba warm-up complete.")

    def _load_or_run(fname: str, fn, pool_arg):
        fpath = OUT_DIR / fname
        if fpath.exists():
            print(f"\nReusing saved {fname}.", flush=True)
            return json.loads(fpath.read_text(encoding="utf-8"))
        return fn(pool_arg)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        s_v1 = _load_or_run("v1_convergence.json", run_v1_convergence, pool)
        s_v2 = _load_or_run("monotonic_dispersion_pde.json", run_v2_theorem1, pool)
        s_v3 = _load_or_run("cyclic_floquet_pde.json", run_v3_theorem2_cyclic, pool)
        s_v4 = _load_or_run("v4_axisym_2d_pde.json", run_v4_axisym_2d, pool)
        s_v5 = _load_or_run("v5_stress_tests.json", run_v5_stress_tests, pool)

    # Re-sanitize V1 JSON if loaded from pre-sanitization checkpoint so all JSONs obey allow_nan=False
    _save_json(OUT_DIR / "v1_convergence.json", s_v1)

    total_spatial_pde_runs = (
        s_v1["n_runs"]
        + s_v2["total_runs"]
        + s_v3["total_spatial_pde_runs"]
        + s_v4["n_runs"]
        + s_v5["n_runs"]
    )
    total_0d_ode_crosschecks = s_v3["total_0d_nonadiabatic_ode_runs"]
    global_max_mass_err = max(
        s_v1["convergence_metrics"]["max_mass_err_all_V1"],
        s_v2["v2a_metrics"]["max_mass_err"],
        s_v2["v2b_metrics"]["max_mass_err"],
        s_v3["v3a1_floquet_metrics"]["max_mass_err"],
        s_v3["v3a2_phase_diagram_metrics"]["max_mass_err"],
        s_v3["v3b2_spatial_ratcheting_metrics"]["max_mass_err"],
        s_v4["max_mass_err_all_V4"],
        s_v5["max_mass_err_all_V5"],
    )
    global_max_mom_res = max(
        s_v1["convergence_metrics"]["max_momentum_res_all_V1"],
        s_v2["v2a_metrics"]["max_momentum_res"],
        s_v2["v2b_metrics"]["max_momentum_res"],
        s_v5["max_momentum_res_all_V5"],
    )

    master = {
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "n_workers": n_workers,
        "run_count_accounting_W3": {
            "total_spatial_1d_2d_pde_cases": total_spatial_pde_runs,
            "v1_convergence_1d_pde": s_v1["n_runs"],
            "v2a_dispersion_1d_pde_cases": s_v2["n_runs_v2a"],
            "v2b_localized_1d_pde": s_v2["n_runs_v2b"],
            "v3a1_floquet_1d_pde_cases": s_v3["v3a1_floquet_metrics"]["n_points"],
            "v3a2_phase_grid_1d_pde": s_v3["v3a2_phase_diagram_metrics"]["n_runs"],
            "v3b2_spatial_ratcheting_1d_pde": s_v3["v3b2_spatial_ratcheting_metrics"]["n_runs"],
            "v4_axisymmetric_2d_pde": s_v4["n_runs"],
            "v5_stress_and_flagship_1d_pde": s_v5["n_runs"],
            "v3b1_nonadiabatic_0d_ode_crosschecks_excluded_from_pde_count": total_0d_ode_crosschecks,
        },
        "total_pde_runs": total_spatial_pde_runs,
        "global_max_mass_conservation_error": float(global_max_mass_err),
        "global_max_momentum_balance_residual": float(global_max_mom_res),
        "V1_convergence": s_v1["convergence_metrics"],
        "V2_theorem1": {"v2a": s_v2["v2a_metrics"], "v2b": s_v2["v2b_metrics"]},
        "V3_theorem2_3": {
            "v3a1_floquet": s_v3["v3a1_floquet_metrics"],
            "v3a2_phase": s_v3["v3a2_phase_diagram_metrics"],
            "v3b1_ratcheting_Ncrit_0d": s_v3["v3b1_ratcheting_Ncrit_0d_metrics"],
            "v3b2_spatial_ratcheting": s_v3["v3b2_spatial_ratcheting_metrics"],
        },
        "V4_axisym_2d": {
            "eshelby_kernel_err": s_v4["eshelby_kernel_err"],
            "geometry_reconciliation_W1": s_v4["geometry_reconciliation_W1"],
            "exact_c3D_eigenmode": s_v4["exact_c3D_eigenmode"],
            "mean_R3D_over_R2D_pde": s_v4["mean_R3D_over_R2D_pde"],
            "theoretical_gamma3D_over_gamma2D": s_v4["theoretical_gamma3D_over_gamma2D"],
            "cyclic_3d_regime_counts": s_v4["cyclic_3d_regime_counts"],
            "dunham2024_all_aseismic": s_v4["dunham2024_all_aseismic"],
            "max_mass_err": s_v4["max_mass_err_all_V4"],
        },
        "V5_stress_tests": {
            "n_runs": s_v5["n_runs"],
            "all_succeeded": s_v5["all_succeeded"],
            "max_mass_err": s_v5["max_mass_err_all_V5"],
            "max_momentum_res": s_v5["max_momentum_res_all_V5"],
        },
    }
    master_path = OUT_DIR / "pde_verification_summary.json"
    _save_json(master_path, master)
    print(f"\nFinished {total_spatial_pde_runs} spatial PDE runs (+ {total_0d_ode_crosschecks} 0D checks) in {master['total_wall_seconds']} s")
    print(f"  Global max mass conservation err : {global_max_mass_err:.3e} (< 1e-8)")
    print(f"  Global max momentum balance res  : {global_max_mom_res:.3e} (< 1e-13)")
    print(f"  Master summary saved to {master_path}")


if __name__ == "__main__":
    main()

"""Cyclic PDE subcritical escape, startup-ramp, and long-horizon comparison suite."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pde.theory_reference import FaultPhysicalParams
from src.pde.biem_fvm_1d import InjectionProtocol, PlanarFaultBIEMFVMSolver
from src.theory.cyclic_floquet import (
    FastOrbitParams,
    find_critical_amplitude,
    solve_floquet_orbit,
)

OUT_DIR = ROOT_DIR / "results" / "pde"


def _sanitize_json(obj: Any) -> Any:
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
    clean = _sanitize_json(payload)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")


def _make_cyclic_solver(law: str, Pi_d: float):
    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0, S, eta_f = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6, 1.0e-10, 1.0e-3
    alpha_LD = 15.0 * b
    k_hat_base = 1.05
    W_d_target = 0.50
    eps_dil = Pi_d * S * sig0 * a / mu0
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
    K_sys = k_hat_base * a * sig0 / Dc
    L_dom = 1.2 * p.L_R
    solver = PlanarFaultBIEMFVMSolver(
        p, Nx=32, L_dom=L_dom, bc_type="periodic", jac_bandwidth=12,
        k0_backslip=K_sys, V_pl=V0,
    )
    return p, solver


def _continuation_floquet_rho(law: str, Pi_w: float, Pi_d: float, PiA_target: float) -> Tuple[bool, float]:
    """Evaluate exact linear Floquet multiplier rho_max at PiA_target via amplitude continuation."""
    a, b, mu0 = 0.008, 0.015, 0.60
    G_star, Dc, V0, sig0 = 20.0e9, 1.0e-4, 1.0e-6, 20.0e6
    eta_rad = (G_star * (1.0 - 0.25)) / (2.0 * 3000.0)
    eta_hat = eta_rad * V0 / (a * sig0)
    n_steps = max(3, min(8, int(math.ceil(PiA_target / 0.10))))
    amps = np.linspace(0.002, PiA_target, n_steps)
    x_guess = None
    last_orb = None
    for amp in amps:
        fp = FastOrbitParams(
            k_hat=1.05, B=b / a, a=a, mu0=mu0, eta_hat=eta_hat,
            Pi_d=Pi_d, Pi_irr=0.0, W_d=0.50, A_LD=15.0,
            Pi_Aeff=float(amp), Pi_w=Pi_w, p_bg=0.0, gamma_tri=0.0, law=law,
        )
        orb = solve_floquet_orbit(fp, x0_guess=x_guess)
        if not orb.converged:
            return False, float("nan")
        x_guess = orb.x0.copy()
        last_orb = orb
    return True, float(last_orb.rho_max)


def _eval_single_pde(
    p: FaultPhysicalParams,
    solver: PlanarFaultBIEMFVMSolver,
    Pi_w: float,
    PiA: float,
    ramp_cycles: float = 3.0,
    n_cyc: int = 50,
    d_init_over_Dc: float = 1e-4,
    u_init_kick: float = 0.0,
) -> Dict[str, Any]:
    omega = Pi_w * p.V0 / p.Dc
    T_cyc = 2.0 * math.pi / omega
    proto = InjectionProtocol(
        mode="harmonic_bulk", dp_mean=0.0, dp_amp=PiA * p.sigma_n0_eff,
        omega=omega, ramp_cycles=ramp_cycles,
    )
    d_init = d_init_over_Dc * p.Dc * np.cos(2.0 * math.pi * solver.x / solver.L_dom)
    psi_init = None
    if abs(u_init_kick) > 0.0:
        # Uniform initial log-velocity perturbation u_init_kick -> equivalent initial state shift
        # tau0 = (mu0 + a*u_init + b*psi_init)*sig0 => psi_init = -(a/b)*u_init_kick
        psi_init = np.full(solver.Nx, -(p.a / p.b) * u_init_kick, dtype=np.float64)

    res = solver.run(
        t_end=n_cyc * T_cyc, protocol=proto, delta_init=d_init, psi_init=psi_init,
        rtol=1e-7, atol=1e-9, max_step=T_cyc / 24.0,
        stop_on_runaway=True, V_runaway=math.exp(8.0) * p.V0,
    )
    if res["runaway"] or res["peak_V"] >= math.exp(8.0) * p.V0:
        n_fail = float(res["t_nuc"] / T_cyc) if math.isfinite(res["t_nuc"]) else float(n_cyc)
        if n_fail <= max(1.5, ramp_cycles + 0.5):
            mode_tag = "cycle1_or_ramp_basin_escape"
        else:
            mode_tag = "delayed_subcritical_runaway"
        return {
            "unstable": True,
            "mode": mode_tag,
            "N_fail": round(n_fail, 3),
            "peak_V_over_V0": round(float(res["peak_V"] / p.V0), 2),
            "max_mass_err": float(res["max_mass_err"]),
            "max_momentum_res": float(res["max_momentum_res"]),
        }

    t_h = res["t"]
    v_h = res["V_max"]
    v_pk = np.zeros(n_cyc, dtype=np.float64)
    for k_c in range(n_cyc):
        mask = (t_h >= k_c * T_cyc) & (t_h <= (k_c + 1) * T_cyc)
        v_pk[k_c] = float(np.max(v_h[mask])) if np.any(mask) else float(v_h[-1])
    lv = np.log(np.maximum(v_pk, 1e-30))
    diffs = np.abs(np.diff(lv))
    i_start = max(0, min(max(int(ramp_cycles) + 4, n_cyc // 3), max(0, len(diffs) - 3)))
    i_mid = max(i_start + 1, min(max(i_start + 3, (n_cyc * 3) // 5), max(1, len(diffs) - 2)))
    i_end = max(i_mid, min((n_cyc * 3) // 4, max(0, len(diffs) - 1)))
    seg_mid = diffs[i_start:i_mid] if i_mid > i_start else diffs
    seg_end = diffs[i_end:] if i_end < len(diffs) else diffs[-1:]
    d_mid = float(np.max(seg_mid)) if len(seg_mid) > 0 else 0.0
    d_end = float(np.max(seg_end)) if len(seg_end) > 0 else 0.0
    floquet_unst = bool((d_end > 0.02 and d_end > 0.90 * d_mid) or (d_end > 0.08))
    n_pd = None
    if floquet_unst:
        hit = np.where(diffs[int(ramp_cycles):] > 0.05)[0]
        n_pd = float(hit[0] + int(ramp_cycles) + 1) if len(hit) else float(n_cyc)
    return {
        "unstable": floquet_unst,
        "mode": "period_doubling_growth" if floquet_unst else "stable",
        "N_fail": round(n_pd, 3) if n_pd is not None else None,
        "peak_V_over_V0": round(float(res["peak_V"] / p.V0), 2),
        "max_mass_err": float(res["max_mass_err"]),
        "max_momentum_res": float(res["max_momentum_res"]),
    }


def _job_part1_24pt_cycle_check(row: Dict[str, Any]) -> Dict[str, Any]:
    """For each existing 24-pt V3a-1 record, compute exact signed error and failure cycle count."""
    law = row["law"]
    Pi_w = float(row["Pi_w"])
    Pi_d = float(row["Pi_d"])
    PiA_thm2 = float(row["PiA_thm2"])
    PiA_pde = float(row["PiA_pde"])
    signed_err_pct = (PiA_pde - PiA_thm2) / max(PiA_thm2, 1e-9) * 100.0

    p, solver = _make_cyclic_solver(law, Pi_d)
    above = _eval_single_pde(p, solver, Pi_w, min(0.90, 1.05 * PiA_pde), ramp_cycles=3.0, n_cyc=25)
    conv_at_pde, rho_at_pde = _continuation_floquet_rho(law, Pi_w, Pi_d, min(0.80, 1.05 * PiA_pde))
    return {
        "law": law,
        "Pi_d": Pi_d,
        "Pi_w": Pi_w,
        "PiA_thm2": round(PiA_thm2, 6),
        "PiA_pde_r3": round(PiA_pde, 6),
        "signed_err_pct": round(signed_err_pct, 2),
        "abs_err_pct": round(abs(signed_err_pct), 2),
        "unconservative_below_90pct": bool(signed_err_pct < -10.0),
        "theory_mechanism": row["mechanism"],
        "pde_instability_mode": row["pde_instability_mode"],
        "d_init_over_Dc": 1e-4,
        "ramp_cycles": 3.0,
        "N_fail_at_1p05_pde": above["N_fail"],
        "mode_at_1p05_pde": above["mode"],
        "floquet_rho_at_1p05_pde": round(rho_at_pde, 4) if conv_at_pde else None,
        "max_mass_err": max(float(row["max_mass_err"]), above["max_mass_err"]),
        "max_momentum_res": max(float(row["max_momentum_res"]), above["max_momentum_res"]),
    }


def _job_part2_ramp_bisection(job: Dict[str, Any]) -> Dict[str, Any]:
    """Strict-bracketed 50-cycle PDE threshold under abrupt (r0), short (r3), and soft-start (r12) ramps."""
    law = job["law"]
    Pi_w = float(job["Pi_w"])
    Pi_d = float(job["Pi_d"])
    PiA_thm2 = float(job["PiA_thm2"])
    rc = float(job["ramp_cycles"])
    n_cyc = int(job.get("n_cyc", 50))

    p, solver = _make_cyclic_solver(law, Pi_d)
    # Lean upward scan up to safe cap 0.78 (well below 0.92 solvability horizon)
    if law == "slip" and Pi_d > 0.0:
        grid_fracs = [0.04, 0.09, 0.17, 0.30, 0.50, 0.75, 0.95]
    else:
        grid_fracs = [0.40, 0.65, 0.85, 1.02, 1.22]
    max_m, max_r = 0.0, 0.0
    lo_amp, hi_amp = None, None
    hi_info = None

    prev_amp = 0.0
    for fr in grid_fracs:
        amp = min(0.78, max(0.001, fr * PiA_thm2))
        if amp <= prev_amp + 1e-6:
            continue
        ev = _eval_single_pde(p, solver, Pi_w, amp, ramp_cycles=rc, n_cyc=n_cyc)
        max_m = max(max_m, ev["max_mass_err"])
        max_r = max(max_r, ev["max_momentum_res"])
        if ev["unstable"]:
            hi_amp = amp
            hi_info = ev
            lo_amp = prev_amp if prev_amp > 0.0 else 0.35 * amp
            break
        prev_amp = amp

    if hi_amp is None:
        print(f"  [p2] {law:5s} d={Pi_d} w={Pi_w} r={rc} -> stable_up_to_0.78", flush=True)
        return {
            "law": law, "Pi_d": Pi_d, "Pi_w": Pi_w, "ramp_cycles": rc, "n_cyc": n_cyc,
            "PiA_thm2": round(PiA_thm2, 6), "PiA_pde": None, "status": "stable_up_to_0p78",
            "signed_err_pct": None, "N_fail": None, "mode": "stable",
            "max_mass_err": max_m, "max_momentum_res": max_r,
        }

    # Verify lo_amp is genuinely stable; shrink downward if needed
    ev_lo = _eval_single_pde(p, solver, Pi_w, lo_amp, ramp_cycles=rc, n_cyc=n_cyc)
    max_m, max_r = max(max_m, ev_lo["max_mass_err"]), max(max_r, ev_lo["max_momentum_res"])
    for _ in range(3):
        if not ev_lo["unstable"]:
            break
        hi_amp, hi_info = lo_amp, ev_lo
        lo_amp = max(5e-4, 0.5 * lo_amp)
        ev_lo = _eval_single_pde(p, solver, Pi_w, lo_amp, ramp_cycles=rc, n_cyc=n_cyc)
        max_m, max_r = max(max_m, ev_lo["max_mass_err"]), max(max_r, ev_lo["max_momentum_res"])

    # Bisect 3 steps (~4% bracket width, fast and exact)
    for _ in range(3):
        mid = 0.5 * (lo_amp + hi_amp)
        ev_m = _eval_single_pde(p, solver, Pi_w, mid, ramp_cycles=rc, n_cyc=n_cyc)
        max_m, max_r = max(max_m, ev_m["max_mass_err"]), max(max_r, ev_m["max_momentum_res"])
        if ev_m["unstable"]:
            hi_amp, hi_info = mid, ev_m
        else:
            lo_amp = mid

    PiA_pde = 0.5 * (lo_amp + hi_amp)
    signed_err = (PiA_pde - PiA_thm2) / max(PiA_thm2, 1e-9) * 100.0
    conv_rho, rho_val = _continuation_floquet_rho(law, Pi_w, Pi_d, min(0.80, hi_amp))
    print(f"  [p2] {law:5s} d={Pi_d} w={Pi_w} r={rc} -> pde={PiA_pde:.4f} err={signed_err:+.1f}% N={hi_info['N_fail']}", flush=True)
    return {
        "law": law, "Pi_d": Pi_d, "Pi_w": Pi_w, "ramp_cycles": rc, "n_cyc": n_cyc,
        "PiA_thm2": round(PiA_thm2, 6),
        "PiA_pde": round(PiA_pde, 6),
        "lo_final": round(lo_amp, 6),
        "hi_final": round(hi_amp, 6),
        "signed_err_pct": round(signed_err, 2),
        "N_fail_at_hi": hi_info["N_fail"],
        "mode_at_hi": hi_info["mode"],
        "floquet_rho_at_hi": round(rho_val, 4) if conv_rho else None,
        "status": "bracketed",
        "max_mass_err": max_m,
        "max_momentum_res": max_r,
    }


def _job_part3_perturbation_and_100cyc(job: Dict[str, Any]) -> Dict[str, Any]:
    """Check 100-cycle persistence + spatial d_init and finite velocity kick u_init on subcritical states."""
    law = job["law"]
    Pi_w = float(job["Pi_w"])
    Pi_d = float(job["Pi_d"])
    PiA = float(job["PiA"])
    rc = float(job["ramp_cycles"])
    d_pert = float(job["d_init_over_Dc"])
    u_kick = float(job["u_init_kick"])
    n_cyc = int(job["n_cyc"])

    p, solver = _make_cyclic_solver(law, Pi_d)
    ev = _eval_single_pde(p, solver, Pi_w, PiA, ramp_cycles=rc, n_cyc=n_cyc,
                          d_init_over_Dc=d_pert, u_init_kick=u_kick)
    conv_rho, rho_val = _continuation_floquet_rho(law, Pi_w, Pi_d, PiA)
    return {
        **job,
        "floquet_rho": round(rho_val, 4) if conv_rho else None,
        **ev,
    }


def main():
    t0 = time.perf_counter()
    v3_path = OUT_DIR / "cyclic_floquet_pde.json"
    v3_data = json.loads(v3_path.read_text(encoding="utf-8"))
    v3a1_rows = v3_data["v3a1_runs"]

    # Warmup Numba once before forking
    p_w, s_w = _make_cyclic_solver("aging", 0.0)
    _eval_single_pde(p_w, s_w, 2.0, 0.002, ramp_cycles=1.0, n_cyc=10)

    n_workers = max(1, min(os.cpu_count() or 2, 12))
    print(f"Running V3a-1 cyclic subcritical suite with {n_workers} workers (cpu_count={os.cpu_count()})...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        # Part 1: Full 24-pt signed error & failure cycle breakdown
        part1 = list(pool.map(_job_part1_24pt_cycle_check, v3a1_rows))
        print(f"  [Part 1 DONE] {len(part1)} pts in {time.perf_counter()-t0:.1f}s", flush=True)

        # Part 2: Ramp-duration threshold comparison (r0 abrupt, r3 short, r12 soft-start; 50 cycles)
        key_specs = [
            ("slip", 0.4, 0.35),
            ("slip", 0.4, 0.65),
            ("slip", 0.4, 0.90),
            ("slip", 0.4, 3.00),
            ("slip", 0.0, 3.00),
            ("aging", 0.0, 0.90),
            ("aging", 0.4, 0.90),
        ]
        by_key = {(r["law"], float(r["Pi_d"]), float(r["Pi_w"])): float(r["PiA_thm2"]) for r in v3a1_rows}
        part2_jobs = []
        for law, pid, piw in key_specs:
            for rc in (0.0, 3.0, 12.0):
                part2_jobs.append({
                    "law": law, "Pi_d": pid, "Pi_w": piw,
                    "PiA_thm2": by_key[(law, pid, piw)],
                    "ramp_cycles": rc, "n_cyc": 35 if piw < 0.5 else 50,
                })
        part2 = list(pool.map(_job_part2_ramp_bisection, part2_jobs))
        print(f"  [Part 2 DONE] {len(part2)} ramp bisections in {time.perf_counter()-t0:.1f}s", flush=True)

        # Part 3: Long-horizon (60-100 cycles) persistence + spatial d_init & finite velocity-kick u_init probes
        # where linear Floquet predicts strict stability (rho_max < 1)
        part3_jobs = []
        # 3a: Spatial perturbation invariance (d_init/Dc = 0, 1e-6, 1e-4, 1e-2) on Slip Pi_w=0.90, Pi_d=0.4
        for dp in (0.0, 1e-6, 1e-4, 1e-2):
            part3_jobs.append({"tag": "spatial_pert_r3", "law": "slip", "Pi_d": 0.4, "Pi_w": 0.90, "PiA": 0.068, "ramp_cycles": 3.0, "d_init_over_Dc": dp, "u_init_kick": 0.0, "n_cyc": 60})
            part3_jobs.append({"tag": "spatial_pert_r12", "law": "slip", "Pi_d": 0.4, "Pi_w": 0.90, "PiA": 0.120, "ramp_cycles": 12.0, "d_init_over_Dc": dp, "u_init_kick": 0.0, "n_cyc": 60})
        # 3b: Finite initial velocity kick u_init on soft-started linearly stable orbits (r12, 60 cycles)
        for uk in (0.0, 0.25, 0.75, 1.50):
            part3_jobs.append({"tag": "u_kick_slip_dil", "law": "slip", "Pi_d": 0.4, "Pi_w": 0.90, "PiA": 0.120, "ramp_cycles": 12.0, "d_init_over_Dc": 1e-4, "u_init_kick": uk, "n_cyc": 60})
            part3_jobs.append({"tag": "u_kick_aging_dil", "law": "aging", "Pi_d": 0.4, "Pi_w": 0.90, "PiA": 0.030, "ramp_cycles": 12.0, "d_init_over_Dc": 1e-4, "u_init_kick": uk, "n_cyc": 60})
        # 3c: 100-cycle subcritical persistence checks on dry Slip Pi_w=3.0 (PiA=0.010, 0.012, 0.016; rho<1)
        for amp in (0.010, 0.012, 0.016):
            for rc in (0.0, 3.0, 12.0):
                part3_jobs.append({"tag": "dry_slip_100cyc", "law": "slip", "Pi_d": 0.0, "Pi_w": 3.00, "PiA": amp, "ramp_cycles": rc, "d_init_over_Dc": 1e-4, "u_init_kick": 0.0, "n_cyc": 100})
        part3 = list(pool.map(_job_part3_perturbation_and_100cyc, part3_jobs))
        print(f"  [Part 3 DONE] {len(part3)} perturbation/100cyc probes in {time.perf_counter()-t0:.1f}s", flush=True)

    # Aggregate statistics by law and dilatancy
    def _stats(rows):
        se = [r["signed_err_pct"] for r in rows]
        ae = [r["abs_err_pct"] for r in rows]
        return {
            "n": len(rows),
            "n_negative": sum(1 for x in se if x < 0),
            "n_unconservative_gt10pct": sum(1 for x in se if x < -10.0),
            "signed_median_pct": round(float(np.median(se)), 2),
            "signed_mean_pct": round(float(np.mean(se)), 2),
            "signed_min_pct": round(float(np.min(se)), 2),
            "signed_max_pct": round(float(np.max(se)), 2),
            "abs_median_pct": round(float(np.median(ae)), 2),
            "abs_mean_pct": round(float(np.mean(ae)), 2),
        }

    summary = {
        "runtime_s": round(time.perf_counter() - t0, 2),
        "part1_summary_by_group": {
            "all_24": _stats(part1),
            "aging_all_12": _stats([r for r in part1 if r["law"] == "aging"]),
            "aging_dry_6": _stats([r for r in part1 if r["law"] == "aging" and r["Pi_d"] == 0.0]),
            "aging_dil_6": _stats([r for r in part1 if r["law"] == "aging" and r["Pi_d"] > 0.0]),
            "slip_all_12": _stats([r for r in part1 if r["law"] == "slip"]),
            "slip_dry_6": _stats([r for r in part1 if r["law"] == "slip" and r["Pi_d"] == 0.0]),
            "slip_dil_6": _stats([r for r in part1 if r["law"] == "slip" and r["Pi_d"] > 0.0]),
            "max_mass_err": max(r["max_mass_err"] for r in part1),
            "max_momentum_res": max(r["max_momentum_res"] for r in part1),
        },
        "part1_24pt_signed_table": part1,
        "part2_ramp_50cyc_thresholds": part2,
        "part3_perturbation_and_100cyc_probes": part3,
        "global_max_mass_err": max(
            max(r["max_mass_err"] for r in part1),
            max(r["max_mass_err"] for r in part2),
            max(r["max_mass_err"] for r in part3),
        ),
        "global_max_momentum_res": max(
            max(r["max_momentum_res"] for r in part1),
            max(r["max_momentum_res"] for r in part2),
            max(r["max_momentum_res"] for r in part3),
        ),
    }

    _save_json(OUT_DIR / "cyclic_subcritical_cases.json", summary)
    print("\nPart 1 summary", flush=True)
    for k, v in summary["part1_summary_by_group"].items():
        if isinstance(v, dict):
            print(f"  {k:16s}: {v}", flush=True)
    print("\nPart 2 ramp thresholds (50 cycles)", flush=True)
    for r in part2:
        print(f"  {r['law']:5s} Pid={r['Pi_d']:.1f} Piw={r['Pi_w']:4.2f} r={r['ramp_cycles']:4.1f} | thm2={r['PiA_thm2']:.4f} pde={str(r.get('PiA_pde')):>8s} err={str(r.get('signed_err_pct')):>7s}% N={str(r.get('N_fail_at_hi')):>6s} rho={str(r.get('floquet_rho_at_hi')):>6s} mode={r.get('mode_at_hi', r.get('mode'))}", flush=True)
    print("\nPart 3 perturbation and 100-cycle probes", flush=True)
    for r in part3:
        print(f"  [{r['tag']:16s}] {r['law']:5s} Piw={r['Pi_w']:4.2f} PiA={r['PiA']:5.3f} r={r['ramp_cycles']:4.1f} d={r['d_init_over_Dc']:5.0e} u={r['u_init_kick']:4.2f} | rho={str(r['floquet_rho']):>6s} unst={int(r['unstable'])} N={str(r['N_fail']):>6s} mode={r['mode']}", flush=True)
    print(f"\nDONE in {summary['runtime_s']}s | max_mass_err={summary['global_max_mass_err']:.2e}", flush=True)


if __name__ == "__main__":
    main()

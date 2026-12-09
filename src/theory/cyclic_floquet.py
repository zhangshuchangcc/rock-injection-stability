"""Two-timescale Floquet monodromy and permeability-ratcheting calculations for cyclic injection."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Literal, Optional, Tuple

import numba as nb
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from monotonic_dispersion import (
    GAMMA_2D,
    critical_continuum_nucleation,
    dispersion_coeffs,
    _to_jsonable,
    save_json,
)

LawType = Literal["aging", "slip"]
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "theory"


# 1. Exact Harmonic Hydraulic Skin-Depth Filtering (with Off-Fault Leak-Off)
def hydraulic_skin_depth_dim(alpha_h: float, omega: float, t_leak: float = math.inf) -> float:
    """
    Dimensional harmonic hydraulic skin depth with off-fault leak-off:
        ell_skin(omega, delta_bar) = sqrt(2 * alpha_h / (sqrt(omega^2 + t_leak^-2) + t_leak^-1))
    """
    inv_tl = 0.0 if math.isinf(t_leak) else 1.0 / t_leak
    return math.sqrt(2.0 * alpha_h / (math.hypot(omega, inv_tl) + inv_tl))


def skin_depth_transfer(
    Omega_h: float,
    R_k: float = 1.0,
    L_tilde: float = 1.0,
    Omega_leak: float = 0.0,
) -> Tuple[float, float, float]:
    """
    Dimensionless skin depth ell_skin / L_R and complex patch-averaged transfer factor
    H(zeta * L) = (1 - exp(-z)) / z, where:
        zeta * L_R = sqrt(2 * (Omega_leak + 1j * Omega_h) / R_k), z = (zeta * L_R) * L_tilde.

    Returns:
        (H_abs, H_phase_rad, ell_skin_over_LR)
    """
    if Omega_h <= 0.0 and Omega_leak <= 0.0:
        return 1.0, 0.0, math.inf
    zeta_LR = complex(np.sqrt(2.0 * complex(Omega_leak, Omega_h) / max(R_k, 1e-30)))
    if zeta_LR.real < 0.0:
        zeta_LR = -zeta_LR
    ell_over_LR = 1.0 / zeta_LR.real if zeta_LR.real > 0.0 else math.inf
    z = zeta_LR * L_tilde
    if abs(z) < 1e-7:
        H = 1.0 - 0.5 * z + (z * z) / 6.0 - (z**3) / 24.0
    else:
        H = (1.0 - np.exp(-z)) / z
    return float(abs(H)), float(np.angle(H)), float(ell_over_LR)


# 2. SymPy CSE -> Numba JIT Exact RHS + Analytical Jacobian + DOPRI5 Engine
def _make_njit_integrator(
    n: int,
    f_exprs: list,
    J_exprs: list,
    state_syms: list,
    t_sym: sp.Symbol,
    param_syms: list,
) -> Tuple[Callable, Callable]:
    """
    Compile SymPy CSE-optimized analytical RHS + Jacobian directly into:
      1. `eval_fJ_py`: scalar evaluator returning (f, J) for SciPy cross-checks & FD checks.
      2. `integrate_period_nb`: native Numba-compiled Dormand-Prince 5(4) adaptive integrator
         integrating [X (n), Phi (n*n), int_trJ (1), int_exp_y (1)] over [0, T] at rtol=1e-10, atol=1e-12.
    """
    all_exprs = list(f_exprs) + [J_exprs[i][j] for i in range(n) for j in range(n)]
    repls, reduced = sp.cse(all_exprs, symbols=sp.numbered_symbols("_c"))

    # Build Python source for exact RHS of augmented variational system
    m = n + n * n + 2
    arg_list = ", ".join([str(s) for s in param_syms])

    # 1) Pure-math evaluator for SciPy DOP853 / FD cross-checks
    lines_py = [
        f"def _eval_fJ({', '.join(str(s) for s in state_syms)}, {t_sym}, {arg_list}):",
    ]
    for sym, expr in repls:
        lines_py.append(f"    {sym} = {sp.pycode(expr)}")
    f_code = ", ".join(sp.pycode(e) for e in reduced[:n])
    J_rows = []
    for i in range(n):
        row = ", ".join(sp.pycode(reduced[n + i * n + j]) for j in range(n))
        J_rows.append(f"[{row}]")
    lines_py.append(f"    return [{f_code}], [{', '.join(J_rows)}]")
    ns_py = {"math": math}
    exec("\n".join(lines_py), ns_py)
    eval_fJ_py = ns_py["_eval_fJ"]

    # 2) Numba-JIT augmented RHS function `rhs_aug(t, u, out, params...) -> int (0 ok, 1 blowup)`
    lines_nb = [
        "@nb.njit(cache=False)",
        f"def _rhs_aug(t, u, out, y_blowup, {arg_list}):",
    ]
    for i, s in enumerate(state_syms):
        lines_nb.append(f"    {s} = u[{i}]")
    if n == 3:
        lines_nb.append(
            "    if y > y_blowup or y < -35.0 or (p_bg + Pi_Aeff * math.sin(Pi_w * t) + qd) > 0.985:"
        )
    else:
        lines_nb.append(
            "    if y > y_blowup or y < -35.0 or (p_bg + Pi_Aeff * math.sin(Pi_w * t)) > 0.985:"
        )
    lines_nb.append("        return 1")

    for sym, expr in repls:
        lines_nb.append(f"    {sym} = {sp.pycode(expr)}")

    for i in range(n):
        lines_nb.append(f"    out[{i}] = {sp.pycode(reduced[i])}")
    for i in range(n):
        for j in range(n):
            lines_nb.append(f"    J_{i}_{j} = {sp.pycode(reduced[n + i * n + j])}")

    # Unrolled dPhi/dt = J @ Phi
    for i in range(n):
        for j in range(n):
            terms = " + ".join(f"J_{i}_{k} * u[{n + k * n + j}]" for k in range(n))
            lines_nb.append(f"    out[{n + i * n + j}] = {terms}")

    tr_terms = " + ".join(f"J_{i}_{i}" for i in range(n))
    lines_nb.append(f"    out[{n + n * n}] = {tr_terms}")
    lines_nb.append(f"    out[{n + n * n + 1}] = math.exp(y)")
    lines_nb.append("    return 0")

    # Adaptive Dormand-Prince 5(4) (FSAL, exact 1980 coefficients = SciPy RK45 / MATLAB ode45)
    lines_nb.append(
        f"""
@nb.njit(cache=False)
def _integrate_dopri5(x0, T, rtol, atol, y_blowup, max_steps, {arg_list}):
    m = {m}
    n = {n}
    u = np.zeros(m, dtype=np.float64)
    for i in range(n):
        u[i] = x0[i]
        u[n + i * n + i] = 1.0

    k1 = np.zeros(m, dtype=np.float64)
    k2 = np.zeros(m, dtype=np.float64)
    k3 = np.zeros(m, dtype=np.float64)
    k4 = np.zeros(m, dtype=np.float64)
    k5 = np.zeros(m, dtype=np.float64)
    k6 = np.zeros(m, dtype=np.float64)
    k7 = np.zeros(m, dtype=np.float64)
    ut = np.zeros(m, dtype=np.float64)
    unew = np.zeros(m, dtype=np.float64)

    t = 0.0
    h_max = T / 16.0
    h = min(T / 64.0, 0.05)
    y_max = u[0]
    y_min = u[0]
    q_max = p_bg + (u[2] if n == 3 else 0.0)

    if _rhs_aug(t, u, k1, y_blowup, {arg_list}) != 0:
        return False, u, y_max, y_min, q_max

    steps = 0
    while t < T - 1e-14 * T:
        if steps >= max_steps:
            return False, u, y_max, y_min, q_max
        steps += 1
        if t + h > T:
            h = T - t
        if h < 1e-13 * max(1.0, T):
            return False, u, y_max, y_min, q_max

        # Stage 2
        for i in range(m):
            ut[i] = u[i] + h * (0.2 * k1[i])
        if _rhs_aug(t + 0.2 * h, ut, k2, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # Stage 3
        for i in range(m):
            ut[i] = u[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i])
        if _rhs_aug(t + 0.3 * h, ut, k3, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # Stage 4
        for i in range(m):
            ut[i] = u[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i])
        if _rhs_aug(t + 0.8 * h, ut, k4, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # Stage 5
        for i in range(m):
            ut[i] = u[i] + h * (
                (19372.0 / 6561.0) * k1[i]
                - (25360.0 / 2187.0) * k2[i]
                + (64448.0 / 6561.0) * k3[i]
                - (212.0 / 729.0) * k4[i]
            )
        if _rhs_aug(t + (8.0 / 9.0) * h, ut, k5, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # Stage 6
        for i in range(m):
            ut[i] = u[i] + h * (
                (9017.0 / 3168.0) * k1[i]
                - (355.0 / 33.0) * k2[i]
                + (46732.0 / 5247.0) * k3[i]
                + (49.0 / 176.0) * k4[i]
                - (5103.0 / 18656.0) * k5[i]
            )
        if _rhs_aug(t + h, ut, k6, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # 5th-order solution & FSAL Stage 7
        for i in range(m):
            unew[i] = u[i] + h * (
                (35.0 / 384.0) * k1[i]
                + (500.0 / 1113.0) * k3[i]
                + (125.0 / 192.0) * k4[i]
                - (2187.0 / 6784.0) * k5[i]
                + (11.0 / 84.0) * k6[i]
            )
        if _rhs_aug(t + h, unew, k7, y_blowup, {arg_list}) != 0:
            h *= 0.25
            continue

        # 4th-order embedded error norm (RMS)
        err_sq = 0.0
        for i in range(m):
            e_i = h * (
                (71.0 / 57600.0) * k1[i]
                - (71.0 / 16695.0) * k3[i]
                + (71.0 / 1920.0) * k4[i]
                - (17253.0 / 339200.0) * k5[i]
                + (22.0 / 525.0) * k6[i]
                - (1.0 / 40.0) * k7[i]
            )
            sc = atol + rtol * max(abs(u[i]), abs(unew[i]))
            ratio = e_i / sc
            err_sq += ratio * ratio
        err = math.sqrt(err_sq / m)

        if err <= 1.0:
            t += h
            for i in range(m):
                u[i] = unew[i]
                k1[i] = k7[i]
            if u[0] > y_max:
                y_max = u[0]
            if u[0] < y_min:
                y_min = u[0]
            qv = p_bg + Pi_Aeff * math.sin(Pi_w * t) + (u[2] if n == 3 else 0.0)
            if qv > q_max:
                q_max = qv
            if err < 1e-16:
                fac = 5.0
            else:
                fac = min(5.0, max(0.2, 0.9 * (err ** -0.2)))
            h = min(h_max, h * fac)
        else:
            fac = max(0.1, min(0.5, 0.9 * (err ** -0.25)))
            h *= fac

    return True, u, y_max, y_min, q_max
"""
    )

    ns_nb = {"nb": nb, "np": np, "math": math}
    exec("\n".join(lines_nb), ns_nb)
    return eval_fJ_py, ns_nb["_integrate_dopri5"]


def _build_all_kernels() -> Dict[Tuple[LawType, int], Tuple[Callable, Callable]]:
    y, psi, qd, t = sp.symbols("y psi qd t", real=True)
    k_hat, B, a, mu0, eta_hat = sp.symbols("k_hat B a mu0 eta_hat", real=True)
    Pi_d, Pi_irr, W_d, A_LD = sp.symbols("Pi_d Pi_irr W_d A_LD", real=True)
    Pi_Aeff, Pi_w, p_bg, gamma_tri = sp.symbols("Pi_Aeff Pi_w p_bg gamma_tri", real=True)

    q_ext = p_bg + Pi_Aeff * sp.sin(Pi_w * t)
    dq_ext = Pi_Aeff * Pi_w * sp.cos(Pi_w * t)

    params_3d = [k_hat, B, a, mu0, eta_hat, Pi_d, Pi_irr, W_d, A_LD, Pi_Aeff, Pi_w, p_bg, gamma_tri]
    params_2d = [k_hat, B, a, mu0, eta_hat, A_LD, Pi_Aeff, Pi_w, p_bg, gamma_tri]

    kernels: Dict[Tuple[LawType, int], Tuple[Callable, Callable]] = {}
    for law in ("aging", "slip"):
        g_psi = sp.exp(-psi) - sp.exp(y) if law == "aging" else -sp.exp(y) * (y + psi)
        mu = mu0 + a * y + (B * a) * psi
        D_gam = 1 + gamma_tri * mu

        # 3D coupled hydro-mechanical system
        q3 = q_ext + qd
        one_mq3 = 1 - q3
        chi = A_LD * a * Pi_d / mu0
        denom_qd = 1 - chi / one_mq3
        dqd_3 = (
            -W_d * qd
            + (a / mu0) * (Pi_d * g_psi - Pi_irr * (sp.exp(y) - 1))
            + (chi / one_mq3) * dq_ext
        ) / denom_qd
        dq3 = dq_ext + dqd_3
        dpsi_3 = g_psi + (A_LD / one_mq3) * dq3
        dy_3 = (
            k_hat * (1 - sp.exp(y))
            - B * (one_mq3 / (D_gam**2)) * dpsi_3
            + (mu / (a * D_gam)) * dq3
        ) / (one_mq3 / (D_gam**2) + eta_hat * sp.exp(y))

        f3 = [dy_3, dpsi_3, dqd_3]
        J3 = sp.Matrix(f3).jacobian([y, psi, qd])
        kernels[(law, 3)] = _make_njit_integrator(
            3, f3, [[J3[i, j] for j in range(3)] for i in range(3)], [y, psi, qd], t, params_3d
        )

        # 2D drained/no-dilatancy system
        one_mq2 = 1 - q_ext
        dpsi_2 = g_psi + (A_LD / one_mq2) * dq_ext
        dy_2 = (
            k_hat * (1 - sp.exp(y))
            - B * (one_mq2 / (D_gam**2)) * dpsi_2
            + (mu / (a * D_gam)) * dq_ext
        ) / (one_mq2 / (D_gam**2) + eta_hat * sp.exp(y))

        f2 = [dy_2, dpsi_2]
        J2 = sp.Matrix(f2).jacobian([y, psi])
        kernels[(law, 2)] = _make_njit_integrator(
            2, f2, [[J2[i, j] for j in range(2)] for i in range(2)], [y, psi], t, params_2d
        )

    return kernels


_KERNELS = _build_all_kernels()


@dataclass(frozen=True)
class FastOrbitParams:
    """Parameters of the frozen-delta_bar fast-timescale T-periodic system."""
    k_hat: float = 1.00
    B: float = 1.875
    a: float = 0.008
    mu0: float = 0.60
    eta_hat: float = 1e-4
    Pi_d: float = 0.40
    Pi_irr: float = 0.15
    W_d: float = 0.50
    A_LD: float = 15.0
    Pi_Aeff: float = 0.05
    Pi_w: float = 0.90
    p_bg: float = 0.0
    gamma_tri: float = 0.0
    law: LawType = "aging"

    @property
    def dim(self) -> int:
        return 3 if (abs(self.Pi_d) > 1e-15 or abs(self.Pi_irr) > 1e-15) else 2

    @property
    def period(self) -> float:
        return 2.0 * math.pi / self.Pi_w

    def kernel_args(self) -> tuple:
        if self.dim == 3:
            return (
                self.k_hat, self.B, self.a, self.mu0, self.eta_hat,
                self.Pi_d, self.Pi_irr, self.W_d, self.A_LD,
                self.Pi_Aeff, self.Pi_w, self.p_bg, self.gamma_tri,
            )
        return (
            self.k_hat, self.B, self.a, self.mu0, self.eta_hat,
            self.A_LD, self.Pi_Aeff, self.Pi_w, self.p_bg, self.gamma_tri,
        )


# 3. High-Accuracy Periodic-Orbit Newton Shooting + Monodromy + Liouville Check
@dataclass
class FloquetOrbitResult:
    converged: bool
    x0: np.ndarray
    monodromy: np.ndarray
    multipliers: np.ndarray
    rho_max: float
    liouville_lhs: float
    liouville_rhs: float
    liouville_err: float
    orbit_residual: float
    delta_cyc_dimless: float
    y_max: float
    y_min: float
    q_max: float
    bifurcation_hint: str


def _integrate_variational_period(
    x0: np.ndarray,
    p: FastOrbitParams,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    y_blowup: float = 12.0,
    max_steps: int = 8000,
) -> Tuple[bool, np.ndarray, np.ndarray, float, float, float, float, float]:
    """Run compiled Numba Dormand-Prince 5(4) variational integrator over [0, T]."""
    n = p.dim
    _, dopri5_nb = _KERNELS[(p.law, n)]
    ok, uT, y_max, y_min, q_max = dopri5_nb(
        np.ascontiguousarray(x0, dtype=np.float64),
        float(p.period),
        float(rtol),
        float(atol),
        float(y_blowup),
        int(max_steps),
        *p.kernel_args(),
    )
    if (not ok) or (not np.all(np.isfinite(uT))):
        return False, x0, np.eye(n), 0.0, 0.0, math.inf, -math.inf, 1.0
    xT = uT[:n].copy()
    MT = uT[n : n + n * n].reshape((n, n)).copy()
    tr_int = float(uT[n + n * n])
    slip_int = float(uT[n + n * n + 1])
    return True, xT, MT, tr_int, slip_int, float(y_max), float(y_min), float(q_max)


def _integrate_variational_scipy_reference(
    x0: np.ndarray,
    p: FastOrbitParams,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Independent SciPy DOP853 reference integrator for strict cross-verification."""
    n = p.dim
    T = p.period
    eval_fJ, _ = _KERNELS[(p.law, n)]
    args = p.kernel_args()
    u0 = np.zeros(n + n * n + 2, dtype=float)
    u0[:n] = x0
    for i in range(n):
        u0[n + i * n + i] = 1.0

    def rhs(t: float, u: np.ndarray) -> np.ndarray:
        du = np.empty_like(u)
        if n == 3:
            fv, Jv = eval_fJ(float(u[0]), float(u[1]), float(u[2]), t, *args)
        else:
            fv, Jv = eval_fJ(float(u[0]), float(u[1]), t, *args)
        du[:n] = fv
        Phi = u[n : n + n * n].reshape((n, n))
        du[n : n + n * n] = (np.array(Jv) @ Phi).ravel()
        du[n + n * n] = sum(Jv[i][i] for i in range(n))
        du[n + n * n + 1] = math.exp(float(u[0]))
        return du

    sol = solve_ivp(rhs, (0.0, T), u0, method="DOP853", rtol=rtol, atol=atol, max_step=T / 24.0)
    assert sol.success, "SciPy DOP853 reference failed"
    uT = sol.y[:, -1]
    return uT[:n], uT[n : n + n * n].reshape((n, n)), float(uT[n + n * n]), float(uT[n + n * n + 1])


def solve_floquet_orbit(
    p: FastOrbitParams,
    x0_guess: Optional[np.ndarray] = None,
    tol: float = 1e-10,
    max_iter: int = 14,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    y_blowup: float = 11.5,
) -> FloquetOrbitResult:
    """
    Find exact T-periodic orbit X*(t) via damped Newton-Raphson shooting on G(X0) = X(T;X0) - X0 = 0
    using exact monodromy Jacobian dG/dX0 = M(T) - I, then verify Liouville's formula.
    """
    n = p.dim
    x = np.zeros(n, dtype=float) if x0_guess is None else np.array(x0_guess, dtype=float).copy()

    ok, xT, MT, tr_int, slip_int, y_max, y_min, q_max = _integrate_variational_period(
        x, p, rtol=rtol, atol=atol, y_blowup=y_blowup,
    )
    if not ok:
        return FloquetOrbitResult(
            converged=False, x0=x, monodromy=MT, multipliers=np.array([]),
            rho_max=math.inf, liouville_lhs=math.nan, liouville_rhs=math.nan,
            liouville_err=math.inf, orbit_residual=math.inf, delta_cyc_dimless=math.nan,
            y_max=y_max, y_min=y_min, q_max=q_max, bifurcation_hint="fold_or_runaway",
        )

    G = xT - x
    res = float(np.max(np.abs(G)))
    converged = res < tol

    for _ in range(max_iter):
        if converged:
            break
        A_mat = MT - np.eye(n)
        try:
            dx = np.linalg.solve(A_mat, -G)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(dx)):
            break
        step_norm = float(np.max(np.abs(dx)))
        base_scale = 1.0 if step_norm <= 1.2 else (1.2 / step_norm)
        accepted = False
        for bt in (1.0, 0.5, 0.25):
            x_cand = x + (base_scale * bt) * dx
            ok_c, xT_c, MT_c, tr_c, sl_c, ymax_c, ymin_c, qmax_c = _integrate_variational_period(
                x_cand, p, rtol=rtol, atol=atol, y_blowup=y_blowup,
            )
            if ok_c:
                G_c = xT_c - x_cand
                res_c = float(np.max(np.abs(G_c)))
                if res_c < res or bt == 0.25:
                    x, xT, MT, tr_int, slip_int, y_max, y_min, q_max = (
                        x_cand, xT_c, MT_c, tr_c, sl_c, ymax_c, ymin_c, qmax_c
                    )
                    G, res = G_c, res_c
                    if res < tol:
                        converged = True
                    accepted = True
                    break
        if not accepted:
            break

    if not converged:
        return FloquetOrbitResult(
            converged=False, x0=x, monodromy=MT, multipliers=np.array([]),
            rho_max=math.inf, liouville_lhs=math.nan, liouville_rhs=math.nan,
            liouville_err=math.inf, orbit_residual=res, delta_cyc_dimless=math.nan,
            y_max=y_max, y_min=y_min, q_max=q_max, bifurcation_hint="fold_or_runaway",
        )

    eigs = np.linalg.eigvals(MT)
    idx_max = int(np.argmax(np.abs(eigs)))
    lam_max = complex(eigs[idx_max])
    rho_max = float(abs(lam_max))

    det_M = float(np.linalg.det(MT))
    exp_tr = float(math.exp(tr_int)) if tr_int < 500.0 else math.inf
    liouville_err = abs(det_M - exp_tr)

    if abs(lam_max.imag) > 1e-3:
        hint = "neimark_sacker"
    elif lam_max.real < 0.0:
        hint = "period_doubling"
    else:
        hint = "fold"

    return FloquetOrbitResult(
        converged=True,
        x0=x,
        monodromy=MT,
        multipliers=eigs,
        rho_max=rho_max,
        liouville_lhs=det_M,
        liouville_rhs=exp_tr,
        liouville_err=liouville_err,
        orbit_residual=res,
        delta_cyc_dimless=slip_int,
        y_max=y_max,
        y_min=y_min,
        q_max=q_max,
        bifurcation_hint=hint,
    )


def find_critical_amplitude(
    base_params: FastOrbitParams,
    Pi_A_max: float = 0.90,
    n_coarse_steps: int = 36,
    bisect_tol: float = 2e-4,
    y_runaway: float = 8.0,
) -> Dict[str, object]:
    """
    Full-precision (rtol=1e-10, atol=1e-12) continuation + bisection solver for exact critical
    effective patch amplitude Pi_Aeff_crit where the T-periodic orbit loses stability.
    """
    p0 = FastOrbitParams(**{**base_params.__dict__, "Pi_Aeff": 0.0})
    r0 = solve_floquet_orbit(p0)
    if (not r0.converged) or r0.rho_max >= 1.0 - 1e-9:
        return {
            "Pi_Aeff_crit": 0.0,
            "rho_at_lo": r0.rho_max,
            "liouville_err": r0.liouville_err,
            "mechanism": "already_unstable_autonomous",
            "x0_last_stable": r0.x0.tolist() if r0.converged else [],
            "delta_cyc_at_crit": r0.delta_cyc_dimless,
            "y_max_at_crit": r0.y_max,
        }

    lo = 0.0
    x_lo = r0.x0.copy()
    r_lo = r0
    hi = None
    mech = "stable_up_to_cap"

    cap = min(Pi_A_max, 0.96 - base_params.p_bg)
    step = min(0.002, cap / max(n_coarse_steps, 50))
    amp = step

    while amp <= cap + 1e-12:
        amp_try = min(amp, cap)
        p_try = FastOrbitParams(**{**base_params.__dict__, "Pi_Aeff": amp_try})
        r_try = solve_floquet_orbit(p_try, x0_guess=x_lo)
        is_unstable = (not r_try.converged) or (r_try.rho_max >= 1.0) or (r_try.y_max > y_runaway)
        if is_unstable:
            hi = amp_try
            mech = r_try.bifurcation_hint if r_try.converged else "fold_or_runaway"
            break
        else:
            lo = amp_try
            x_lo = r_try.x0.copy()
            r_lo = r_try
            if amp_try >= cap - 1e-12:
                break
            if r_try.rho_max > 0.80 or r_try.y_max > 2.5:
                step = max(0.0015, step * 0.70)
            elif lo < 0.05:
                step = min(0.004, step * 1.35)
            else:
                step = min(0.045, step * 1.50)
            amp = lo + step

    if hi is None:
        return {
            "Pi_Aeff_crit": cap,
            "rho_at_lo": r_lo.rho_max,
            "liouville_err": r_lo.liouville_err,
            "mechanism": "stable_up_to_cap",
            "x0_last_stable": x_lo.tolist(),
            "delta_cyc_at_crit": r_lo.delta_cyc_dimless,
            "y_max_at_crit": r_lo.y_max,
        }

    for _ in range(22):
        if hi - lo < bisect_tol:
            break
        mid = 0.5 * (lo + hi)
        p_mid = FastOrbitParams(**{**base_params.__dict__, "Pi_Aeff": mid})
        r_mid = solve_floquet_orbit(p_mid, x0_guess=x_lo)
        is_unstable = (not r_mid.converged) or (r_mid.rho_max >= 1.0) or (r_mid.y_max > y_runaway)
        if is_unstable:
            hi = mid
            if r_mid.converged:
                mech = r_mid.bifurcation_hint
        else:
            lo = mid
            x_lo = r_mid.x0.copy()
            r_lo = r_mid

    return {
        "Pi_Aeff_crit": 0.5 * (lo + hi),
        "rho_at_lo": r_lo.rho_max,
        "liouville_err": r_lo.liouville_err,
        "mechanism": mech,
        "x0_last_stable": x_lo.tolist(),
        "delta_cyc_at_crit": r_lo.delta_cyc_dimless,
        "y_max_at_crit": r_lo.y_max,
    }


# 4. Slow-Timescale Permeability-Ratcheting Drift & Critical Cycle Count N_crit
def compute_ratcheting_ncrit(
    Pi_A_well: float,
    Pi_w: float,
    Omega_h: float,
    R_k_max: float = 25.0,
    delta_k_over_Dc: float = 150.0,
    delta_dil_over_Dc: float = 150.0,
    k_hat_sys: float = 1.02,
    Pi_diff_base: float = 0.15,
    W_leak: float = 0.01,
    Omega_leak: float = 0.02,
    B: float = 1.875,
    Pi_d: float = 0.40,
    Pi_irr_0: float = 0.15,
    A_LD: float = 15.0,
    eta_hat: float = 1e-4,
    a: float = 0.008,
    mu0: float = 0.60,
    law: LawType = "aging",
    n_quad: int = 16,
) -> Dict[str, object]:
    """
    Rigorous two-timescale slow-passage bifurcation calculation for Regime IV:
      N_crit = int_0^{d_bar_crit} d(d_bar) / Delta_delta_cyc_dimless(d_bar)
    evaluated via Gauss-Legendre quadrature with rtol=1e-10, atol=1e-12 on every node.
    """
    L_patch_tilde = GAMMA_2D * (B - 1.0) / k_hat_sys

    def state_at_dbar(d_bar: float, x_guess: Optional[np.ndarray] = None) -> Dict[str, object]:
        frac_k = 1.0 - math.exp(-d_bar / delta_k_over_Dc) if math.isfinite(d_bar) else 1.0
        rk = 1.0 + (R_k_max - 1.0) * frac_k
        pi_irr = Pi_irr_0 * math.exp(-d_bar / delta_dil_over_Dc) if math.isfinite(d_bar) else 0.0
        wd = rk * Pi_diff_base * (k_hat_sys ** 2) + W_leak

        _, Lc_over_LR, _ = critical_continuum_nucleation(
            R_k=rk, Pi_diff=Pi_diff_base, W_leak=W_leak,
            B=B, Pi_d=Pi_d, Pi_irr=pi_irr, Pi_p=0.0,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0,
            law=law, geom="2d_planar",
        )
        H_abs, _, ell_over_LR = skin_depth_transfer(
            Omega_h=Omega_h, R_k=rk, L_tilde=L_patch_tilde, Omega_leak=Omega_leak,
        )
        skin_nuc_ratio = (2.0 * ell_over_LR / Lc_over_LR) if (math.isfinite(Lc_over_LR) and Lc_over_LR > 0) else 0.0
        pi_aeff = Pi_A_well * H_abs

        if pi_aeff >= 0.96:
            return {
                "unstable": True, "reason": "unclamping", "rk": rk, "rho": math.inf,
                "skin_nuc_ratio": skin_nuc_ratio, "delta_cyc": math.nan, "x0": None,
                "liouville_err": 0.0, "Pi_Aeff": pi_aeff, "Lc_over_LR": Lc_over_LR,
                "ell_over_LR": ell_over_LR,
            }

        fp = FastOrbitParams(
            k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
            Pi_d=Pi_d, Pi_irr=pi_irr, W_d=wd, A_LD=A_LD,
            Pi_Aeff=pi_aeff, Pi_w=Pi_w, p_bg=0.0, gamma_tri=0.0, law=law,
        )
        res = solve_floquet_orbit(fp, x0_guess=x_guess)
        floquet_unst = (not res.converged) or (res.rho_max >= 1.0) or (res.y_max > 8.0)
        reason = f"floquet_{res.bifurcation_hint}" if floquet_unst else "stable"

        return {
            "unstable": floquet_unst,
            "reason": reason,
            "rk": rk,
            "rho": res.rho_max,
            "skin_nuc_ratio": skin_nuc_ratio,
            "delta_cyc": res.delta_cyc_dimless,
            "x0": res.x0 if res.converged else None,
            "liouville_err": res.liouville_err if res.converged else 0.0,
            "Pi_Aeff": pi_aeff,
            "Lc_over_LR": Lc_over_LR,
            "ell_over_LR": ell_over_LR,
        }

    s0 = state_at_dbar(0.0)
    if s0["unstable"]:
        return {
            "regime": "III_immediate",
            "N_crit": 0.0,
            "dbar_crit": 0.0,
            "reason": s0["reason"],
            "rho_0": s0["rho"],
            "skin_ratio_0": s0["skin_nuc_ratio"],
            "max_liouville_err": s0["liouville_err"],
        }

    sinf = state_at_dbar(math.inf, x_guess=s0["x0"])
    if not sinf["unstable"]:
        return {
            "regime": "II_safe_bounded",
            "N_crit": math.inf,
            "dbar_crit": math.inf,
            "reason": "permanently_stable",
            "rho_0": s0["rho"],
            "rho_inf": sinf["rho"],
            "skin_ratio_0": s0["skin_nuc_ratio"],
            "skin_ratio_inf": sinf["skin_nuc_ratio"],
            "max_liouville_err": max(s0["liouville_err"], sinf["liouville_err"]),
        }

    d_lo = 0.0
    x_lo = s0["x0"]
    d_hi = 0.25 * delta_k_over_Dc
    reason_crit = sinf["reason"]
    max_lerr = max(s0["liouville_err"], sinf["liouville_err"])

    while d_hi < 12.0 * delta_k_over_Dc:
        st = state_at_dbar(d_hi, x_guess=x_lo)
        max_lerr = max(max_lerr, st["liouville_err"])
        if st["unstable"]:
            reason_crit = st["reason"]
            break
        d_lo = d_hi
        x_lo = st["x0"]
        d_hi *= 2.0

    for _ in range(20):
        if (d_hi - d_lo) < max(1e-3 * delta_k_over_Dc, 1e-3):
            break
        d_mid = 0.5 * (d_lo + d_hi)
        st = state_at_dbar(d_mid, x_guess=x_lo)
        max_lerr = max(max_lerr, st["liouville_err"])
        if st["unstable"]:
            d_hi = d_mid
            reason_crit = st["reason"]
        else:
            d_lo = d_mid
            x_lo = st["x0"]

    dbar_crit = 0.5 * (d_lo + d_hi)

    xi_gl, wi_gl = np.polynomial.legendre.leggauss(n_quad)
    d_nodes = 0.5 * (0.996 * dbar_crit) * (xi_gl + 1.0)
    w_nodes = 0.5 * (0.996 * dbar_crit) * wi_gl
    x_warm = s0["x0"]
    inv_drift = np.zeros(n_quad)
    drift_vals = np.zeros(n_quad)
    for k_idx, dn in enumerate(d_nodes):
        st = state_at_dbar(float(dn), x_guess=x_warm)
        max_lerr = max(max_lerr, st["liouville_err"])
        if st["x0"] is not None and math.isfinite(st["delta_cyc"]) and st["delta_cyc"] > 0:
            x_warm = st["x0"]
            drift_vals[k_idx] = st["delta_cyc"]
            inv_drift[k_idx] = 1.0 / st["delta_cyc"]
        else:
            drift_vals[k_idx] = drift_vals[k_idx - 1] if k_idx > 0 else s0["delta_cyc"]
            inv_drift[k_idx] = 1.0 / drift_vals[k_idx]

    N_crit = float(np.dot(w_nodes, inv_drift) / 0.996)
    return {
        "regime": "IV_delayed_ratcheting",
        "N_crit": N_crit,
        "dbar_crit": dbar_crit,
        "R_k_at_crit": 1.0 + (R_k_max - 1.0) * (1.0 - math.exp(-dbar_crit / delta_k_over_Dc)),
        "reason": reason_crit,
        "rho_0": s0["rho"],
        "skin_ratio_0": s0["skin_nuc_ratio"],
        "delta_cyc_0": s0["delta_cyc"],
        "delta_cyc_end": float(drift_vals[-1]),
        "max_liouville_err": max_lerr,
    }


# 5. Rigorous Verification Suite (Jacobian, SciPy DOP853 Match, Autonomous, Liouville, MR26)
def verify_floquet_engine() -> Dict[str, object]:
    checks: Dict[str, object] = {}

    # 1. Analytical Jacobian vs central finite differences
    max_jac_err = 0.0
    for law in ("aging", "slip"):
        for Pi_d_val in (0.0, 0.40):
            p = FastOrbitParams(
                k_hat=1.05, B=1.875, a=0.008, mu0=0.60, eta_hat=1e-3,
                Pi_d=Pi_d_val, Pi_irr=0.15 if Pi_d_val > 0 else 0.0,
                W_d=0.50, A_LD=15.0, Pi_Aeff=0.12, Pi_w=0.85,
                p_bg=0.10, gamma_tri=-math.tan(math.radians(30.0)) if Pi_d_val == 0 else 0.0,
                law=law,
            )
            n = p.dim
            eval_fJ, _ = _KERNELS[(law, n)]
            args = p.kernel_args()
            x_test = np.array([0.35, -0.22, -0.015][:n])
            t_test = 1.73
            _, J_ana = eval_fJ(*x_test, t_test, *args)
            J_ana = np.array(J_ana, dtype=float)
            J_fd = np.zeros((n, n), dtype=float)
            eps = 1e-7
            for j in range(n):
                xp = x_test.copy(); xp[j] += eps
                xm = x_test.copy(); xm[j] -= eps
                fp, _ = eval_fJ(*xp, t_test, *args)
                fm, _ = eval_fJ(*xm, t_test, *args)
                J_fd[:, j] = (np.array(fp) - np.array(fm)) / (2.0 * eps)
            err = float(np.max(np.abs(J_ana - J_fd)))
            max_jac_err = max(max_jac_err, err)
            assert err < 1e-8, f"Jacobian FD mismatch ({law}, dim={n}): {err}"
    checks["max_jacobian_fd_error"] = max_jac_err

    # 2. Cross-verify Numba DOPRI5 vs SciPy DOP853 monodromy matrices (< 1e-8)
    max_scipy_diff = 0.0
    for law in ("aging", "slip"):
        for Pi_d_val, amp_s in ((0.0, 0.006), (0.40, 0.040)):
            pf = FastOrbitParams(
                k_hat=1.10, B=1.875, a=0.008, mu0=0.60, eta_hat=1e-4,
                Pi_d=Pi_d_val, Pi_irr=0.15 if Pi_d_val > 0 else 0.0,
                W_d=0.50, A_LD=15.0, Pi_Aeff=amp_s, Pi_w=0.95, law=law,
            )
            rf = solve_floquet_orbit(pf)
            assert rf.converged
            xT_sp, M_sp, tr_sp, sl_sp = _integrate_variational_scipy_reference(rf.x0, pf)
            diff = max(
                float(np.max(np.abs(xT_sp - rf.x0))),
                float(np.max(np.abs(M_sp - rf.monodromy))),
                abs(sl_sp - rf.delta_cyc_dimless),
            )
            max_scipy_diff = max(max_scipy_diff, diff)
            assert diff < 1e-8, f"Numba vs SciPy DOP853 mismatch ({law}, Pi_d={Pi_d_val}): {diff}"
    checks["max_numba_vs_scipy_DOP853_error"] = max_scipy_diff

    # 3. Autonomous limit (Pi_Aeff = 0): Monodromy multipliers == exp(lam_Theorem1 * T)
    max_t1_err = 0.0
    for law in ("aging", "slip"):
        p_auto = FastOrbitParams(
            k_hat=1.10, B=1.875, a=0.008, mu0=0.60, eta_hat=0.02,
            Pi_d=0.40, Pi_irr=0.15, W_d=0.50, A_LD=15.0,
            Pi_Aeff=0.0, Pi_w=0.90, p_bg=0.0, gamma_tri=0.0, law=law,
        )
        res = solve_floquet_orbit(p_auto)
        assert res.converged and res.liouville_err < 1e-9
        coeffs = dispersion_coeffs(
            k_hat=p_auto.k_hat, B=p_auto.B, Pi_d=p_auto.Pi_d, Pi_irr=p_auto.Pi_irr,
            W_d=p_auto.W_d, Pi_p=0.0, A_LD=p_auto.A_LD, Xi_ch=0.0,
            eta_hat=p_auto.eta_hat, a=p_auto.a, mu0=p_auto.mu0, law=law,
        )
        t1_mults = np.exp(np.roots(coeffs) * p_auto.period)
        err_t1 = float(np.max(np.abs(np.sort_complex(res.multipliers) - np.sort_complex(t1_mults))))
        max_t1_err = max(max_t1_err, err_t1)
        assert err_t1 < 1e-9, f"Theorem 1 vs Floquet autonomous mismatch ({law}): {err_t1}"
    checks["max_theorem1_autonomous_consistency_error"] = max_t1_err

    # 4. Forced nonlinear orbits Liouville verification (stable AND unstable periodic orbits)
    max_liouville_err = 0.0
    forced_samples = []
    for law in ("aging", "slip"):
        for Pi_d_val, amp_sample in ((0.0, 0.006), (0.0, 0.020), (0.40, 0.040)):
            pf = FastOrbitParams(
                k_hat=1.10, B=1.875, a=0.008, mu0=0.60, eta_hat=1e-4,
                Pi_d=Pi_d_val, Pi_irr=0.15 if Pi_d_val > 0 else 0.0,
                W_d=0.50, A_LD=15.0, Pi_Aeff=amp_sample, Pi_w=0.95, law=law,
            )
            rf = solve_floquet_orbit(pf)
            assert rf.converged, f"Forced sample did not converge ({law}, Pi_d={Pi_d_val}, Pi_A={amp_sample})"
            assert rf.liouville_err < 1e-8, f"Liouville check failed: {rf.liouville_err}"
            max_liouville_err = max(max_liouville_err, rf.liouville_err)
            forced_samples.append({
                "law": law, "Pi_d": Pi_d_val, "Pi_Aeff": amp_sample, "rho_max": rf.rho_max,
                "liouville_lhs": rf.liouville_lhs, "liouville_rhs": rf.liouville_rhs,
                "liouville_err": rf.liouville_err, "orbit_residual": rf.orbit_residual,
                "delta_cyc_over_T": rf.delta_cyc_dimless / pf.period,
            })
    checks["max_forced_liouville_error"] = max_liouville_err
    checks["forced_orbit_samples"] = forced_samples

    # 5. fidelity against Mercuri & Rudnicki (2026) dydt_AC.m & dydt_SS.m (< 1e-14)
    k_sys, d_om, sigma_0 = 62.9, 2e-3, 45.0
    kappa_mr = k_sys * d_om / sigma_0
    Omega_mr, a_mr, b_mr, mu0_mr = 6.385e-9, 0.008, 0.015, 0.54
    pinf_mr, vareps_mr, tp_mr = 0.22, 0.20, 20.0
    gamma_ac = -math.tan(math.radians(30.0))

    max_mr_err = 0.0
    for mode, gam in [("AC", gamma_ac), ("SS", 0.0)]:
        p_mr = FastOrbitParams(
            k_hat=kappa_mr / a_mr, B=b_mr / a_mr, a=a_mr, mu0=mu0_mr,
            eta_hat=Omega_mr / a_mr, Pi_d=0.0, Pi_irr=0.0, W_d=1.0, A_LD=0.0,
            Pi_Aeff=pinf_mr * vareps_mr, Pi_w=2.0 * math.pi / tp_mr,
            p_bg=pinf_mr, gamma_tri=gam, law="slip",
        )
        eval_fJ, _ = _KERNELS[("slip", 2)]
        args_mr = p_mr.kernel_args()
        for t_eval in (0.0, 3.7, 11.2):
            v_test, th_test = 1.45, 0.82
            p_val = pinf_mr + pinf_mr * vareps_mr * math.sin(2.0 * math.pi * t_eval / tp_mr)
            dp_val = pinf_mr * vareps_mr * (2.0 * math.pi / tp_mr) * math.cos(2.0 * math.pi * t_eval / tp_mr)
            mu_val = mu0_mr + a_mr * math.log(v_test) + b_mr * math.log(th_test)
            dth_matlab = -th_test * v_test * math.log(th_test * v_test)
            dv_matlab = (
                kappa_mr * (1.0 - v_test)
                - (b_mr / th_test) * dth_matlab * (1.0 - p_val) / ((1.0 + gam * mu_val) ** 2)
                + dp_val * mu_val / (1.0 + gam * mu_val)
            ) / ((a_mr * (1.0 - p_val) / (((1.0 + gam * mu_val) ** 2) * v_test)) + Omega_mr)

            fv, _ = eval_fJ(math.log(v_test), math.log(th_test), t_eval, *args_mr)
            err_mr = max(abs(v_test * fv[0] - dv_matlab), abs(th_test * fv[1] - dth_matlab))
            max_mr_err = max(max_mr_err, err_mr)
            assert err_mr < 1e-12, f"Mercuri & Rudnicki 2026 {mode} RHS mismatch: {err_mr}"
    checks["mercuri_rudnicki2026_exact_rhs_error"] = max_mr_err

    return checks


# 6. Generate Publication-Grade Theorem 2 Sweeps & Triaxial Apparatus Contrast
def generate_theorem2_sweeps() -> Dict[str, object]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    B = 1.875
    a = 0.008
    mu0 = 0.60
    A_LD = 15.0
    eta_hat = 1e-4
    k_hat_base = 1.05   # K / K_c^{Ruina} = 1.20 (linearly stable at Pi_A = 0)
    omega_0_ruina = math.sqrt(B - 1.0)  # 0.935414

    max_liouville_all = 0.0

    # (a) High-resolution Resonant Frequency Trough: Pi_Aeff_crit(Pi_w) across Pi_w in [0.20, 4.0]
    #     Resolves both primary 1:1 harmonic resonance (~omega_0) and 2:1 parametric Arnold tongue (~2*omega_0)
    Pi_w_grid = np.unique(np.concatenate([
        np.geomspace(0.20, 0.55, 7),
        np.linspace(0.60, 1.40, 17),
        np.linspace(1.45, 2.55, 13),
        np.geomspace(2.70, 4.00, 5),
    ]))

    trough_configs = {
        "dry_aging":       dict(Pi_d=0.0,  Pi_irr=0.0,  W_d=1.0,  law="aging"),
        "dry_slip":        dict(Pi_d=0.0,  Pi_irr=0.0,  W_d=1.0,  law="slip"),
        "hm_tight_aging":  dict(Pi_d=0.40, Pi_irr=0.15, W_d=0.50, law="aging"),
        "hm_tight_slip":   dict(Pi_d=0.40, Pi_irr=0.15, W_d=0.50, law="slip"),
        "hm_chan_aging":   dict(Pi_d=0.40, Pi_irr=0.00, W_d=12.0, law="aging"),
        "hm_chan_slip":    dict(Pi_d=0.40, Pi_irr=0.00, W_d=12.0, law="slip"),
    }
    trough_crit = {}
    trough_drift = {}
    for name, cfg in trough_configs.items():
        crit_arr = np.zeros(len(Pi_w_grid))
        drift_arr = np.zeros(len(Pi_w_grid))
        for i, pw in enumerate(Pi_w_grid):
            fp = FastOrbitParams(
                k_hat=k_hat_base, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
                Pi_d=cfg["Pi_d"], Pi_irr=cfg["Pi_irr"], W_d=cfg["W_d"],
                A_LD=A_LD, Pi_Aeff=0.0, Pi_w=float(pw), law=cfg["law"],
            )
            out = find_critical_amplitude(fp, Pi_A_max=0.85, bisect_tol=2e-4)
            crit_arr[i] = out["Pi_Aeff_crit"]
            drift_arr[i] = out["delta_cyc_at_crit"] / fp.period if math.isfinite(out["delta_cyc_at_crit"]) else np.nan
            if math.isfinite(out["liouville_err"]):
                max_liouville_all = max(max_liouville_all, out["liouville_err"])
        trough_crit[name] = crit_arr
        trough_drift[name] = drift_arr

    # (b) Hydraulic Skin-Depth Filtering Window Expansion: Pi_A_well_crit vs Omega_h in [0.05, 100]
    #     Evaluated at parametric resonance Pi_w = 1.85 (~2*omega_0^{HM}, where both Aging and Slip
    #     exhibit clean period-doubling tongues) for R_k = 1 (initial) vs R_k = 25 (channeled).
    Omega_h_grid = np.geomspace(0.05, 100.0, 51)
    L_tilde_ref = GAMMA_2D * (B - 1.0) / k_hat_base
    Pi_diff_ref = 0.20     # W_d(Rk=1) ~ 0.23 (tight dilatant), W_d(Rk=25) ~ 5.5 (drained channeled)
    W_leak_ref = 0.01
    Omega_leak_ref = 0.02
    Pi_w_skin_ref = 1.85

    skin_well_crit = {}
    skin_H_abs = {}
    skin_ell_over_LR = {}
    for law in ("aging", "slip"):
        for rk_label, rk_val, pi_irr_val in [("Rk1", 1.0, 0.15), ("Rk25", 25.0, 0.0)]:
            wd_val = rk_val * Pi_diff_ref * (k_hat_base ** 2) + W_leak_ref
            fp = FastOrbitParams(
                k_hat=k_hat_base, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
                Pi_d=0.40, Pi_irr=pi_irr_val, W_d=wd_val,
                A_LD=A_LD, Pi_Aeff=0.0, Pi_w=Pi_w_skin_ref, law=law,
            )
            res_base = find_critical_amplitude(fp, Pi_A_max=0.85, bisect_tol=2e-4)
            aeff_crit = res_base["Pi_Aeff_crit"]
            if math.isfinite(res_base["liouville_err"]):
                max_liouville_all = max(max_liouville_all, res_base["liouville_err"])

            h_arr = np.zeros(len(Omega_h_grid))
            ell_arr = np.zeros(len(Omega_h_grid))
            well_arr = np.zeros(len(Omega_h_grid))
            for i, oh in enumerate(Omega_h_grid):
                H_abs, _, ell_LR = skin_depth_transfer(float(oh), R_k=rk_val, L_tilde=L_tilde_ref, Omega_leak=Omega_leak_ref)
                h_arr[i] = H_abs
                ell_arr[i] = ell_LR
                well_arr[i] = aeff_crit / max(H_abs, 1e-12)
            key = f"{law}_{rk_label}"
            skin_well_crit[key] = well_arr
            skin_H_abs[key] = h_arr
            skin_ell_over_LR[key] = ell_arr

    # (c) Slow-Timescale Permeability-Ratcheting Drift & N_crit Curves in Regime IV
    #     Sweep Pi_A_well at Omega_h = 8.0, Pi_w = 1.85 (parametric resonance), R_k_max = 25, k_hat_sys = 1.02
    #     so both Aging and Slip laws exhibit full Regime II -> Regime IV (finite N_crit) -> Regime III transitions
    ratchet_PiA_grid = np.geomspace(0.002, 0.20, 35)
    ratchet_Ncrit_aging = np.full(len(ratchet_PiA_grid), np.nan)
    ratchet_Ncrit_slip = np.full(len(ratchet_PiA_grid), np.nan)
    ratchet_dbar_aging = np.full(len(ratchet_PiA_grid), np.nan)
    ratchet_dbar_slip = np.full(len(ratchet_PiA_grid), np.nan)
    ratchet_regime_aging = []
    ratchet_regime_slip = []

    for i, pa in enumerate(ratchet_PiA_grid):
        for law, n_arr, d_arr, reg_list in [
            ("aging", ratchet_Ncrit_aging, ratchet_dbar_aging, ratchet_regime_aging),
            ("slip",  ratchet_Ncrit_slip,  ratchet_dbar_slip,  ratchet_regime_slip),
        ]:
            out = compute_ratcheting_ncrit(
                Pi_A_well=float(pa), Pi_w=Pi_w_skin_ref, Omega_h=8.0,
                R_k_max=25.0, delta_k_over_Dc=150.0, delta_dil_over_Dc=150.0,
                k_hat_sys=1.02, Pi_diff_base=0.20, W_leak=0.01, Omega_leak=0.02,
                B=B, Pi_d=0.40, Pi_irr_0=0.15, A_LD=A_LD, eta_hat=eta_hat,
                a=a, mu0=mu0, law=law, n_quad=14,
            )
            n_arr[i] = out["N_crit"]
            d_arr[i] = out["dbar_crit"]
            reg_list.append(out["regime"])
            if math.isfinite(out["max_liouville_err"]):
                max_liouville_all = max(max_liouville_all, out["max_liouville_err"])

    # (d) Exact Triaxial Apparatus Specialization: Noel (2019) & Mercuri & Rudnicki (2026) Contrast
    k_app, d_om, P_c = 62.9, 2e-3, 45.0
    kappa_mr = k_app * d_om / P_c
    p_inf = 0.22
    gamma_ac = -math.tan(math.radians(30.0))
    a_mr, mu0_mr, Omega_mr = 0.008, 0.54, 6.385e-9

    b_c_SS = a_mr + kappa_mr / (1.0 - p_inf)
    b_c_AC = a_mr + kappa_mr * ((1.0 + gamma_ac * mu0_mr) ** 2) / (1.0 - p_inf)

    tp_grid = np.array([6.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0, 80.0, 110.0, 150.0])
    triaxial_results = {}
    for mode, gam, b_val in [
        ("AC_slip_noLD",   gamma_ac, a_mr + 0.85 * (b_c_AC - a_mr)),
        ("AC_aging_noLD",  gamma_ac, a_mr + 0.85 * (b_c_AC - a_mr)),
        ("AC_slip_withLD", gamma_ac, a_mr + 0.85 * (b_c_AC - a_mr)),
        ("SS_slip_noLD",   0.0,      a_mr + 0.85 * (b_c_SS - a_mr)),
        ("SS_aging_noLD",  0.0,      a_mr + 0.85 * (b_c_SS - a_mr)),
    ]:
        law_m: LawType = "aging" if "aging" in mode else "slip"
        ald_m = 15.0 if "withLD" in mode else 0.0
        amp_MPa_arr = np.zeros(len(tp_grid))
        vareps_arr = np.zeros(len(tp_grid))
        for i, tp_val in enumerate(tp_grid):
            fp = FastOrbitParams(
                k_hat=kappa_mr / a_mr, B=b_val / a_mr, a=a_mr, mu0=mu0_mr,
                eta_hat=Omega_mr / a_mr, Pi_d=0.0, Pi_irr=0.0, W_d=1.0,
                A_LD=ald_m, Pi_Aeff=0.0, Pi_w=2.0 * math.pi / float(tp_val),
                p_bg=p_inf, gamma_tri=gam, law=law_m,
            )
            out = find_critical_amplitude(fp, Pi_A_max=0.72, bisect_tol=2e-4)
            amp_MPa_arr[i] = out["Pi_Aeff_crit"] * P_c
            vareps_arr[i] = out["Pi_Aeff_crit"] / p_inf
            if math.isfinite(out["liouville_err"]):
                max_liouville_all = max(max_liouville_all, out["liouville_err"])
        triaxial_results[f"{mode}_DeltaP_MPa"] = amp_MPa_arr
        triaxial_results[f"{mode}_vareps"] = vareps_arr

    b_sweep_mr = np.linspace(0.0084, 0.0113, 24)
    mr_AC_DeltaP = np.zeros(len(b_sweep_mr))
    mr_SS_DeltaP = np.zeros(len(b_sweep_mr))
    for i, bv in enumerate(b_sweep_mr):
        for gam, arr in [(gamma_ac, mr_AC_DeltaP), (0.0, mr_SS_DeltaP)]:
            fp = FastOrbitParams(
                k_hat=kappa_mr / a_mr, B=float(bv) / a_mr, a=a_mr, mu0=mu0_mr,
                eta_hat=Omega_mr / a_mr, Pi_d=0.0, Pi_irr=0.0, W_d=1.0,
                A_LD=0.0, Pi_Aeff=0.0, Pi_w=2.0 * math.pi / 20.0,
                p_bg=p_inf, gamma_tri=gam, law="slip",
            )
            out = find_critical_amplitude(fp, Pi_A_max=0.72, bisect_tol=2e-4)
            arr[i] = out["Pi_Aeff_crit"] * P_c
            if math.isfinite(out["liouville_err"]):
                max_liouville_all = max(max_liouville_all, out["liouville_err"])

    assert max_liouville_all < 1e-8, f"Global Liouville bound violated: {max_liouville_all}"

    _reg_map_code = {"II_safe_bounded": 2, "III_immediate": 3, "IV_delayed_ratcheting": 4}
    ratchet_code_aging = np.array([_reg_map_code.get(r, 0) for r in ratchet_regime_aging], dtype=np.int32)
    ratchet_code_slip = np.array([_reg_map_code.get(r, 0) for r in ratchet_regime_slip], dtype=np.int32)

    npz_path = RESULTS_DIR / "floquet_sweeps.npz"
    np.savez_compressed(
        npz_path,
        Pi_w_grid=Pi_w_grid,
        omega_0_ruina=omega_0_ruina,
        k_hat_base=k_hat_base,
        **{f"trough_crit_{k}": v for k, v in trough_crit.items()},
        **{f"trough_drift_{k}": v for k, v in trough_drift.items()},
        Omega_h_grid=Omega_h_grid,
        **{f"skin_well_crit_{k}": v for k, v in skin_well_crit.items()},
        **{f"skin_H_abs_{k}": v for k, v in skin_H_abs.items()},
        **{f"skin_ell_over_LR_{k}": v for k, v in skin_ell_over_LR.items()},
        ratchet_PiA_grid=ratchet_PiA_grid,
        ratchet_Ncrit_aging=ratchet_Ncrit_aging,
        ratchet_Ncrit_slip=ratchet_Ncrit_slip,
        ratchet_dbar_aging=ratchet_dbar_aging,
        ratchet_dbar_slip=ratchet_dbar_slip,
        ratchet_regime_code_aging=ratchet_code_aging,
        ratchet_regime_code_slip=ratchet_code_slip,
        tp_grid=tp_grid,
        b_c_AC=b_c_AC,
        b_c_SS=b_c_SS,
        b_sweep_mr=b_sweep_mr,
        mr_AC_DeltaP=mr_AC_DeltaP,
        mr_SS_DeltaP=mr_SS_DeltaP,
        **triaxial_results,
    )

    elapsed = time.perf_counter() - t0

    i_min_dry_a = int(np.argmin(trough_crit["dry_aging"]))
    i_min_dry_s = int(np.argmin(trough_crit["dry_slip"]))
    i_min_hm_a = int(np.argmin(trough_crit["hm_tight_aging"]))
    i_min_hm_s = int(np.argmin(trough_crit["hm_tight_slip"]))
    i_min_ch_a = int(np.argmin(trough_crit["hm_chan_aging"]))
    i_min_ch_s = int(np.argmin(trough_crit["hm_chan_slip"]))

    def _extract_contiguous_regimeIV_summary(
        reg_list: list, pia_grid: np.ndarray, ncrit_arr: np.ndarray
    ) -> Dict[str, object]:
        """Split Regime IV indices into strictly contiguous runs so Regime III tongues are never bridged."""
        idxs = [i for i, r in enumerate(reg_list) if r == "IV_delayed_ratcheting"]
        runs: list[list[int]] = []
        for idx in idxs:
            if not runs or idx != runs[-1][-1] + 1:
                runs.append([idx])
            else:
                runs[-1].append(idx)

        if not runs:
            return {
                "primary_contiguous_PiA_range": [],
                "primary_contiguous_Ncrit_range": [],
                "primary_index_span": [],
                "reentrant_period1_islands": [],
            }

        prim = runs[0]
        prim_n = [float(ncrit_arr[i]) for i in prim if math.isfinite(ncrit_arr[i])]
        islands = []
        for sec in runs[1:]:
            sec_n = [float(ncrit_arr[i]) for i in sec if math.isfinite(ncrit_arr[i])]
            islands.append({
                "PiA_range": [float(pia_grid[sec[0]]), float(pia_grid[sec[-1]])],
                "Ncrit_range": [min(sec_n), max(sec_n)] if sec_n else [],
                "index_span": [int(sec[0]), int(sec[-1])],
                "physical_mechanism": (
                    "Re-entrant period-1 synchronization island above the upper boundary of the 2:1 "
                    "period-doubling Arnold tongue (high-amplitude forcing re-locks Cycle-1 orbit to "
                    "rho_max < 1 before permeability ratcheting drives instability)."
                ),
            })

        return {
            "primary_contiguous_PiA_range": [float(pia_grid[prim[0]]), float(pia_grid[prim[-1]])],
            "primary_contiguous_Ncrit_range": [min(prim_n), max(prim_n)] if prim_n else [],
            "primary_index_span": [int(prim[0]), int(prim[-1])],
            "reentrant_period1_islands": islands,
        }

    r4_aging_info = _extract_contiguous_regimeIV_summary(ratchet_regime_aging, ratchet_PiA_grid, ratchet_Ncrit_aging)
    r4_slip_info = _extract_contiguous_regimeIV_summary(ratchet_regime_slip, ratchet_PiA_grid, ratchet_Ncrit_slip)
    # Check: primary Slip Regime IV upper bound must stay below Regime III entry
    assert len(r4_slip_info["primary_contiguous_PiA_range"]) == 2
    assert r4_slip_info["primary_contiguous_PiA_range"][1] < 0.030, (
        f"Slip primary Regime IV leaked across Regime III: {r4_slip_info}"
    )

    summary = {
        "runtime_seconds": round(elapsed, 3),
        "npz_file": str(npz_path),
        "max_liouville_error_across_all_sweeps": max_liouville_all,
        "resonant_trough_metrics": {
            "omega_0_ruina": omega_0_ruina,
            "dry_aging_min_PiA": float(trough_crit["dry_aging"][i_min_dry_a]),
            "dry_aging_res_Pi_w": float(Pi_w_grid[i_min_dry_a]),
            "dry_slip_min_PiA": float(trough_crit["dry_slip"][i_min_dry_s]),
            "dry_slip_res_Pi_w": float(Pi_w_grid[i_min_dry_s]),
            "hm_tight_aging_min_PiA": float(trough_crit["hm_tight_aging"][i_min_hm_a]),
            "hm_tight_aging_res_Pi_w": float(Pi_w_grid[i_min_hm_a]),
            "hm_tight_slip_min_PiA": float(trough_crit["hm_tight_slip"][i_min_hm_s]),
            "hm_tight_slip_res_Pi_w": float(Pi_w_grid[i_min_hm_s]),
            "hm_chan_aging_min_PiA": float(trough_crit["hm_chan_aging"][i_min_ch_a]),
            "hm_chan_slip_min_PiA": float(trough_crit["hm_chan_slip"][i_min_ch_s]),
            "dilatancy_protection_gain_aging": float(
                trough_crit["hm_tight_aging"][i_min_hm_a] / trough_crit["dry_aging"][i_min_dry_a]
            ),
            "channeling_erosion_ratio_aging": float(
                trough_crit["hm_chan_aging"][i_min_ch_a] / trough_crit["hm_tight_aging"][i_min_hm_a]
            ),
            "channeling_erosion_ratio_slip": float(
                trough_crit["hm_chan_slip"][i_min_ch_s] / trough_crit["hm_tight_slip"][i_min_hm_s]
            ),
        },
        "skin_depth_window_expansion": {
            "aging_Rk1_PiA_well_Omega005": float(skin_well_crit["aging_Rk1"][0]),
            "aging_Rk1_PiA_well_Omega100": float(skin_well_crit["aging_Rk1"][-1]),
            "expansion_factor_Omega005_to_100_aging": float(
                skin_well_crit["aging_Rk1"][-1] / skin_well_crit["aging_Rk1"][0]
            ),
            "permeability_erosion_factor_at_Omega100_aging": float(
                skin_well_crit["aging_Rk1"][-1] / skin_well_crit["aging_Rk25"][-1]
            ),
            "slip_Rk1_PiA_well_Omega005": float(skin_well_crit["slip_Rk1"][0]),
            "slip_Rk25_PiA_well_Omega005": float(skin_well_crit["slip_Rk25"][0]),
            "permeability_erosion_factor_at_Omega100_slip": float(
                skin_well_crit["slip_Rk1"][-1] / skin_well_crit["slip_Rk25"][-1]
            ),
        },
        "ratcheting_regimeIV_window": {
            "aging": r4_aging_info,
            "slip": r4_slip_info,
            "aging_RegimeIV_PiA_range": r4_aging_info["primary_contiguous_PiA_range"],
            "aging_RegimeIV_Ncrit_range": r4_aging_info["primary_contiguous_Ncrit_range"],
            "slip_RegimeIV_PiA_range": r4_slip_info["primary_contiguous_PiA_range"],
            "slip_RegimeIV_Ncrit_range": r4_slip_info["primary_contiguous_Ncrit_range"],
        },
        "triaxial_apparatus_MR2026_Noel2019": {
            "K_app_MPa_per_mm": k_app,
            "P_c_MPa": P_c,
            "gamma_tri": gamma_ac,
            "b_c_AC": b_c_AC,
            "b_c_SS": b_c_SS,
            "AC_vs_SS_critical_b_minus_a_ratio": (b_c_AC - a_mr) / (b_c_SS - a_mr),
            "AC_slip_DeltaP_crit_tp20_MPa": float(triaxial_results["AC_slip_noLD_DeltaP_MPa"][3]),
            "SS_slip_DeltaP_crit_tp20_MPa": float(triaxial_results["SS_slip_noLD_DeltaP_MPa"][3]),
            "AC_aging_DeltaP_crit_tp20_MPa": float(triaxial_results["AC_aging_noLD_DeltaP_MPa"][3]),
            "AC_slip_withLD_DeltaP_crit_tp20_MPa": float(triaxial_results["AC_slip_withLD_DeltaP_MPa"][3]),
        },
    }
    return summary


def main() -> None:
    print("Running Theorem 2 Floquet checks")
    ver = verify_floquet_engine()
    print(f"  [PASS] Analytical Jacobian FD max error        : {ver['max_jacobian_fd_error']:.3e} < 1e-8")
    print(f"  [PASS] Numba DOPRI5 vs SciPy DOP853 max error  : {ver['max_numba_vs_scipy_DOP853_error']:.3e} < 1e-8")
    print(f"  [PASS] Theorem 1 autonomous consistency err    : {ver['max_theorem1_autonomous_consistency_error']:.3e} < 1e-9")
    print(f"  [PASS] Forced orbits Liouville max error       : {ver['max_forced_liouville_error']:.3e} < 1e-8")
    print(f"  [PASS] Mercuri & Rudnicki (2026) RHS error     : {ver['mercuri_rudnicki2026_exact_rhs_error']:.3e} < 1e-12")

    print("\nGenerating Theorem 2 Floquet, Skin-Depth & Ratcheting Sweeps")
    sw = generate_theorem2_sweeps()
    print(f"  [PASS] Completed in {sw['runtime_seconds']} s; max Liouville error = {sw['max_liouville_error_across_all_sweeps']:.3e} < 1e-8")
    print("  Summary:", json.dumps(_to_jsonable(sw), indent=2, allow_nan=False))

    out = {"verifications": ver, "sweeps": sw}
    out_json = RESULTS_DIR / "floquet_verification.json"
    save_json(out_json, out)
    print(f"  Saved {out_json}")


if __name__ == "__main__":
    main()

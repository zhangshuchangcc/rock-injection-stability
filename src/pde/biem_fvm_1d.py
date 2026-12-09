"""1D planar fault spectral-BIEM and finite-volume nonlinear diffusion solver."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from .theory_reference import FaultPhysicalParams


# Numba-JIT Core Kernels (Machine-Precision Algebraic Solves & Conservative FVM)

@njit(cache=True)
def _recover_p_and_psi(
    delta: np.ndarray,
    psi_tilde: np.ndarray,
    m_arr: np.ndarray,
    psi_init: np.ndarray,
    S: float,
    eps_dil: float,
    dphi_max: float,
    delta_dil: float,
    alpha_LD: float,
    b: float,
    sigma_n0_eff: float,
    p0: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Invert exact conservative mass + Linker-Dieterich invariant relation at every cell:
      S * dp + (alpha_LD * eps_dil / b) * ln(1 - dp / sigma_n0_eff) = rhs_m
    where rhs_m = m + eps_dil*(psi_tilde - psi_init) - dphi_max*(1 - exp(-delta/delta_dil)).

    Returns (dp, sigma_eff, psi). Guaranteed strictly monotonic when chi_DLD < 1.
    """
    n = delta.shape[0]
    dp = np.empty(n, dtype=np.float64)
    sig_eff = np.empty(n, dtype=np.float64)
    psi = np.empty(n, dtype=np.float64)

    c_ld = (alpha_LD / b) if b > 0.0 else 0.0
    c_couple = c_ld * eps_dil
    sig_floor = 1.0e-4 * sigma_n0_eff  # prevent non-physical negative effective stress

    for i in range(n):
        d_pos = delta[i] if delta[i] > 0.0 else 0.0
        phi_irr = dphi_max * (1.0 - math.exp(-d_pos / delta_dil)) if dphi_max > 0.0 else 0.0
        rhs = m_arr[i] + eps_dil * (psi_tilde[i] - psi_init[i]) - phi_irr

        if c_couple == 0.0:
            dpi = rhs / S
            if sigma_n0_eff - dpi < sig_floor:
                dpi = sigma_n0_eff - sig_floor
            s_eff = sigma_n0_eff - dpi
            dp[i] = dpi
            sig_eff[i] = s_eff
            psi[i] = psi_tilde[i] - c_ld * math.log(s_eff / sigma_n0_eff)
        else:
            # Initial guess from linearized chi_DLD
            chi0 = c_couple / (S * sigma_n0_eff)
            dpi = rhs / (S * max(1.0 - chi0, 0.05))
            dp_max = sigma_n0_eff - sig_floor
            if dpi > 0.98 * dp_max:
                dpi = 0.98 * dp_max

            for _ in range(20):
                s_eff = sigma_n0_eff - dpi
                if s_eff < sig_floor:
                    dpi = dp_max
                    s_eff = sig_floor
                ratio = s_eff / sigma_n0_eff
                f_val = S * dpi + c_couple * math.log(ratio) - rhs
                df_val = S - c_couple / s_eff
                if df_val <= 1.0e-15 * S:
                    df_val = 1.0e-15 * S
                step = f_val / df_val
                dpi_new = dpi - step
                if dpi_new > dp_max:
                    dpi_new = 0.5 * (dpi + dp_max)
                dpi = dpi_new
                if abs(step) <= 1.0e-14 * (sigma_n0_eff + abs(dpi)):
                    break

            s_eff = max(sigma_n0_eff - dpi, sig_floor)
            dp[i] = sigma_n0_eff - s_eff
            sig_eff[i] = s_eff
            psi[i] = psi_tilde[i] - c_ld * math.log(s_eff / sigma_n0_eff)

    return dp, sig_eff, psi


@njit(cache=True)
def _solve_arcsinh_momentum_vec(
    tau_el: np.ndarray,
    sig_eff: np.ndarray,
    psi: np.ndarray,
    a_arr: np.ndarray,
    b: float,
    mu0: float,
    V0: float,
    eta_rad: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Overflow-safe convex Newton solver for vectorized arcsinh RSF + radiation damping:
      a_i * sig_eff * X + eta_rad * V0 * (exp(X - Y) - exp(-(X + Y))) = |tau_el|
    where Y = (mu0 + b * psi) / a_i, V = sgn(tau_el) * V0 * (exp(X - Y) - exp(-(X + Y))).

    Supports spatially varying a(x) (velocity-strengthening flanks or thermal a-b sign reversal).
    Returns (V, dV_dtau, dV_dpsi, dV_dsigeff) exact analytical sensitivities.
    """
    n = tau_el.shape[0]
    V_out = np.empty(n, dtype=np.float64)
    dV_dtau = np.empty(n, dtype=np.float64)
    dV_dpsi = np.empty(n, dtype=np.float64)
    dV_dsig = np.empty(n, dtype=np.float64)

    for i in range(n):
        a = a_arr[i]
        t_el = tau_el[i]
        s_eff = sig_eff[i]
        a_sig = a * s_eff
        Y = (mu0 + b * psi[i]) / a

        if abs(t_el) < 1.0e-30:
            V_out[i] = 0.0
            dV_dX0 = 2.0 * V0 * math.exp(max(-Y, -300.0))
            denom0 = a_sig + eta_rad * dV_dX0
            dV_dtau[i] = dV_dX0 / denom0
            dV_dpsi[i] = 0.0
            dV_dsig[i] = 0.0
            continue

        sgn = 1.0 if t_el > 0.0 else -1.0
        t_abs = abs(t_el)

        # Guaranteed upper bracket X0 >= X* (convex on X >= 0 => monotone quadratic convergence)
        X1 = t_abs / a_sig
        if eta_rad > 0.0:
            q = math.log(t_abs / (2.0 * eta_rad * V0)) + Y
            if q > 20.0:
                X2 = q + 0.6931471805599453
            elif q < -20.0:
                X2 = math.exp(q)
            else:
                X2 = math.asinh(math.exp(q))
            X = X1 if X1 < X2 else X2
        else:
            X = X1

        for _ in range(30):
            arg_p = X - Y
            arg_m = -(X + Y)
            ep = math.exp(arg_p) if arg_p > -300.0 else 0.0
            em = math.exp(arg_m) if arg_m > -300.0 else 0.0
            V_mag = V0 * (ep - em)
            dV_dX = V0 * (ep + em)
            g = a_sig * X + eta_rad * V_mag - t_abs
            dg = a_sig + eta_rad * dV_dX
            dX = g / dg
            X = X - dX
            if abs(dX) <= 1.0e-14 * (1.0 + abs(X)) and abs(g) <= 1.0e-13 * (t_abs + 1.0):
                break

        arg_p = X - Y
        arg_m = -(X + Y)
        ep = math.exp(arg_p) if arg_p > -300.0 else 0.0
        em = math.exp(arg_m) if arg_m > -300.0 else 0.0
        V_mag = V0 * (ep - em)
        dV_dX = V0 * (ep + em)
        dg = a_sig + eta_rad * dV_dX

        V_out[i] = sgn * V_mag
        dV_dtau[i] = dV_dX / dg
        dV_dsig[i] = -sgn * (a * X * dV_dX) / dg
        dV_dpsi[i] = -sgn * (b * s_eff * V_mag) / dg

    return V_out, dV_dtau, dV_dpsi, dV_dsig


@njit(cache=True)
def _compute_perm_and_fvm_flux(
    delta: np.ndarray,
    psi: np.ndarray,
    psi_init: np.ndarray,
    dp: np.ndarray,
    sig_eff: np.ndarray,
    dx: float,
    k0: float,
    eta_f: float,
    R_k: float,
    delta_k: float,
    sigma_k: float,
    eps_dil: float,
    dphi_max: float,
    delta_dil: float,
    phi0: float,
    n_perm: float,
    bc_type: int,  # 0 = periodic, 1 = zero-flux (Neumann), 2 = fixed ambient dp=0 (Dirichlet)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Compute cell permeability k_i, conservative FVM flux divergence div_q_i = (q_{i+1/2}-q_{i-1/2})/dx,
    and face transmissivities T_face (length n+1) for exact mass conservation and Jacobian assembly.

    Returns (k_arr, div_q, T_face, q_left_bnd, q_right_bnd).
    """
    n = delta.shape[0]
    k_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        d_pos = delta[i] if delta[i] > 0.0 else 0.0
        # stress_fac = exp(-(sig_eff - sigma_n0_eff)/sigma_k) = exp(+dp/sigma_k)
        stress_fac = math.exp(dp[i] / sigma_k)
        slip_fac = 1.0 + (R_k - 1.0) * (1.0 - math.exp(-d_pos / delta_k))
        if n_perm != 0.0:
            phi_irr = dphi_max * (1.0 - math.exp(-d_pos / delta_dil)) if dphi_max > 0.0 else 0.0
            phi_pl = -eps_dil * (psi[i] - psi_init[i]) + phi_irr
            por_arg = 1.0 + phi_pl / phi0
            if por_arg < 0.1:
                por_arg = 0.1
            por_fac = por_arg ** n_perm
        else:
            por_fac = 1.0
        k_arr[i] = k0 * stress_fac * slip_fac * por_fac

    T_face = np.zeros(n + 1, dtype=np.float64)
    div_q = np.empty(n, dtype=np.float64)

    # Interior faces i+1/2 for i = 0.. n-2 -> stored at T_face[i+1]
    inv_etadx = 1.0 / (eta_f * dx)
    for i in range(n - 1):
        ki = k_arr[i]
        kr = k_arr[i + 1]
        T_face[i + 1] = (2.0 * ki * kr / (ki + kr)) * inv_etadx

    # Boundary faces T_face[0] (left) and T_face[n] (right)
    if bc_type == 0:
        # Periodic wrap between cell n-1 and cell 0
        T_wrap = (2.0 * k_arr[n - 1] * k_arr[0] / (k_arr[n - 1] + k_arr[0])) * inv_etadx
        T_face[0] = T_wrap
        T_face[n] = T_wrap
        q_left = -T_wrap * (dp[0] - dp[n - 1])
        q_right = q_left
    elif bc_type == 1:
        # Zero-flux Neumann
        T_face[0] = 0.0
        T_face[n] = 0.0
        q_left = 0.0
        q_right = 0.0
    else:
        # Fixed ambient pressure dp = 0 at domain edges (distance dx/2 to boundary face)
        T_face[0] = 2.0 * k_arr[0] * inv_etadx
        T_face[n] = 2.0 * k_arr[n - 1] * inv_etadx
        q_left = -T_face[0] * (dp[0] - 0.0)
        q_right = -T_face[n] * (0.0 - dp[n - 1])

    inv_dx = 1.0 / dx
    for i in range(n):
        if i == 0:
            qf_l = q_left
        else:
            qf_l = -T_face[i] * (dp[i] - dp[i - 1])
        if i == n - 1:
            qf_r = q_right
        else:
            qf_r = -T_face[i + 1] * (dp[i + 1] - dp[i])
        div_q[i] = (qf_r - qf_l) * inv_dx

    return k_arr, div_q, T_face, q_left, q_right


@njit(cache=True)
def _compute_g_psi(
    V: np.ndarray,
    psi: np.ndarray,
    V0: float,
    Dc: float,
    law_id: int,  # 0 = aging, 1 = slip
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute g_psi(V, psi) and partial derivatives (dg_dV, dg_dpsi)."""
    n = V.shape[0]
    g = np.empty(n, dtype=np.float64)
    dg_dV = np.empty(n, dtype=np.float64)
    dg_dpsi = np.empty(n, dtype=np.float64)
    inv_Dc = 1.0 / Dc

    if law_id == 0:
        # Aging law: g = (V0/Dc)*exp(-psi) - |V|/Dc
        for i in range(n):
            v_abs = abs(V[i])
            sgn = 1.0 if V[i] >= 0.0 else -1.0
            p_clamped = psi[i]
            if p_clamped < -60.0:
                p_clamped = -60.0
            elif p_clamped > 60.0:
                p_clamped = 60.0
            e_mp = math.exp(-p_clamped)
            g[i] = (V0 * inv_Dc) * e_mp - v_abs * inv_Dc
            dg_dV[i] = -sgn * inv_Dc
            dg_dpsi[i] = -(V0 * inv_Dc) * e_mp
    else:
        # Slip law: g = -(|V|/Dc) * (ln(|V|/V0) + psi)
        for i in range(n):
            v_abs = abs(V[i])
            sgn = 1.0 if V[i] >= 0.0 else -1.0
            if v_abs > 1.0e-300:
                ln_term = math.log(v_abs / V0) + psi[i]
                g[i] = -(v_abs * inv_Dc) * ln_term
                dg_dV[i] = -sgn * inv_Dc * (ln_term + 1.0)
                dg_dpsi[i] = -v_abs * inv_Dc
            else:
                g[i] = 0.0
                dg_dV[i] = 0.0
                dg_dpsi[i] = 0.0

    return g, dg_dV, dg_dpsi


@njit(cache=True)
def _assemble_sparse_jac_values(
    rows: np.ndarray,
    cols: np.ndarray,
    n: int,
    bw: int,
    K_band: np.ndarray,  # K_band[d + bw] = elastic kernel entry K_{i, i+d} for d in [-bw, bw]
    dV_dtau: np.ndarray,
    dV_dpsi: np.ndarray,
    dV_dsig: np.ndarray,
    dg_dV: np.ndarray,
    dg_dpsi: np.ndarray,
    T_face: np.ndarray,
    dp: np.ndarray,
    sig_eff: np.ndarray,
    delta: np.ndarray,
    dx: float,
    S: float,
    eps_dil: float,
    dphi_max: float,
    delta_dil: float,
    alpha_LD: float,
    b: float,
    t_leak: float,
    w_src: np.ndarray,
    W_well_now: float,
    bc_type: int,
) -> np.ndarray:
    """
    Assemble fast exact local + tridiagonal-diffusion + banded-elastic Jacobian values
    for interleaved state layout [delta_0..n-1, psi_tilde_0..n-1, m_0..n-1].
    Used strictly as the Newton matrix in BDF/Radau while residuals remain exact FFT-BIEM.
    """
    # Local thermodynamic sensitivities of (dp, psi) wrt (delta, psi_tilde, m):
    #   S_eff * d(dp) = dm + eps_dil*d(psi_tilde) - beta_irr*d(delta)
    #   where S_eff = S - alpha_LD*eps_dil/(b*sig_eff)
    #   d(sig_eff) = -d(dp)
    #   d(psi) = d(psi_tilde) + (alpha_LD/(b*sig_eff))*d(dp)
    c_ld = (alpha_LD / b) if b > 0.0 else 0.0
    c_couple = c_ld * eps_dil
    inv_dx = 1.0 / dx
    inv_tleak = 1.0 / t_leak

    ddp_dm = np.empty(n, dtype=np.float64)
    ddp_dpt = np.empty(n, dtype=np.float64)
    ddp_ddel = np.empty(n, dtype=np.float64)
    dpsi_dm = np.empty(n, dtype=np.float64)
    dpsi_dpt = np.empty(n, dtype=np.float64)
    dpsi_ddel = np.empty(n, dtype=np.float64)

    for i in range(n):
        s_eff = sig_eff[i]
        S_eff = S - c_couple / s_eff
        if S_eff < 1.0e-12 * S:
            S_eff = 1.0e-12 * S
        inv_Seff = 1.0 / S_eff
        d_pos = delta[i] if delta[i] > 0.0 else 0.0
        beta_irr = (dphi_max / delta_dil) * math.exp(-d_pos / delta_dil) if dphi_max > 0.0 else 0.0

        ddp_dm[i] = inv_Seff
        ddp_dpt[i] = eps_dil * inv_Seff
        ddp_ddel[i] = -beta_irr * inv_Seff

        ld_s = c_ld / s_eff
        dpsi_dm[i] = ld_s * ddp_dm[i]
        dpsi_dpt[i] = 1.0 + ld_s * ddp_dpt[i]
        dpsi_ddel[i] = ld_s * ddp_ddel[i]

    # Total local derivatives of V_i wrt local (delta_i [thermo part], psi_tilde_i, m_i)
    dV_ddel_loc = np.empty(n, dtype=np.float64)
    dV_dpt = np.empty(n, dtype=np.float64)
    dV_dm = np.empty(n, dtype=np.float64)
    for i in range(n):
        dV_ddel_loc[i] = dV_dpsi[i] * dpsi_ddel[i] - dV_dsig[i] * ddp_ddel[i]
        dV_dpt[i] = dV_dpsi[i] * dpsi_dpt[i] - dV_dsig[i] * ddp_dpt[i]
        dV_dm[i] = dV_dpsi[i] * dpsi_dm[i] - dV_dsig[i] * ddp_dm[i]

    # Fill values aligned with prebuilt (rows, cols) pattern
    nnz = rows.shape[0]
    vals = np.zeros(nnz, dtype=np.float64)

    for idx in range(nnz):
        r = rows[idx]
        c = cols[idx]
        rb = r // n   # row block: 0=delta, 1=psi_tilde, 2=m
        cb = c // n   # col block: 0=delta, 1=psi_tilde, 2=m
        i = r - rb * n
        j = c - cb * n

        if rb == 0:
            # d(delta_dot_i)/d(...) = d(V_i)/d(...)
            if cb == 0:
                # Banded elastic coupling + local thermo
                d = j - i
                if bc_type == 0:
                    if d > n // 2:
                        d -= n
                    elif d < -n // 2:
                        d += n
                val = dV_dtau[i] * K_band[d + bw]
                if i == j:
                    val += dV_ddel_loc[i]
                vals[idx] = val
            elif cb == 1:
                vals[idx] = dV_dpt[i]
            else:
                vals[idx] = dV_dm[i]

        elif rb == 1:
            # d(psi_tilde_dot_i)/d(...) = dg_dV_i * dV_i/d(...) + dg_dpsi_i * dpsi_i/d(...)
            if cb == 0:
                d = j - i
                if bc_type == 0:
                    if d > n // 2:
                        d -= n
                    elif d < -n // 2:
                        d += n
                val = dg_dV[i] * dV_dtau[i] * K_band[d + bw]
                if i == j:
                    val += dg_dV[i] * dV_ddel_loc[i] + dg_dpsi[i] * dpsi_ddel[i]
                vals[idx] = val
            elif cb == 1:
                vals[idx] = dg_dV[i] * dV_dpt[i] + dg_dpsi[i] * dpsi_dpt[i]
            else:
                vals[idx] = dg_dV[i] * dV_dm[i] + dg_dpsi[i] * dpsi_dm[i]

        else:
            # rb == 2: d(m_dot_i)/d(...)
            # m_dot_i = -(qf_{i+1/2} - qf_{i-1/2})/dx - (S/t_leak)*dp_i + W_well*w_src_i*(p_well - dp_i)
            # Linear part in dp:
            #   d(m_dot_i)/d(dp_i) = -(T_face[i] + T_face[i+1])/dx - S/t_leak - W_well*w_src_i
            #   d(m_dot_i)/d(dp_{i-1}) = +T_face[i]/dx (or wrap)
            #   d(m_dot_i)/d(dp_{i+1}) = +T_face[i+1]/dx (or wrap)
            coeff_dp = 0.0
            if i == j:
                coeff_dp = -(T_face[i] + T_face[i + 1]) * inv_dx - S * inv_tleak - W_well_now * w_src[i]
            elif j == i - 1 or (bc_type == 0 and i == 0 and j == n - 1):
                coeff_dp = T_face[i] * inv_dx
            elif j == i + 1 or (bc_type == 0 and i == n - 1 and j == 0):
                coeff_dp = T_face[i + 1] * inv_dx

            if cb == 0:
                vals[idx] = coeff_dp * ddp_ddel[j]
            elif cb == 1:
                vals[idx] = coeff_dp * ddp_dpt[j]
            else:
                vals[idx] = coeff_dp * ddp_dm[j]

    return vals


def _build_sparse_jac_pattern(n: int, bw: int, bc_type: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute sparsity pattern (rows, cols) for the 3n x 3n block Jacobian."""
    rows_list = []
    cols_list = []

    # Blocks (0,0) and (1,0): banded elastic coupling |d| <= bw
    for rb in (0, 1):
        r_off = rb * n
        for i in range(n):
            for d in range(-bw, bw + 1):
                j = i + d
                if bc_type == 0:
                    j = j % n
                    rows_list.append(r_off + i)
                    cols_list.append(j)
                elif 0 <= j < n:
                    rows_list.append(r_off + i)
                    cols_list.append(j)

    # Diagonal blocks (0,1), (0,2), (1,1), (1,2)
    for rb in (0, 1):
        for cb in (1, 2):
            r_off = rb * n
            c_off = cb * n
            for i in range(n):
                rows_list.append(r_off + i)
                cols_list.append(c_off + i)

    # Row block 2 (m_dot): tridiagonal in (delta, psi_tilde, m) via dp
    r_off = 2 * n
    for cb in (0, 1, 2):
        c_off = cb * n
        for i in range(n):
            for d in (-1, 0, 1):
                j = i + d
                if bc_type == 0:
                    j = j % n
                    rows_list.append(r_off + i)
                    cols_list.append(c_off + j)
                elif 0 <= j < n:
                    rows_list.append(r_off + i)
                    cols_list.append(c_off + j)

    return np.array(rows_list, dtype=np.int32), np.array(cols_list, dtype=np.int32)


# Forcing Protocols (Monotonic Ramp, Cyclic Harmonic, Shut-In / Flowback, Uniform)

@dataclass
class InjectionProtocol:
    """Flexible mass-conservative fluid injection / pressurization protocol."""

    mode: str = "well_pressure"
    # Modes:
    #   "well_pressure": Robin wellbore conductance q = W_well * w(x) * (dp_well(t) - dp)
    #   "well_flux": Prescribed flux q = Q_inj(t) * w(x)
    #   "uniform_ramp": Spatially uniform pressurization rate S * p_dot0 (exact Theorem 1 test)
    #   "shutin_flowback": Pressure/flux ramp up to t_shutin, then shut-in (W=0) or active flowback

    sigma_src: float = 1.0          # Physical Gaussian source half-width [m]
    W_well: float = 0.0             # Wellbore conductance [m / (Pa*s)] (auto-scaled if <= 0)
    dp_rate: float = 0.0            # Monotonic wellhead pressure ramp rate [Pa/s]
    tau_rate: float = 0.0           # Optional uniform remote shear-stress rate [Pa/s] (0 for fixed tau0)
    dp_max: float = 1.0e12          # Optional cap on ramp pressure [Pa]
    dp_mean: float = 0.0            # Cyclic mean overpressure [Pa]
    dp_amp: float = 0.0             # Cyclic pressure amplitude [Pa]
    omega: float = 0.0              # Cyclic angular frequency [rad/s]
    Q_inj: float = 0.0              # Prescribed flux rate [m/s] (integral of q_inj dx)
    Q_flowback: float = 0.0         # Prescribed flowback flux rate [m/s] (< 0 withdraws fluid) for t > t_shutin
    t_shutin: float = 1.0e30        # Shut-in / flowback switch time [s]
    flowback_dp: Optional[float] = None  # If None -> zero-flux shut-in; if float -> active flowback wellhead dp
    W_flowback: Optional[float] = None   # Wellbore conductance during flowback
    ramp_cycles: float = 0.0        # Optional smooth start ramp over N cycles


# Main 1D Planar Spectral-BIEM + Conservative FVM Solver Class

class PlanarFaultBIEMFVMSolver:
    """
    Unapproximated 1D Planar Fault Spectral-BIEM + Conservative FVM Solver.

    Evolves y = [delta (N), psi_tilde (N), m (N), Q_in (1), Q_leak (1), Q_bnd (1)]
    so discrete global fluid mass conservation is monitored continuously to < 1e-10
    """

    def __init__(
        self,
        params: FaultPhysicalParams,
        Nx: int = 256,
        L_dom: Optional[float] = None,
        bc_type: str = "dirichlet",  # "periodic", "neumann", "dirichlet"
        jac_bandwidth: int = 12,
        a_minus_b_profile: Optional[np.ndarray] = None,  # Optional spatial heterogeneity in a(x)
        k0_backslip: float = 0.0,    # Optional k=0 uniform-mode backslip stiffness (0 for unbounded fault)
        V_pl: float = 0.0,           # Background plate velocity for k=0 backslip mode (0 if k0_backslip==0)
    ):
        self.params = params
        self.Nx = int(Nx)
        if L_dom is None:
            L_dom = 16.0 * params.L_R if math.isfinite(params.L_R) else 100.0
        self.L_dom = float(L_dom)
        self.dx = self.L_dom / self.Nx
        # Cell centers spanning [-L_dom/2 + dx/2, +L_dom/2 - dx/2]
        self.x = (np.arange(self.Nx) + 0.5) * self.dx - 0.5 * self.L_dom

        bc_map = {"periodic": 0, "neumann": 1, "dirichlet": 2}
        if bc_type not in bc_map:
            raise ValueError(f"Invalid bc_type={bc_type}")
        self.bc_type = bc_map[bc_type]
        self.bc_name = bc_type
        self.law_id = 0 if params.law == "aging" else 1
        self.k0_backslip = float(k0_backslip)
        self.V_pl = float(V_pl)

        # Exact FFT Hilbert-transform elastic stiffness multiplier: -0.5 * G* * |kappa_w|
        freqs = np.fft.rfftfreq(self.Nx, d=self.dx)
        self.kappa_w = 2.0 * np.pi * freqs
        self.K_hat = -0.5 * params.G_star * np.abs(self.kappa_w)
        if self.k0_backslip > 0.0:
            self.K_hat[0] = -self.k0_backslip

        # Extract exact real-space banded elastic kernel K_band[d + bw] for fast sparse Jacobian
        self.bw = min(int(jac_bandwidth), self.Nx // 2 - 1)
        e0 = np.zeros(self.Nx, dtype=np.float64)
        e0[0] = 1.0
        col0 = np.fft.irfft(self.K_hat * np.fft.rfft(e0), n=self.Nx)
        self.K_band = np.zeros(2 * self.bw + 1, dtype=np.float64)
        for d in range(-self.bw, self.bw + 1):
            self.K_band[d + self.bw] = col0[d % self.Nx]

        # Precompute sparse Jacobian pattern for 3*Nx (+ 3 scalar budget entries left uncoupled)
        self._jac_rows, self._jac_cols = _build_sparse_jac_pattern(self.Nx, self.bw, self.bc_type)
        # Spatially varying a(x) vector (defaults to uniform params.a)
        if a_minus_b_profile is not None:
            self.a_arr = np.asarray(a_minus_b_profile, dtype=np.float64).copy()
            assert self.a_arr.shape == (self.Nx,)
        else:
            self.a_arr = np.full(self.Nx, params.a, dtype=np.float64)

    def elastic_shear_stress(self, delta: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Exact FFT Hilbert-transform nonlocal elastic shear stress change L_el[delta]."""
        if self.k0_backslip > 0.0:
            return np.fft.irfft(self.K_hat * np.fft.rfft(delta - self.V_pl * t), n=self.Nx)
        return np.fft.irfft(self.K_hat * np.fft.rfft(delta), n=self.Nx)

    def _source_weights(self, sigma_src: float) -> np.ndarray:
        """Normalized smoothed Gaussian source w(x) satisfying sum(w) * dx == 1."""
        sig = max(sigma_src, 1.5 * self.dx)
        w = np.exp(-0.5 * (self.x / sig) ** 2)
        w /= (np.sum(w) * self.dx)
        return w

    def verify_momentum_residual(
        self,
        delta: np.ndarray,
        psi_tilde: np.ndarray,
        m_arr: np.ndarray,
        psi_init: np.ndarray,
        t: float = 0.0,
        tau_shift: float = 0.0,
    ) -> float:
        """Return max relative algebraic residual of tau_0 + L_el[delta] - eta_rad*V = mu(V,psi)*sig_eff."""
        p = self.params
        dp, sig_eff, psi = _recover_p_and_psi(
            delta, psi_tilde, m_arr, psi_init,
            p.S, p.eps_dil, p.dphi_max, p.delta_dil,
            p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
        )
        tau_el = (p.tau0 + tau_shift) + self.elastic_shear_stress(delta, t)
        V, _, _, _ = _solve_arcsinh_momentum_vec(
            tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
        )
        # Recompute exact mu(V, psi) independently in overflow-safe log space
        res = np.zeros(self.Nx)
        for i in range(self.Nx):
            ai = self.a_arr[i]
            Y = (p.mu0 + p.b * psi[i]) / ai
            v_abs = abs(V[i])
            sgn = 1.0 if V[i] >= 0.0 else -1.0
            if v_abs == 0.0:
                mu_val = 0.0
            else:
                q = math.log(v_abs / (2.0 * p.V0)) + Y
                asinh_val = q + math.log(2.0) + 0.25 * math.exp(-2.0 * q) if q > 20.0 else (
                    math.exp(q) if q < -20.0 else math.asinh(math.exp(q))
                )
                mu_val = sgn * ai * asinh_val
            lhs = tau_el[i] - p.eta_rad * V[i]
            rhs = mu_val * sig_eff[i]
            res[i] = abs(lhs - rhs) / max(abs(tau_el[i]), 1.0)
        return float(np.max(res))

    def run(
        self,
        t_end: float,
        protocol: InjectionProtocol,
        delta_init: Optional[np.ndarray] = None,
        psi_init: Optional[np.ndarray] = None,
        dp_init: Optional[np.ndarray] = None,
        rtol: float = 1.0e-7,
        atol: float = 1.0e-9,
        method: str = "BDF",
        max_step: Optional[float] = None,
        stop_on_runaway: bool = False,
        V_runaway: float = 1.0e-2,
        n_snapshots: int = 80,
        save_fields: bool = False,
    ) -> Dict[str, object]:
        """
        Integrate the full coupled 1D Spectral-BIEM + Conservative FVM PDE system.

        Returns rich diagnostics dictionary including:
          - global discrete fluid mass conservation error (max over entire trajectory)
          - algebraic momentum-balance residual (< 1e-13)
          - Peak slip rate history V_max(t), nucleation onset time t_nuc, active patch length L_nuc
          - Optional full spatio-temporal field arrays (x, t, delta, V, p, k, phi_pl)
        """
        p = self.params
        n = self.Nx

        # Initial conditions
        d0 = np.zeros(n, dtype=np.float64) if delta_init is None else np.asarray(delta_init, dtype=np.float64).copy()
        dp0 = np.zeros(n, dtype=np.float64) if dp_init is None else np.asarray(dp_init, dtype=np.float64).copy()
        if psi_init is None:
            # Equilibrium steady state consistent with tau0 and sigma_n0_eff
            # tau0 = (mu0 + a*ln(V_init/V0) + b*psi_init) * sigma_n0_eff
            # Default: psi_init = 0 if tau0 == mu0*sigma_n0_eff, else solve steady state psi = -ln(V/V0)
            if abs(p.tau0 - p.mu0 * p.sigma_n0_eff) < 1e-6 * p.sigma_n0_eff:
                ps0 = np.zeros(n, dtype=np.float64)
            else:
                # Subcritical initial fault: steady state V_init satisfies (a-b)*ln(V_init/V0) = tau0/sigma_n0_eff - mu0
                # For b > a, steady-state friction increases at lower V, so subcritical tau0 < mu0*sig0 corresponds
                # to healed/locked state psi_init = (mu_req - mu0 - a*ln(V_bg/V0))/b with tiny V_bg = 1e-3*V0
                # OR simply psi_init = 0 so initial V = V0 * exp((tau0/sig0 - mu0)/a) << V0 (naturally locked).
                ps0 = np.zeros(n, dtype=np.float64)
        else:
            ps0 = np.asarray(psi_init, dtype=np.float64).copy()

        sig0_arr = p.sigma_n0_eff - dp0
        c_ld_init = (p.alpha_LD / p.b) if p.b > 0.0 else 0.0
        psi_tilde0 = ps0 + c_ld_init * np.log(sig0_arr / p.sigma_n0_eff)
        phi_irr0 = p.dphi_max * (1.0 - np.exp(-np.maximum(d0, 0.0) / p.delta_dil)) if p.dphi_max > 0 else np.zeros(n)
        m0 = p.S * dp0 + phi_irr0

        # Source weights and auto wellbore conductance
        w_src = self._source_weights(protocol.sigma_src)
        if protocol.W_well > 0.0:
            W_well_base = protocol.W_well
        else:
            # High conductance ensuring tight wellhead pressure tracking even across R_k jumps
            k_ref = max(p.k0 * max(p.R_k, 1.0), 1e-18)
            W_well_base = 80.0 * k_ref / (p.eta_f * max(protocol.sigma_src, self.dx))

        def eval_forcing(t: float, dp_arr: np.ndarray) -> Tuple[np.ndarray, float]:
            """Return (q_inj_arr [1/s], W_well_active [m/(Pa*s)])."""
            mode = protocol.mode
            if mode == "uniform_ramp":
                # Uniform pressurization source producing exact linear background ramp dp_base(t) = dp_rate * t
                q_arr = np.full(
                    n,
                    p.S * protocol.dp_rate + (p.S / p.t_leak) * (protocol.dp_rate * t),
                    dtype=np.float64,
                )
                return q_arr, 0.0

            elif mode == "well_flux":
                q_tot = protocol.Q_inj if t <= protocol.t_shutin else protocol.Q_flowback
                return q_tot * w_src, 0.0

            elif mode == "harmonic_bulk":
                # Spatially uniform harmonic pressurization forcing (with optional smooth startup ramp
                # matching adiabatic continuation onto the periodic orbit) while keeping full
                # nonlinear FVM diffusion, dilatancy, and k(delta) without linearization.
                w = protocol.omega
                env = 1.0
                denv = 0.0
                if protocol.ramp_cycles > 0.0 and w > 0.0:
                    T_ramp = protocol.ramp_cycles * (2.0 * math.pi / w)
                    if t < T_ramp:
                        env = 0.5 * (1.0 - math.cos(math.pi * t / T_ramp))
                        denv = 0.5 * (math.pi / T_ramp) * math.sin(math.pi * t / T_ramp)
                dp_ext = protocol.dp_mean + env * protocol.dp_amp * math.sin(w * t)
                dp_ext_dot = protocol.dp_amp * (denv * math.sin(w * t) + env * w * math.cos(w * t))
                q_val = p.S * dp_ext_dot + (p.S / p.t_leak) * dp_ext
                return np.full(n, q_val, dtype=np.float64), 0.0

            elif mode == "well_pressure":
                dp_w = protocol.dp_mean + min(protocol.dp_rate * t, protocol.dp_max)
                if protocol.dp_amp != 0.0 and protocol.omega > 0.0:
                    env = 1.0
                    if protocol.ramp_cycles > 0.0:
                        T_ramp = protocol.ramp_cycles * (2.0 * math.pi / protocol.omega)
                        if t < T_ramp:
                            env = 0.5 * (1.0 - math.cos(math.pi * t / T_ramp))
                    dp_w += env * protocol.dp_amp * math.sin(protocol.omega * t)
                return W_well_base * w_src * (dp_w - dp_arr), W_well_base

            elif mode == "shutin_flowback":
                if t <= protocol.t_shutin:
                    dp_w = protocol.dp_mean + min(protocol.dp_rate * t, protocol.dp_max)
                    if protocol.dp_amp != 0.0 and protocol.omega > 0.0:
                        dp_w += protocol.dp_amp * math.sin(protocol.omega * t)
                    return W_well_base * w_src * (dp_w - dp_arr), W_well_base
                else:
                    if protocol.flowback_dp is None:
                        # Sealed wellbore: zero-flow shut-in
                        return np.zeros(n, dtype=np.float64), 0.0
                    else:
                        W_fb = W_well_base if protocol.W_flowback is None else protocol.W_flowback
                        return W_fb * w_src * (protocol.flowback_dp - dp_arr), W_fb
            else:
                raise ValueError(f"Unknown injection protocol mode: {mode}")

        # Full state vector y = [delta (n), psi_tilde (n), m (n), Q_in (1), Q_leak (1), Q_bnd (1)]
        y0 = np.concatenate([d0, psi_tilde0, m0, np.zeros(3, dtype=np.float64)])
        N_tot = 3 * n + 3

        # Track instantaneous diagnostics & peak velocity
        diag_state = {
            "n_rhs": 0,
            "n_jac": 0,
            "max_V": 0.0,
            "t_nuc": float("nan"),
            "L_nuc": float("nan"),
        }

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            diag_state["n_rhs"] += 1
            delta = y[:n]
            psi_tilde = y[n:2 * n]
            m_arr = y[2 * n:3 * n]

            dp, sig_eff, psi = _recover_p_and_psi(
                delta, psi_tilde, m_arr, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el = (p.tau0 + protocol.tau_rate * t) + self.elastic_shear_stress(delta, t)
            V, _, _, _ = _solve_arcsinh_momentum_vec(
                tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            g_psi, _, _ = _compute_g_psi(V, psi, p.V0, p.Dc, self.law_id)
            _, div_q, _, q_left, q_right = _compute_perm_and_fvm_flux(
                delta, psi, ps0, dp, sig_eff, self.dx,
                p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.bc_type,
            )
            q_inj, _ = eval_forcing(t, dp)
            leak = (p.S / p.t_leak) * dp
            m_dot = -div_q - leak + q_inj

            # global mass budget scalar rates (integrated synchronously)
            dQ_in = float(np.sum(q_inj) * self.dx)
            dQ_leak = float(np.sum(leak) * self.dx)
            dQ_bnd = float(q_right - q_left)

            dy = np.empty(N_tot, dtype=np.float64)
            dy[:n] = V
            dy[n:2 * n] = g_psi
            dy[2 * n:3 * n] = m_dot
            dy[3 * n] = dQ_in
            dy[3 * n + 1] = dQ_leak
            dy[3 * n + 2] = dQ_bnd
            return dy

        def jac_sparse(t: float, y: np.ndarray) -> csc_matrix:
            diag_state["n_jac"] += 1
            delta = y[:n]
            psi_tilde = y[n:2 * n]
            m_arr = y[2 * n:3 * n]

            dp, sig_eff, psi = _recover_p_and_psi(
                delta, psi_tilde, m_arr, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el = (p.tau0 + protocol.tau_rate * t) + self.elastic_shear_stress(delta, t)
            V, dV_dtau, dV_dpsi, dV_dsig = _solve_arcsinh_momentum_vec(
                tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            _, dg_dV, dg_dpsi = _compute_g_psi(V, psi, p.V0, p.Dc, self.law_id)
            _, _, T_face, _, _ = _compute_perm_and_fvm_flux(
                delta, psi, ps0, dp, sig_eff, self.dx,
                p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.bc_type,
            )
            _, W_well_now = eval_forcing(t, dp)
            vals = _assemble_sparse_jac_values(
                self._jac_rows, self._jac_cols, n, self.bw, self.K_band,
                dV_dtau, dV_dpsi, dV_dsig, dg_dV, dg_dpsi,
                T_face, dp, sig_eff, delta, self.dx,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.t_leak, w_src, W_well_now, self.bc_type,
            )
            return csc_matrix((vals, (self._jac_rows, self._jac_cols)), shape=(N_tot, N_tot))

        # Optional runaway stopping event (smooth log-velocity scale avoids SciPy BDF brentq sign flips)
        events = None
        if stop_on_runaway:
            log_V_run = math.log(V_runaway)

            def runaway_event(t: float, y: np.ndarray) -> float:
                delta = y[:n]
                psi_tilde = y[n:2 * n]
                m_arr = y[2 * n:3 * n]
                dp, sig_eff, psi = _recover_p_and_psi(
                    delta, psi_tilde, m_arr, ps0,
                    p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                    p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
                )
                tau_el = (p.tau0 + protocol.tau_rate * t) + self.elastic_shear_stress(delta, t)
                V, _, _, _ = _solve_arcsinh_momentum_vec(
                    tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
                )
                vmax = float(np.max(np.abs(V)))
                return math.log(max(vmax, 1.0e-30)) - log_V_run

            runaway_event.terminal = True
            runaway_event.direction = 1
            events = runaway_event

        # Component-aware atol scaling so delta, psi_tilde, m, and Q all have optimal accuracy
        atol_vec = np.empty(N_tot, dtype=np.float64)
        atol_vec[:n] = atol * p.Dc
        atol_vec[n:2 * n] = atol
        atol_vec[2 * n:3 * n] = atol * (p.S * p.sigma_n0_eff)
        atol_vec[3 * n:] = atol * (p.S * p.sigma_n0_eff * self.dx)

        # Handle discontinuous shut-in by splitting integration at t_shutin if inside (0, t_end)
        segments = []
        if protocol.mode in ("shutin_flowback", "well_flux") and 0.0 < protocol.t_shutin < t_end:
            segments = [(0.0, protocol.t_shutin), (protocol.t_shutin, t_end)]
        else:
            segments = [(0.0, t_end)]

        t_all = []
        y_all = []
        y_curr = y0.copy()
        success = True
        msg = "ok"
        runaway_triggered = False
        t_event_nuc = float("nan")

        for seg_idx, (ta, tb) in enumerate(segments):
            kw_solve = dict(
                method=method, jac=jac_sparse, rtol=rtol, atol=atol_vec, events=events
            )
            if max_step is not None:
                kw_solve["max_step"] = max_step
            try:
                sol = solve_ivp(rhs, (ta, tb), y_curr, **kw_solve)
            except ValueError:
                # Fallback if SciPy BDF Nordsieck dense output triggers brentq sign-bracket edge case
                kw_fb = dict(kw_solve)
                kw_fb["events"] = None
                sol = solve_ivp(rhs, (ta, tb), y_curr, **kw_fb)
            if not sol.success:
                success = False
                msg = sol.message
            if seg_idx == 0:
                t_all.append(sol.t)
                y_all.append(sol.y)
            else:
                t_all.append(sol.t[1:])
                y_all.append(sol.y[:, 1:])
            y_curr = sol.y[:, -1].copy()
            if stop_on_runaway and sol.t_events is not None and len(sol.t_events[0]) > 0:
                runaway_triggered = True
                t_event_nuc = float(sol.t_events[0][0])
                break
            if not success:
                break

        t_arr = np.concatenate(t_all)
        y_mat = np.concatenate(y_all, axis=1)

        # Post-process exact trajectories, mass balance error, momentum residual, and nucleation metrics
        n_steps = t_arr.shape[0]
        # Downsample snapshot indices evenly (plus exact final & peak steps) if needed
        V_max_hist = np.zeros(n_steps, dtype=np.float64)
        dp_center_hist = np.zeros(n_steps, dtype=np.float64)
        delta_center_hist = np.zeros(n_steps, dtype=np.float64)
        k_max_hist = np.zeros(n_steps, dtype=np.float64)
        L_active_hist = np.zeros(n_steps, dtype=np.float64)
        mass_err_hist = np.zeros(n_steps, dtype=np.float64)

        m_init_sum = float(np.sum(m0) * self.dx)
        c_idx = int(np.argmin(np.abs(self.x)))

        for k_i in range(n_steps):
            yk = y_mat[:, k_i]
            dk = yk[:n]
            ptk = yk[n:2 * n]
            mk = yk[2 * n:3 * n]
            Q_in_k, Q_leak_k, Q_bnd_k = yk[3 * n], yk[3 * n + 1], yk[3 * n + 2]

            dpk, sigk, psik = _recover_p_and_psi(
                dk, ptk, mk, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el_k = (p.tau0 + protocol.tau_rate * float(t_arr[k_i])) + self.elastic_shear_stress(dk, float(t_arr[k_i]))
            Vk, _, _, _ = _solve_arcsinh_momentum_vec(
                tau_el_k, sigk, psik, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            kk, _, _, _, _ = _compute_perm_and_fvm_flux(
                dk, psik, ps0, dpk, sigk, self.dx,
                p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.bc_type,
            )

            v_abs = np.abs(Vk)
            vmax = float(np.max(v_abs))
            V_max_hist[k_i] = vmax
            dp_center_hist[k_i] = float(dpk[c_idx])
            delta_center_hist[k_i] = float(dk[c_idx])
            k_max_hist[k_i] = float(np.max(kk))

            # Active slipping patch width: full width where V > max(0.1 * Vmax, 2 * V0) (FWHM-like crack width)
            if vmax > 5.0 * p.V0:
                active = v_abs >= 0.1 * vmax
                L_active_hist[k_i] = float(np.sum(active) * self.dx)
            else:
                L_active_hist[k_i] = 0.0

            # discrete global fluid mass conservation residual
            M_stored = float(np.sum(mk) * self.dx) - m_init_sum
            M_budget = float(Q_in_k - Q_leak_k - Q_bnd_k)
            mass_err_hist[k_i] = abs(M_stored - M_budget)

        # Normalize mass balance residual by peak fluid volume stored/injected across trajectory
        # (avoids spurious 0/0 division at zero-crossings of zero-mean periodic or unforced runs)
        Q_in_peak = float(np.max(np.abs(y_mat[3 * n, :])))
        M_abs_peak = float(np.max(np.sum(np.abs(y_mat[2 * n:3 * n, :] - m0[:, None]), axis=0) * self.dx))
        M_scale = max(Q_in_peak, M_abs_peak, 1.0e-12 * p.S * p.sigma_n0_eff * self.L_dom)
        mass_err_hist = mass_err_hist / M_scale

        # Momentum residual check at initial, mid, peak-V, and final steps
        idx_peak = int(np.argmax(V_max_hist))
        check_indices = sorted(set([0, n_steps // 2, idx_peak, n_steps - 1]))
        max_mom_res = max(
            self.verify_momentum_residual(
                y_mat[:n, ii], y_mat[n:2 * n, ii], y_mat[2 * n:3 * n, ii], ps0,
                float(t_arr[ii]), tau_shift=protocol.tau_rate * float(t_arr[ii]),
            )
            for ii in check_indices
        )

        # Detect dynamic runaway onset (first crossing of V_runaway or exact solve_ivp event)
        runaway_idx = np.where(V_max_hist >= 0.999 * V_runaway)[0]
        if len(runaway_idx) > 0:
            i_run = int(runaway_idx[0])
            t_nuc = float(t_arr[i_run])
            L_nuc = float(L_active_hist[i_run])
            runaway_occurred = True
        elif runaway_triggered and math.isfinite(t_event_nuc):
            t_nuc = t_event_nuc
            L_nuc = float(L_active_hist[-1])
            runaway_occurred = True
        else:
            t_nuc = float("nan")
            L_nuc = float("nan")
            runaway_occurred = False

        out: Dict[str, object] = {
            "success": success,
            "message": msg,
            "Nx": n,
            "L_dom": self.L_dom,
            "dx": self.dx,
            "n_steps": n_steps,
            "n_rhs": diag_state["n_rhs"],
            "n_jac": diag_state["n_jac"],
            "t": t_arr,
            "V_max": V_max_hist,
            "dp_center": dp_center_hist,
            "delta_center": delta_center_hist,
            "k_max": k_max_hist,
            "L_active": L_active_hist,
            "mass_err_hist": mass_err_hist,
            "max_mass_err": float(np.max(mass_err_hist)),
            "final_mass_err": float(mass_err_hist[-1]),
            "max_momentum_res": float(max_mom_res),
            "peak_V": float(np.max(V_max_hist)),
            "runaway": runaway_occurred,
            "t_nuc": t_nuc,
            "L_nuc": L_nuc,
        }

        if save_fields:
            # Select evenly spaced + peak-V snapshot indices for compact.npz storage
            if n_steps <= n_snapshots:
                snap_idx = np.arange(n_steps)
            else:
                snap_idx = np.unique(np.concatenate([
                    np.linspace(0, n_steps - 1, n_snapshots, dtype=int),
                    np.array([idx_peak, n_steps - 1], dtype=int),
                ]))
            ns = len(snap_idx)
            f_t = t_arr[snap_idx]
            f_delta = np.zeros((ns, n), dtype=np.float64)
            f_V = np.zeros((ns, n), dtype=np.float64)
            f_p = np.zeros((ns, n), dtype=np.float64)
            f_k = np.zeros((ns, n), dtype=np.float64)
            f_phi_pl = np.zeros((ns, n), dtype=np.float64)
            f_psi = np.zeros((ns, n), dtype=np.float64)

            for s_i, k_i in enumerate(snap_idx):
                yk = y_mat[:, k_i]
                dk = yk[:n]
                ptk = yk[n:2 * n]
                mk = yk[2 * n:3 * n]
                dpk, sigk, psik = _recover_p_and_psi(
                    dk, ptk, mk, ps0,
                    p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                    p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
                )
                tau_el_k = (p.tau0 + protocol.tau_rate * float(t_arr[k_i])) + self.elastic_shear_stress(dk, float(t_arr[k_i]))
                Vk, _, _, _ = _solve_arcsinh_momentum_vec(
                    tau_el_k, sigk, psik, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
                )
                kk, _, _, _, _ = _compute_perm_and_fvm_flux(
                    dk, psik, ps0, dpk, sigk, self.dx,
                    p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                    p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.bc_type,
                )
                phi_irr_k = p.dphi_max * (1.0 - np.exp(-np.maximum(dk, 0.0) / p.delta_dil)) if p.dphi_max > 0 else np.zeros(n)
                phi_pl_k = -p.eps_dil * (psik - ps0) + phi_irr_k

                f_delta[s_i] = dk
                f_V[s_i] = Vk
                f_p[s_i] = p.p0 + dpk
                f_k[s_i] = kk
                f_phi_pl[s_i] = phi_pl_k
                f_psi[s_i] = psik

            out["fields"] = {
                "x": self.x.copy(),
                "t": f_t,
                "delta": f_delta,
                "V": f_V,
                "p": f_p,
                "k": f_k,
                "phi_pl": f_phi_pl,
                "psi": f_psi,
            }

        return out

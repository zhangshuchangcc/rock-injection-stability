"""Axisymmetric circular-crack BIEM and radial finite-volume diffusion solver."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix
from scipy.special import ellipe, ellipk

from .biem_fvm_1d import (
    InjectionProtocol,
    _compute_g_psi,
    _recover_p_and_psi,
    _solve_arcsinh_momentum_vec,
)
from .theory_reference import FaultPhysicalParams


def _tau_disk_kernel(r: np.ndarray, rho: float, G_3D: float) -> np.ndarray:
    """
    Axisymmetric shear traction at radii r due to a circular slip disk of radius rho
    with unit uniform slip delta = 1 in an infinite 3D elastic body (modulus G_3D).
    """
    out = np.zeros_like(r, dtype=np.float64)
    if rho <= 0.0:
        return out

    inside = r < rho
    outside = ~inside

    if np.any(inside):
        ri = r[inside]
        m_in = (ri / rho) ** 2
        out[inside] = -(G_3D / math.pi) * (rho / (rho**2 - ri**2)) * ellipe(m_in)

    if np.any(outside):
        ro = r[outside]
        m_out = (rho / ro) ** 2
        out[outside] = (G_3D / math.pi) * (
            (ro / (ro**2 - rho**2)) * ellipe(m_out) - ellipk(m_out) / ro
        )

    return out


def build_axisymmetric_crack_matrix(r_edges: np.ndarray, G_3D: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Assemble the exact Nr x Nr axisymmetric circular-crack elastic stiffness matrix K_3D
    for piecewise-constant slip on annuli [r_edges[j], r_edges[j+1]] evaluated at cell
    centers r_c[i] = 0.5 * (r_edges[i] + r_edges[i+1]).
    """
    nr = len(r_edges) - 1
    r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
    K_mat = np.zeros((nr, nr), dtype=np.float64)

    # Precompute tau_disk(r_c; r_edges[k]) for all edges k = 0..nr
    tau_edge = np.zeros((nr, nr + 1), dtype=np.float64)
    for k in range(1, nr + 1):
        tau_edge[:, k] = _tau_disk_kernel(r_c, float(r_edges[k]), G_3D)

    for j in range(nr):
        K_mat[:, j] = tau_edge[:, j + 1] - tau_edge[:, j]

    return r_c, K_mat


@njit(cache=True)
def _compute_radial_perm_and_flux(
    delta: np.ndarray,
    psi: np.ndarray,
    psi_init: np.ndarray,
    dp: np.ndarray,
    r_c: np.ndarray,
    r_edges: np.ndarray,
    area: np.ndarray,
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
    outer_bc: int,  # 1 = zero-flux Neumann, 2 = fixed ambient dp=0 Dirichlet
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Conservative radial finite-volume nonlinear Darcy flux divergence on annular cells.
    Returns (k_arr, div_q, T_face_rad, Q_outer_bnd).
    """
    n = delta.shape[0]
    k_arr = np.empty(n, dtype=np.float64)
    for i in range(n):
        d_pos = delta[i] if delta[i] > 0.0 else 0.0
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

    T_rad = np.zeros(n + 1, dtype=np.float64)
    div_q = np.empty(n, dtype=np.float64)
    two_pi_inv_eta = (2.0 * math.pi) / eta_f

    # Inner boundary r = r_edges[0] = 0 -> symmetry Q_f = 0 (T_rad[0] = 0)
    for i in range(n - 1):
        dr_tot = r_c[i + 1] - r_c[i]
        d_l = r_edges[i + 1] - r_c[i]
        d_r = r_c[i + 1] - r_edges[i + 1]
        k_harm = dr_tot / (d_l / k_arr[i] + d_r / k_arr[i + 1])
        T_rad[i + 1] = two_pi_inv_eta * r_edges[i + 1] * k_harm / dr_tot

    if outer_bc == 1:
        T_rad[n] = 0.0
        Q_outer = 0.0
    else:
        dr_out = r_edges[n] - r_c[n - 1]
        T_rad[n] = two_pi_inv_eta * r_edges[n] * k_arr[n - 1] / dr_out
        Q_outer = -T_rad[n] * (0.0 - dp[n - 1])

    for i in range(n):
        Qf_l = 0.0 if i == 0 else -T_rad[i] * (dp[i] - dp[i - 1])
        Qf_r = Q_outer if i == n - 1 else -T_rad[i + 1] * (dp[i + 1] - dp[i])
        div_q[i] = (Qf_r - Qf_l) / area[i]

    return k_arr, div_q, T_rad, Q_outer


@njit(cache=True)
def _assemble_radial_jac_values(
    rows: np.ndarray,
    cols: np.ndarray,
    n: int,
    K_mat: np.ndarray,
    dV_dtau: np.ndarray,
    dV_dpsi: np.ndarray,
    dV_dsig: np.ndarray,
    dg_dV: np.ndarray,
    dg_dpsi: np.ndarray,
    T_rad: np.ndarray,
    area: np.ndarray,
    sig_eff: np.ndarray,
    delta: np.ndarray,
    S: float,
    eps_dil: float,
    dphi_max: float,
    delta_dil: float,
    alpha_LD: float,
    b: float,
    t_leak: float,
    w_src: np.ndarray,
    W_well_now: float,
) -> np.ndarray:
    """Fast Numba exact-local + banded-elastic + tridiagonal-radial-FVM sparse Jacobian."""
    c_ld = (alpha_LD / b) if b > 0.0 else 0.0
    c_couple = c_ld * eps_dil
    inv_tleak = 1.0 / t_leak

    ddp_dm = np.empty(n, dtype=np.float64)
    ddp_dpt = np.empty(n, dtype=np.float64)
    ddp_ddel = np.empty(n, dtype=np.float64)
    dpsi_dm = np.empty(n, dtype=np.float64)
    dpsi_dpt = np.empty(n, dtype=np.float64)
    dpsi_ddel = np.empty(n, dtype=np.float64)
    dV_ddel_loc = np.empty(n, dtype=np.float64)
    dV_dpt = np.empty(n, dtype=np.float64)
    dV_dm = np.empty(n, dtype=np.float64)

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

        dV_ddel_loc[i] = dV_dpsi[i] * dpsi_ddel[i] - dV_dsig[i] * ddp_ddel[i]
        dV_dpt[i] = dV_dpsi[i] * dpsi_dpt[i] - dV_dsig[i] * ddp_dpt[i]
        dV_dm[i] = dV_dpsi[i] * dpsi_dm[i] - dV_dsig[i] * ddp_dm[i]

    nnz = rows.shape[0]
    vals = np.zeros(nnz, dtype=np.float64)

    for idx in range(nnz):
        r = rows[idx]
        c = cols[idx]
        rb = r // n
        cb = c // n
        i = r - rb * n
        j = c - cb * n

        if rb == 0:
            if cb == 0:
                val = dV_dtau[i] * K_mat[i, j]
                if i == j:
                    val += dV_ddel_loc[i]
                vals[idx] = val
            elif cb == 1:
                vals[idx] = dV_dpt[i]
            else:
                vals[idx] = dV_dm[i]
        elif rb == 1:
            if cb == 0:
                val = dg_dV[i] * dV_dtau[i] * K_mat[i, j]
                if i == j:
                    val += dg_dV[i] * dV_ddel_loc[i] + dg_dpsi[i] * dpsi_ddel[i]
                vals[idx] = val
            elif cb == 1:
                vals[idx] = dg_dV[i] * dV_dpt[i] + dg_dpsi[i] * dpsi_dpt[i]
            else:
                vals[idx] = dg_dV[i] * dV_dm[i] + dg_dpsi[i] * dpsi_dm[i]
        else:
            inv_Ai = 1.0 / area[i]
            coeff_dp = 0.0
            if i == j:
                coeff_dp = -(T_rad[i] + T_rad[i + 1]) * inv_Ai - S * inv_tleak - W_well_now * w_src[i]
            elif j == i - 1:
                coeff_dp = T_rad[i] * inv_Ai
            elif j == i + 1:
                coeff_dp = T_rad[i + 1] * inv_Ai

            if cb == 0:
                vals[idx] = coeff_dp * ddp_ddel[j]
            elif cb == 1:
                vals[idx] = coeff_dp * ddp_dpt[j]
            else:
                vals[idx] = coeff_dp * ddp_dm[j]

    return vals


def _build_radial_jac_pattern(n: int, bw: int) -> Tuple[np.ndarray, np.ndarray]:
    rows_list = []
    cols_list = []
    for rb in (0, 1):
        r_off = rb * n
        for i in range(n):
            j_lo = max(0, i - bw)
            j_hi = min(n - 1, i + bw)
            for j in range(j_lo, j_hi + 1):
                rows_list.append(r_off + i)
                cols_list.append(j)
    for rb in (0, 1):
        for cb in (1, 2):
            r_off = rb * n
            c_off = cb * n
            for i in range(n):
                rows_list.append(r_off + i)
                cols_list.append(c_off + i)
    r_off = 2 * n
    for cb in (0, 1, 2):
        c_off = cb * n
        for i in range(n):
            for d in (-1, 0, 1):
                j = i + d
                if 0 <= j < n:
                    rows_list.append(r_off + i)
                    cols_list.append(c_off + j)
    return np.array(rows_list, dtype=np.int32), np.array(cols_list, dtype=np.int32)


class AxisymmetricCrackBIEMFVMSolver:
    """
    2D Radial-Axisymmetric Circular-Crack BIEM + Conservative Radial FVM Solver.
    """

    def __init__(
        self,
        params: FaultPhysicalParams,
        Nr: int = 128,
        R_dom: Optional[float] = None,
        stretch: float = 1.0,  # 1.0 = uniform; >1.0 = smooth quadratic radial stretching near r=0
        outer_bc: str = "dirichlet",  # "neumann" or "dirichlet"
        jac_bandwidth: int = 24,
    ):
        self.params = params
        self.Nr = int(Nr)
        if R_dom is None:
            R_dom = 10.0 * params.L_R if math.isfinite(params.L_R) else 80.0
        self.R_dom = float(R_dom)

        xi = np.linspace(0.0, 1.0, self.Nr + 1)
        if stretch > 1.0:
            # Smooth grid denser near borehole r=0
            self.r_edges = self.R_dom * (xi**stretch)
        else:
            self.r_edges = self.R_dom * xi

        self.r_c, self.K_mat = build_axisymmetric_crack_matrix(self.r_edges, params.G_3D)
        self.dr = np.diff(self.r_edges)
        self.area = math.pi * (self.r_edges[1:] ** 2 - self.r_edges[:-1] ** 2)
        self.outer_bc = 1 if outer_bc == "neumann" else 2
        self.law_id = 0 if params.law == "aging" else 1
        self.bw = min(int(jac_bandwidth), self.Nr - 1)
        self._jac_rows, self._jac_cols = _build_radial_jac_pattern(self.Nr, self.bw)
        self.a_arr = np.full(self.Nr, params.a, dtype=np.float64)

    def verify_eshelby_kernel(self, R_crack: float) -> Tuple[float, float]:
        """
        Verify exact Eshelby (1957) penny-shaped shear crack solution:
          delta(r) = (4 / (pi * G_3D)) * sqrt(R_crack^2 - r^2) for r < R_crack
        must produce constant shear traction tau_el(r) = -1.0 for all r < 0.85 * R_crack
        Also returns exact first circular-crack eigenmode constant c_3D = K_1 * R / G_3D.
        """
        mask = self.r_c < R_crack
        delta_esh = np.zeros(self.Nr)
        delta_esh[mask] = (4.0 / (math.pi * self.params.G_3D)) * np.sqrt(R_crack**2 - self.r_c[mask] ** 2)
        tau_el = self.K_mat @ delta_esh
        inner = self.r_c < 0.80 * R_crack
        eshelby_err = float(np.max(np.abs(tau_el[inner] + 1.0)))

        # Compute exact first eigenmode of -K_mat restricted to circular crack r < R_crack
        idx = np.where(mask)[0]
        K_sub = -self.K_mat[np.ix_(idx, idx)]
        # Smallest real eigenvalue of -K_sub gives fundamental crack mode K_1(R_crack)
        evals = np.linalg.eigvals(K_sub)
        K1 = float(np.min(np.real(evals)))
        c_3D = K1 * R_crack / self.params.G_3D
        return eshelby_err, c_3D

    def _source_weights(self, sigma_src: float) -> np.ndarray:
        """Normalized 2D axisymmetric Gaussian source satisfying sum(A_i * w_i) == 1."""
        sig = max(sigma_src, 1.5 * float(self.dr[0]))
        w = np.exp(-0.5 * (self.r_c / sig) ** 2)
        w /= float(np.sum(self.area * w))
        return w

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
        p = self.params
        n = self.Nr

        d0 = np.zeros(n, dtype=np.float64) if delta_init is None else np.asarray(delta_init, dtype=np.float64).copy()
        dp0 = np.zeros(n, dtype=np.float64) if dp_init is None else np.asarray(dp_init, dtype=np.float64).copy()
        ps0 = np.zeros(n, dtype=np.float64) if psi_init is None else np.asarray(psi_init, dtype=np.float64).copy()

        sig0_arr = p.sigma_n0_eff - dp0
        c_ld_init = (p.alpha_LD / p.b) if p.b > 0.0 else 0.0
        psi_tilde0 = ps0 + c_ld_init * np.log(sig0_arr / p.sigma_n0_eff)
        phi_irr0 = p.dphi_max * (1.0 - np.exp(-np.maximum(d0, 0.0) / p.delta_dil)) if p.dphi_max > 0 else np.zeros(n)
        m0 = p.S * dp0 + phi_irr0

        w_src = self._source_weights(protocol.sigma_src)
        if protocol.W_well > 0.0:
            W_well_base = protocol.W_well
        else:
            # 2D radial wellbore conductance [m^2/(Pa*s)] scaling with k_max for crisp pressure tracking
            k_ref = max(p.k0 * max(p.R_k, 1.0), 1e-18)
            W_well_base = 120.0 * math.pi * k_ref / p.eta_f

        def eval_forcing(t: float, dp_arr: np.ndarray) -> Tuple[np.ndarray, float]:
            mode = protocol.mode
            if mode == "well_flux":
                q_tot = protocol.Q_inj if t <= protocol.t_shutin else protocol.Q_flowback
                return q_tot * w_src, 0.0
            elif mode == "well_pressure":
                dp_w = protocol.dp_mean + min(protocol.dp_rate * t, protocol.dp_max)
                if protocol.dp_amp != 0.0 and protocol.omega > 0.0:
                    dp_w += protocol.dp_amp * math.sin(protocol.omega * t)
                return W_well_base * w_src * (dp_w - dp_arr), W_well_base
            elif mode == "shutin_flowback":
                if t <= protocol.t_shutin:
                    dp_w = protocol.dp_mean + min(protocol.dp_rate * t, protocol.dp_max)
                    if protocol.dp_amp != 0.0 and protocol.omega > 0.0:
                        dp_w += protocol.dp_amp * math.sin(protocol.omega * t)
                    return W_well_base * w_src * (dp_w - dp_arr), W_well_base
                else:
                    if protocol.flowback_dp is None:
                        return np.zeros(n, dtype=np.float64), 0.0
                    W_fb = W_well_base if protocol.W_flowback is None else protocol.W_flowback
                    return W_fb * w_src * (protocol.flowback_dp - dp_arr), W_fb
            else:
                raise ValueError(f"Unsupported radial mode: {mode}")

        y0 = np.concatenate([d0, psi_tilde0, m0, np.zeros(3, dtype=np.float64)])
        N_tot = 3 * n + 3
        K_mat = self.K_mat

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            delta = y[:n]
            psi_tilde = y[n:2 * n]
            m_arr = y[2 * n:3 * n]

            dp, sig_eff, psi = _recover_p_and_psi(
                delta, psi_tilde, m_arr, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el = p.tau0 + K_mat @ delta
            V, _, _, _ = _solve_arcsinh_momentum_vec(
                tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            g_psi, _, _ = _compute_g_psi(V, psi, p.V0, p.Dc, self.law_id)
            _, div_q, _, Q_outer = _compute_radial_perm_and_flux(
                delta, psi, ps0, dp, self.r_c, self.r_edges, self.area,
                p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.outer_bc,
            )
            q_inj, _ = eval_forcing(t, dp)
            leak = (p.S / p.t_leak) * dp
            m_dot = -div_q - leak + q_inj

            dy = np.empty(N_tot, dtype=np.float64)
            dy[:n] = V
            dy[n:2 * n] = g_psi
            dy[2 * n:3 * n] = m_dot
            dy[3 * n] = float(np.sum(self.area * q_inj))
            dy[3 * n + 1] = float(np.sum(self.area * leak))
            dy[3 * n + 2] = float(Q_outer)
            return dy

        def jac_sparse(t: float, y: np.ndarray) -> csc_matrix:
            delta = y[:n]
            psi_tilde = y[n:2 * n]
            m_arr = y[2 * n:3 * n]

            dp, sig_eff, psi = _recover_p_and_psi(
                delta, psi_tilde, m_arr, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el = p.tau0 + K_mat @ delta
            V, dV_dtau, dV_dpsi, dV_dsig = _solve_arcsinh_momentum_vec(
                tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            _, dg_dV, dg_dpsi = _compute_g_psi(V, psi, p.V0, p.Dc, self.law_id)
            _, _, T_rad, _ = _compute_radial_perm_and_flux(
                delta, psi, ps0, dp, self.r_c, self.r_edges, self.area,
                p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.outer_bc,
            )
            _, W_well_now = eval_forcing(t, dp)
            vals = _assemble_radial_jac_values(
                self._jac_rows, self._jac_cols, n, K_mat,
                dV_dtau, dV_dpsi, dV_dsig, dg_dV, dg_dpsi,
                T_rad, self.area, sig_eff, delta,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.t_leak, w_src, W_well_now,
            )
            return csc_matrix((vals, (self._jac_rows, self._jac_cols)), shape=(N_tot, N_tot))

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
                tau_el = p.tau0 + K_mat @ delta
                V, _, _, _ = _solve_arcsinh_momentum_vec(
                    tau_el, sig_eff, psi, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
                )
                vmax = float(np.max(np.abs(V)))
                return math.log(max(vmax, 1.0e-30)) - log_V_run

            runaway_event.terminal = True
            runaway_event.direction = 1
            events = runaway_event

        atol_vec = np.empty(N_tot, dtype=np.float64)
        atol_vec[:n] = atol * p.Dc
        atol_vec[n:2 * n] = atol
        atol_vec[2 * n:3 * n] = atol * (p.S * p.sigma_n0_eff)
        atol_vec[3 * n:] = atol * (p.S * p.sigma_n0_eff * float(self.area[0]))

        segments = (
            [(0.0, protocol.t_shutin), (protocol.t_shutin, t_end)]
            if (protocol.mode in ("shutin_flowback", "well_flux") and 0.0 < protocol.t_shutin < t_end)
            else [(0.0, t_end)]
        )

        t_all, y_all = [], []
        y_curr = y0.copy()
        success, msg, runaway_triggered = True, "ok", False
        t_event_nuc = float("nan")

        for seg_idx, (ta, tb) in enumerate(segments):
            kw = dict(method=method, jac=jac_sparse, rtol=rtol, atol=atol_vec, events=events)
            if max_step is not None:
                kw["max_step"] = max_step
            try:
                sol = solve_ivp(rhs, (ta, tb), y_curr, **kw)
            except ValueError:
                kw_fb = dict(kw)
                kw_fb["events"] = None
                sol = solve_ivp(rhs, (ta, tb), y_curr, **kw_fb)
            if not sol.success:
                success, msg = False, sol.message
            t_all.append(sol.t if seg_idx == 0 else sol.t[1:])
            y_all.append(sol.y if seg_idx == 0 else sol.y[:, 1:])
            y_curr = sol.y[:, -1].copy()
            if stop_on_runaway and sol.t_events is not None and len(sol.t_events[0]) > 0:
                runaway_triggered = True
                t_event_nuc = float(sol.t_events[0][0])
                break
            if not success:
                break

        t_arr = np.concatenate(t_all)
        y_mat = np.concatenate(y_all, axis=1)
        n_steps = len(t_arr)

        V_max_hist = np.zeros(n_steps)
        dp_center_hist = np.zeros(n_steps)
        delta_center_hist = np.zeros(n_steps)
        R_slip_hist = np.zeros(n_steps)
        mass_err_hist = np.zeros(n_steps)
        m_init_sum = float(np.sum(self.area * m0))

        for k_i in range(n_steps):
            yk = y_mat[:, k_i]
            dk, ptk, mk = yk[:n], yk[n:2 * n], yk[2 * n:3 * n]
            Q_in_k, Q_leak_k, Q_bnd_k = yk[3 * n], yk[3 * n + 1], yk[3 * n + 2]

            dpk, sigk, psik = _recover_p_and_psi(
                dk, ptk, mk, ps0,
                p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
            )
            tau_el_k = p.tau0 + K_mat @ dk
            Vk, _, _, _ = _solve_arcsinh_momentum_vec(
                tau_el_k, sigk, psik, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
            )
            v_abs = np.abs(Vk)
            vmax = float(np.max(v_abs))
            V_max_hist[k_i] = vmax
            dp_center_hist[k_i] = float(dpk[0])
            delta_center_hist[k_i] = float(dk[0])

            # Active circular crack radius where V >= 0.1 * Vmax
            if vmax > 5.0 * p.V0:
                act = np.where(v_abs >= 0.1 * vmax)[0]
                R_slip_hist[k_i] = float(self.r_edges[int(act[-1]) + 1]) if len(act) > 0 else 0.0
            else:
                R_slip_hist[k_i] = 0.0

            M_stored = float(np.sum(self.area * mk)) - m_init_sum
            M_budget = float(Q_in_k - Q_leak_k - Q_bnd_k)
            mass_err_hist[k_i] = abs(M_stored - M_budget)

        Q_in_peak = float(np.max(np.abs(y_mat[3 * n, :])))
        M_abs_peak = float(np.max(np.sum(self.area[:, None] * np.abs(y_mat[2 * n:3 * n, :] - m0[:, None]), axis=0)))
        M_scale = max(Q_in_peak, M_abs_peak, 1.0e-12 * p.S * p.sigma_n0_eff * math.pi * self.R_dom**2)
        mass_err_hist = mass_err_hist / M_scale

        runaway_idx = np.where(V_max_hist >= 0.999 * V_runaway)[0]
        if len(runaway_idx) > 0:
            i_run = int(runaway_idx[0])
            t_nuc = float(t_arr[i_run])
            R_nuc = float(R_slip_hist[i_run])
            runaway_occurred = True
        elif runaway_triggered and math.isfinite(t_event_nuc):
            t_nuc = t_event_nuc
            R_nuc = float(R_slip_hist[-1])
            runaway_occurred = True
        else:
            t_nuc = float("nan")
            R_nuc = float("nan")
            runaway_occurred = False

        out: Dict[str, object] = {
            "success": success,
            "message": msg,
            "Nr": n,
            "R_dom": self.R_dom,
            "n_steps": n_steps,
            "t": t_arr,
            "V_max": V_max_hist,
            "dp_center": dp_center_hist,
            "delta_center": delta_center_hist,
            "R_slip": R_slip_hist,
            "max_mass_err": float(np.max(mass_err_hist)),
            "final_mass_err": float(mass_err_hist[-1]),
            "peak_V": float(np.max(V_max_hist)),
            "runaway": runaway_occurred,
            "t_nuc": t_nuc,
            "R_nuc": R_nuc,
        }

        if save_fields:
            idx_peak = int(np.argmax(V_max_hist))
            snap_idx = (
                np.arange(n_steps)
                if n_steps <= n_snapshots
                else np.unique(np.concatenate([
                    np.linspace(0, n_steps - 1, n_snapshots, dtype=int),
                    np.array([idx_peak, n_steps - 1], dtype=int),
                ]))
            )
            ns = len(snap_idx)
            f_delta = np.zeros((ns, n))
            f_V = np.zeros((ns, n))
            f_p = np.zeros((ns, n))
            f_k = np.zeros((ns, n))
            for s_i, k_i in enumerate(snap_idx):
                yk = y_mat[:, k_i]
                dk, ptk, mk = yk[:n], yk[n:2 * n], yk[2 * n:3 * n]
                dpk, sigk, psik = _recover_p_and_psi(
                    dk, ptk, mk, ps0,
                    p.S, p.eps_dil, p.dphi_max, p.delta_dil,
                    p.alpha_LD, p.b, p.sigma_n0_eff, p.p0,
                )
                Vk, _, _, _ = _solve_arcsinh_momentum_vec(
                    p.tau0 + K_mat @ dk, sigk, psik, self.a_arr, p.b, p.mu0, p.V0, p.eta_rad
                )
                kk, _, _, _ = _compute_radial_perm_and_flux(
                    dk, psik, ps0, dpk, self.r_c, self.r_edges, self.area,
                    p.k0, p.eta_f, p.R_k, p.delta_k, p.sigma_k,
                    p.eps_dil, p.dphi_max, p.delta_dil, p.phi0, p.n_perm, self.outer_bc,
                )
                f_delta[s_i] = dk
                f_V[s_i] = Vk
                f_p[s_i] = p.p0 + dpk
                f_k[s_i] = kk
            out["fields"] = {
                "r": self.r_c.copy(),
                "t": t_arr[snap_idx],
                "delta": f_delta,
                "V": f_V,
                "p": f_p,
                "k": f_k,
            }

        return out

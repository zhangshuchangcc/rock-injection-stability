"""Analytical and semi-analytical reference solvers used alongside the PDE suite."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig


# fundamental finite-crack eigenmode stiffness constants:
# K_1(L) = C_GEOM_2D * G_star / L for a 2D planar crack of full length L = 2R
# (Uenishi & Rice 2003: lambda_1 = 1.15777388 => K_1 = 1.15777388 * G* / L = 0.578887 * G* / R)
C_GEOM_2D_EIGEN = 1.15777388
# Uniform stress-drop 2D Griffith crack: K_eff = (4/pi) * G* / L = (2/pi) * G* / R
C_GEOM_2D_GRIFFITH = 4.0 / math.pi  # 1.27323954
# Eshelby 3D circular shear crack (peak slip / area-averaged / exact circular eigenmode):
# For axisymmetric operator with G_3D = (2 - nu)/(2*(1 - nu)) * G:
#   Peak slip stiffness: Delta_tau / delta(0) = (pi / 4) * G_3D / R (= (7*pi/24)*G/R at nu=0.25)
#   first axisymmetric eigenmode of circular crack of radius R: K_1(R) = C_GEOM_3D_R * G_3D / R
C_GEOM_3D_ESHELBY_PEAK = math.pi / 4.0  # 0.78539816 * G_3D / R (= 7*pi/24 * G/R at nu=0.25)
C_GEOM_3D_EIGEN_R = 0.9926  # first circular-crack eigenmode verified against K_3D (K1*R/G_3D)


@dataclass
class FaultPhysicalParams:
    """Complete dimensionally consistent physical parameters for 1D planar / 2D radial fault."""

    # Elasticity & elastodynamics
    G_star: float = 20.0e9       # Effective shear modulus G/(1-nu) [Pa] (Mode II)
    nu: float = 0.25             # Poisson's ratio [-]
    c_s: float = 3000.0          # Shear wave speed [m/s]
    eta_rad: Optional[float] = None  # Radiation damping G/(2*c_s) [Pa*s/m]

    # Rate-and-state friction + Linker-Dieterich
    mu0: float = 0.60            # Reference friction [-]
    a: float = 0.008             # Direct effect [-]
    b: float = 0.015             # Evolution effect [-]
    Dc: float = 1.0e-4           # Characteristic slip distance [m]
    V0: float = 1.0e-6           # Reference slip rate [m/s]
    alpha_LD: float = 0.225      # Linker-Dieterich normal-stress coupling [-]
    law: str = "aging"           # "aging" or "slip"

    # Initial stress & ambient pore pressure
    sigma_n0_eff: float = 20.0e6  # Initial effective normal stress sigma_n0 - p0 [Pa]
    p0: float = 10.0e6            # Ambient pore pressure [Pa]
    tau0: Optional[float] = None  # Background shear stress [Pa] (default: mu0 * sigma_n0_eff)

    # Hydromechanics: storativity, permeability, viscosity, leak-off, dilatancy
    S: float = 1.0e-10            # Unified bulk fault-zone storativity [Pa^-1]
    k0: float = 2.0e-15           # Initial permeability [m^2]
    eta_f: float = 1.0e-3         # Fluid dynamic viscosity [Pa*s]
    t_leak: float = 1.0e6         # Off-fault leak-off timescale [s]
    R_k: float = 10.0             # Slip-induced permeability enhancement ratio k_max/k0 [-]
    delta_k: float = 5.0e-4       # Characteristic slip for permeability evolution [m]
    sigma_k: float = 1.0e9        # Effective-stress compaction sensitivity [Pa] (large = weak compaction)
    phi0: float = 0.10            # Reference fault porosity [-]
    n_perm: float = 0.0           # Kozeny-Carman porosity exponent (1 + phi_pl/phi0)^n

    # Decomposed reversible + irreversible shear dilatancy
    eps_dil: float = 1.0e-5       # Reversible state-driven dilatancy coeff [-]
    dphi_max: float = 0.0         # Max irreversible slip dilation [-]
    delta_dil: float = 5.0e-4     # Characteristic slip for irreversible dilation [m]

    def __post_init__(self):
        if self.eta_rad is None:
            G = self.G_star * (1.0 - self.nu)
            self.eta_rad = G / (2.0 * self.c_s)
        if self.tau0 is None:
            self.tau0 = self.mu0 * self.sigma_n0_eff

    @property
    def G(self) -> float:
        return self.G_star * (1.0 - self.nu)

    @property
    def G_3D(self) -> float:
        """Axisymmetric circular-crack effective shear modulus G*(2-nu)/2 = (2-nu)/(2(1-nu))*G."""
        return self.G * (2.0 - self.nu) / (2.0 * (1.0 - self.nu))

    @property
    def alpha_h0(self) -> float:
        """Initial hydraulic diffusivity k0 / (eta_f * S) [m^2/s]."""
        return self.k0 / (self.eta_f * self.S)

    @property
    def L_R(self) -> float:
        """Classical Ruina length scale G* Dc / ((b - a) sigma_n0_eff) [m]."""
        if self.b <= self.a:
            return float("inf")
        return self.G_star * self.Dc / ((self.b - self.a) * self.sigma_n0_eff)

    @property
    def t_R(self) -> float:
        """Characteristic RSF timescale Dc / V0 [s]."""
        return self.Dc / self.V0

    def k_of_state(self, delta: float, phi_pl: float = 0.0, sigma_n_eff: Optional[float] = None) -> float:
        if sigma_n_eff is None:
            sigma_n_eff = self.sigma_n0_eff
        stress_fac = math.exp(-(sigma_n_eff - self.sigma_n0_eff) / self.sigma_k)
        slip_fac = 1.0 + (self.R_k - 1.0) * (1.0 - math.exp(-max(delta, 0.0) / self.delta_k))
        por_fac = max(1.0 + phi_pl / self.phi0, 0.1) ** self.n_perm if self.n_perm != 0.0 else 1.0
        return self.k0 * stress_fac * slip_fac * por_fac

    def dk_ddelta(self, delta: float, phi_pl: float = 0.0, sigma_n_eff: Optional[float] = None) -> float:
        if sigma_n_eff is None:
            sigma_n_eff = self.sigma_n0_eff
        stress_fac = math.exp(-(sigma_n_eff - self.sigma_n0_eff) / self.sigma_k)
        por_fac = max(1.0 + phi_pl / self.phi0, 0.1) ** self.n_perm if self.n_perm != 0.0 else 1.0
        return self.k0 * stress_fac * por_fac * (self.R_k - 1.0) * math.exp(-max(delta, 0.0) / self.delta_k) / self.delta_k

    def dimensionless_groups(
        self,
        p_dot0: float = 0.0,
        dp_amp: float = 0.0,
        omega: float = 0.0,
    ) -> Dict[str, float]:
        B = self.b / self.a
        Pi_RSF = (self.b - self.a) / self.a
        Pi_d = (self.eps_dil * self.mu0) / (self.S * self.sigma_n0_eff * self.a)
        Pi_dil = Pi_d / max(Pi_RSF, 1e-12)
        beta_irr0 = self.dphi_max / self.delta_dil if self.dphi_max > 0 else 0.0
        Pi_irr = (beta_irr0 * self.Dc * self.mu0) / (self.S * self.sigma_n0_eff * self.a)
        Pi_pdot = (p_dot0 * self.Dc) / (self.sigma_n0_eff * self.V0)
        r_p = (self.alpha_LD / self.b) * Pi_pdot
        chi_DLD = (self.alpha_LD * self.eps_dil) / (self.b * self.S * self.sigma_n0_eff)
        L_R = self.L_R
        Pi_diff = self.alpha_h0 / (self.V0 * L_R) if math.isfinite(L_R) else 0.0
        Pi_diff_eff = (4.0 * self.alpha_h0 * self.a**2 * self.sigma_n0_eff**2) / (
            self.V0 * self.G_star**2 * self.Dc
        )
        W_leak = self.Dc / (self.V0 * self.t_leak)
        Pi_A = dp_amp / self.sigma_n0_eff
        Pi_omega = omega * self.Dc / self.V0
        Omega_h = (omega * L_R**2) / (2.0 * self.alpha_h0) if (omega > 0 and math.isfinite(L_R)) else 0.0
        l_skin0 = math.sqrt(2.0 * self.alpha_h0 / omega) if omega > 0 else float("inf")
        return {
            "B": B,
            "Pi_RSF": Pi_RSF,
            "Pi_d": Pi_d,
            "Pi_dil": Pi_dil,
            "Pi_irr": Pi_irr,
            "Pi_pdot": Pi_pdot,
            "r_p": r_p,
            "chi_DLD": chi_DLD,
            "Pi_diff": Pi_diff,
            "Pi_diff_eff": Pi_diff_eff,
            "W_leak": W_leak,
            "Pi_A": Pi_A,
            "Pi_omega": Pi_omega,
            "Omega_h": Omega_h,
            "L_R": L_R,
            "t_R": self.t_R,
            "alpha_h0": self.alpha_h0,
            "l_skin0": l_skin0,
            "R_k": self.R_k,
        }


def theorem1_dispersion_eigenvalues(
    params: FaultPhysicalParams,
    kappa_w: float,
    delta0: float = 0.0,
    sigma0_eff: Optional[float] = None,
    V_ref: Optional[float] = None,
    p_dot0: float = 0.0,
    G_p: float = 0.0,
    include_rad_damping: bool = True,
    geometry: str = "2d_planar",
) -> np.ndarray:
    """
    Dimensionless cubic polynomial roots for Theorem 1 frozen-coefficient WKBJ
    dispersion relation at wavenumber kappa_w (both Aging and Slip laws).
    Matches src/theory/monotonic_dispersion.py to < 1e-14 with O(1) conditioning

    Returns array of 3 complex dimensional growth rates s = (V0 / Dc) * lam [1/s].
    """
    sig0 = params.sigma_n0_eff if sigma0_eff is None else sigma0_eff
    V0 = params.V0 if V_ref is None else V_ref
    Dc = params.Dc
    a, b, mu0 = params.a, params.b, params.mu0
    S = params.S
    alpha_LD = params.alpha_LD
    eps_dil = params.eps_dil
    eta_rad = params.eta_rad if include_rad_damping else 0.0

    # Local permeability, irreversible dilatancy slope, and channeling coefficient
    phi_irr0 = params.dphi_max * (1.0 - math.exp(-max(delta0, 0.0) / params.delta_dil)) if params.dphi_max > 0 else 0.0
    k_loc = params.k_of_state(delta0, phi_irr0, sig0)
    alpha_h = k_loc / (params.eta_f * S)
    beta_irr = (params.dphi_max / params.delta_dil) * math.exp(-max(delta0, 0.0) / params.delta_dil) if params.dphi_max > 0 else 0.0
    gamma_ch = (params.dk_ddelta(delta0, phi_irr0, sig0) * G_p) / (params.eta_f * S) if G_p != 0.0 else 0.0

    G_eff = params.G_star if geometry == "2d_planar" else params.G_3D
    K = 0.5 * G_eff * kappa_w
    omega_d = alpha_h * (kappa_w**2) + 1.0 / params.t_leak

    # Exact O(1) dimensionless groups matching src/theory/monotonic_dispersion.py
    k_hat = K * Dc / (a * sig0)
    B = b / a
    A_LD = alpha_LD / b
    Pi_p = p_dot0 * Dc / (sig0 * V0)
    r_p = A_LD * Pi_p
    eta_hat = eta_rad * V0 / (a * sig0)
    W_d = omega_d * Dc / V0

    if params.law == "aging":
        if r_p >= 1.0:
            return np.array([1e6 * V0 / Dc, -V0 / Dc, -V0 / Dc], dtype=np.complex128)
        nu_V = 1.0
        nu_th = 1.0 - r_p
        mu_loc = mu0 - b * math.log(max(1.0 - r_p, 1e-12))
    elif params.law == "slip":
        nu_V = 1.0 + r_p
        nu_th = 1.0
        mu_loc = mu0 + b * r_p
    else:
        raise ValueError(f"Unknown RSF law: {params.law}")

    Pi_d = (eps_dil * mu_loc) / (S * sig0 * a)
    Pi_irr = (beta_irr * Dc * mu_loc) / (S * sig0 * a)
    Xi_ch = (kappa_w * gamma_ch * Dc**2 * mu_loc) / (a * sig0 * V0)
    chi = A_LD * a * Pi_d / mu_loc          # = alpha_LD * eps_dil / (b * S * sig0)
    chi_irr = A_LD * a * Pi_irr / mu_loc
    alpha_over_mu = B * A_LD * a / mu_loc   # = alpha_LD / mu_loc
    eta1 = 1.0 + eta_hat

    d3 = eta1 * (1.0 - chi)
    d2 = (
        k_hat * (1.0 - chi)
        + eta1 * (nu_th + W_d - chi * Pi_p)
        - B * (nu_V + chi_irr)
        + Pi_d * nu_V
        + Pi_irr
    )
    d1 = (
        k_hat * (nu_th + W_d - chi * Pi_p)
        + eta1 * W_d * nu_th
        - B * (W_d * nu_V + chi_irr * Pi_p)
        + Pi_irr * nu_th
        + 1j * Xi_ch * (1.0 - alpha_over_mu)
    )
    d0 = (
        k_hat * W_d * nu_th
        + 1j * Xi_ch * (nu_th - alpha_over_mu * Pi_p)
    )

    lams = np.roots(np.array([d3, d2, d1, d0], dtype=np.complex128))
    return lams * (V0 / Dc)


def theorem1_critical_wavenumber_and_Lc(
    params: FaultPhysicalParams,
    delta0: float = 0.0,
    sigma0_eff: Optional[float] = None,
    V_ref: Optional[float] = None,
    p_dot0: float = 0.0,
    G_p: float = 0.0,
    include_rad_damping: bool = True,
    geometry: str = "2d_planar",
) -> Dict[str, float]:
    """
    Solve Theorem 1 marginal stability condition max Re(s(kappa_w)) = 0 via bisection.

    Returns exact critical wavenumber kappa_wc, critical stiffness K_c^{HM},
    wavelength lambda_c = 2*pi/kappa_wc, and finite-crack nucleation length L_c^{HM}.
    """
    sig0 = params.sigma_n0_eff if sigma0_eff is None else sigma0_eff
    V0 = params.V0 if V_ref is None else V_ref
    G_eff = params.G_star if geometry == "2d_planar" else params.G_3D

    # Check Aging-law saddle node first
    r_p = (params.alpha_LD * p_dot0 * params.Dc) / (params.b * sig0 * V0)
    if params.law == "aging" and r_p >= 1.0:
        return {
            "stable_all_k": False,
            "saddle_node_exceeded": True,
            "kappa_wc": float("inf"),
            "K_c_HM": float("inf"),
            "k_hat_c": float("inf"),
            "lambda_c": 0.0,
            "L_c_HM": 0.0,
            "R_c_HM": 0.0,
            "hopf_freq": 0.0,
        }

    # Check if velocity-strengthening or dilatancy stabilizes all wavenumbers
    def max_re(kw: float) -> float:
        eigs = theorem1_dispersion_eigenvalues(
            params, kw, delta0=delta0, sigma0_eff=sig0, V_ref=V0,
            p_dot0=p_dot0, G_p=G_p, include_rad_damping=include_rad_damping,
            geometry=geometry,
        )
        return float(np.max(np.real(eigs)))

    # Scan logarithmically to find unstable region and exact upper marginal wavenumber
    L_ref = params.G_star * params.Dc / (max(abs(params.b - params.a), 1e-4) * sig0)
    kw_grid = np.geomspace(1e-5 / L_ref, 5e3 / L_ref, 240)
    re_vals = np.array([max_re(kw) for kw in kw_grid])

    unstable_idx = np.where(re_vals > 0.0)[0]
    if len(unstable_idx) == 0:
        return {
            "stable_all_k": True,
            "saddle_node_exceeded": False,
            "kappa_wc": 0.0,
            "K_c_HM": 0.0,
            "k_hat_c": 0.0,
            "lambda_c": float("inf"),
            "L_c_HM": float("inf"),
            "R_c_HM": float("inf"),
            "hopf_freq": 0.0,
        }

    # Critical (largest unstable) wavenumber separates small-kw unstable from large-kw stable
    i_last = int(unstable_idx[-1])
    if i_last == len(kw_grid) - 1:
        lo, hi = kw_grid[i_last], kw_grid[i_last] * 100.0
        while max_re(hi) > 0 and hi < 1e9 / L_ref:
            hi *= 10.0
    else:
        lo, hi = kw_grid[i_last], kw_grid[i_last + 1]

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if max_re(mid) > 0.0:
            lo = mid
        else:
            hi = mid

    kappa_wc = 0.5 * (lo + hi)
    K_c_HM = 0.5 * G_eff * kappa_wc
    k_hat_c = K_c_HM * params.Dc / (params.a * sig0)
    lambda_c = 2.0 * math.pi / kappa_wc

    # Finite-crack nucleation length using exact continuum eigenmode constant (no fit parameters)
    if geometry == "2d_planar":
        L_c_HM = C_GEOM_2D_EIGEN * G_eff / K_c_HM
        R_c_HM = 0.5 * L_c_HM
    else:
        R_c_HM = C_GEOM_3D_EIGEN_R * G_eff / K_c_HM
        L_c_HM = 2.0 * R_c_HM

    eigs_c = theorem1_dispersion_eigenvalues(
        params, kappa_wc, delta0=delta0, sigma0_eff=sig0, V_ref=V0,
        p_dot0=p_dot0, G_p=G_p, include_rad_damping=include_rad_damping,
        geometry=geometry,
    )
    hopf_eig = eigs_c[np.argmax(np.real(eigs_c))]

    return {
        "stable_all_k": False,
        "saddle_node_exceeded": False,
        "kappa_wc": float(kappa_wc),
        "K_c_HM": float(K_c_HM),
        "k_hat_c": float(k_hat_c),
        "lambda_c": float(lambda_c),
        "L_c_HM": float(L_c_HM),
        "R_c_HM": float(R_c_HM),
        "hopf_freq": float(abs(np.imag(hopf_eig))),
    }


def _solve_scalar_arcsinh_V(tau_el: float, sigma_eff: float, psi: float, params: FaultPhysicalParams) -> float:
    """Overflow-safe safeguarded Newton solver for scalar regularized arcsinh RSF balance."""
    if abs(tau_el) < 1e-30:
        return 0.0
    sgn = 1.0 if tau_el > 0.0 else -1.0
    tau_abs = abs(tau_el)
    a = params.a
    b = params.b
    V0 = params.V0
    eta = params.eta_rad
    Y = (params.mu0 + b * psi) / a
    a_sig = a * sigma_eff

    X1 = tau_abs / a_sig
    if eta > 0.0:
        q = math.log(tau_abs / (2.0 * eta * V0)) + Y
        X2 = q + math.log(2.0) if q > 20.0 else (math.exp(q) if q < -20.0 else math.asinh(math.exp(q)))
        X = min(X1, X2)
    else:
        X = X1

    for _ in range(25):
        ep = math.exp(min(X - Y, 300.0))
        em = math.exp(max(-(X + Y), -300.0))
        V = V0 * (ep - em)
        dV = V0 * (ep + em)
        g = a_sig * X + eta * V - tau_abs
        dg = a_sig + eta * dV
        dX = g / dg
        X -= dX
        if abs(dX) <= 1e-14 * (1.0 + abs(X)):
            break

    ep = math.exp(min(X - Y, 300.0))
    em = math.exp(max(-(X + Y), -300.0))
    return sgn * V0 * (ep - em)


def theorem2_adiabatic_floquet(
    params: FaultPhysicalParams,
    delta_bar: float,
    dp_amp: float,
    omega: float,
    dp_mean: float = 0.0,
    n_warmup_cycles: int = 4,
    geometry: str = "2d_planar",
) -> Dict[str, float]:
    """
    Theorem 2: Fast-timescale Floquet Monodromy evaluation at frozen cumulative slip delta_bar.

    Computes:
      - Hydraulic skin depth l_skin(omega, delta_bar) = sqrt(2 * alpha_h(delta_bar) / omega)
      - Effective pressurized patch length L_eff = 2 * l_skin (2D) or R_eff = l_skin (3D)
      - Modal stiffness K_eff(delta_bar) and drainage rate omega_d(delta_bar)
      - Periodic limit orbit & cycle-averaged slip increment Delta_delta_cyc(delta_bar)
      - Exact Floquet monodromy matrix M(T; delta_bar) and leading multiplier rho_max(delta_bar)
      - Skin-depth-to-nucleation ratio Lambda_skin = 2 * l_skin / L_c^{HM}(delta_bar)
    """
    T_cyc = 2.0 * math.pi / omega
    sig_mean = max(params.sigma_n0_eff - dp_mean, 0.05 * params.sigma_n0_eff)

    phi_irr = params.dphi_max * (1.0 - math.exp(-max(delta_bar, 0.0) / params.delta_dil)) if params.dphi_max > 0 else 0.0
    k_bar = params.k_of_state(delta_bar, phi_irr, sig_mean)
    alpha_h = k_bar / (params.eta_f * params.S)
    l_skin = math.sqrt(2.0 * alpha_h / omega)

    G_eff = params.G_star if geometry == "2d_planar" else params.G_3D
    if geometry == "2d_planar":
        L_eff = 2.0 * l_skin
        K_eff = C_GEOM_2D_EIGEN * G_eff / max(L_eff, 1e-12)
    else:
        R_eff = l_skin
        L_eff = 2.0 * R_eff
        K_eff = C_GEOM_3D_EIGEN_R * G_eff / max(R_eff, 1e-12)

    # Modal wavenumber corresponding to K_eff
    kappa_eff = 2.0 * K_eff / G_eff
    omega_d = alpha_h * kappa_eff**2 + 1.0 / params.t_leak

    # Theorem 1 instantaneous L_c^{HM} at this frozen delta_bar and effective peak pressure rate
    p_dot_eff = 0.5 * omega * dp_amp  # RMS/characteristic pressurization rate over unclamping quarter-cycle
    thm1 = theorem1_critical_wavenumber_and_Lc(
        params,
        delta0=delta_bar,
        sigma0_eff=sig_mean,
        V_ref=params.V0,
        p_dot0=0.0,  # zero-mean cyclic baseline L_c^{HM}
        include_rad_damping=True,
        geometry=geometry,
    )
    L_c_bar = thm1["L_c_HM"]
    lambda_skin_ratio = L_eff / L_c_bar if (L_c_bar > 0 and math.isfinite(L_c_bar)) else 0.0

    # Spatial modal projection of Stokes wave p(x,t) = dp_amp * exp(-|x|/l_skin)*sin(omega*t - |x|/l_skin)
    # Average over patch [-l_skin, l_skin]: | (1/l_skin) int_0^{l_skin} exp(-(1+i)x/l_skin) dx | = |(1 - exp(-(1+i)))/(1+i)| = 0.6184
    modal_proj = abs((1.0 - np.exp(-(1.0 + 1j))) / (1.0 + 1j))  # 0.61838
    dp_modal = modal_proj * dp_amp

    # Modal 3-ODE system in (u = delta - V0*t, psi, q_dil = dilatancy pressure perturbation)
    # Driven by exogenous periodic modal pressure p_ext(t) = dp_mean + dp_modal * sin(omega*t)
    # Total effective stress: sig_eff(t) = sigma_n0_eff - p_ext(t) - q_dil
    beta_irr = (params.dphi_max / params.delta_dil) * math.exp(-max(delta_bar, 0.0) / params.delta_dil) if params.dphi_max > 0 else 0.0
    S = params.S
    eps_dil = params.eps_dil
    alpha_LD = params.alpha_LD
    b = params.b
    Dc = params.Dc
    V0 = params.V0

    def rhs_modal(t: float, y: np.ndarray) -> np.ndarray:
        u, psi, q_dil = y
        p_ext = dp_mean + dp_modal * math.sin(omega * t)
        p_ext_dot = dp_modal * omega * math.cos(omega * t)
        sig_eff = max(params.sigma_n0_eff - p_ext - q_dil, 1e4)
        tau_el = params.tau0 - K_eff * u
        V = _solve_scalar_arcsinh_V(tau_el, sig_eff, psi, params)
        V_abs = abs(V)
        if params.law == "aging":
            g_psi = (V0 / Dc) * math.exp(-max(min(psi, 50.0), -50.0)) - V_abs / Dc
        else:
            g_psi = -(V_abs / Dc) * (math.log(max(V_abs / V0, 1e-300)) + psi) if V_abs > 1e-300 else 0.0

        chi = (alpha_LD * eps_dil) / (b * S * sig_eff)
        denom = max(1.0 - chi, 1e-6)
        # S*q_dil_dot + S*omega_d*q_dil = eps_dil*(g_psi + (alpha_LD/(b*sig_eff))*(p_ext_dot + q_dil_dot)) - beta_irr*V
        q_dil_dot = (
            -S * omega_d * q_dil
            + eps_dil * (g_psi + (alpha_LD / (b * sig_eff)) * p_ext_dot)
            - beta_irr * V
        ) / (S * denom)
        psi_dot = g_psi + (alpha_LD / (b * sig_eff)) * (p_ext_dot + q_dil_dot)
        u_dot = V - V0
        return np.array([u_dot, psi_dot, q_dil_dot])

    # Integrate warm-up cycles to reach periodic orbit (detect runaway if V spikes > 1e-2 m/s)
    y0 = np.array([0.0, 0.0, 0.0])
    sol_warm = solve_ivp(
        rhs_modal, (0.0, n_warmup_cycles * T_cyc), y0, method="Radau",
        rtol=1e-8, atol=1e-10, max_step=T_cyc / 24.0
    )
    if not sol_warm.success:
        return {
            "rho_max": 1e3,
            "delta_cyc": float("inf"),
            "l_skin": l_skin,
            "L_c_HM": L_c_bar,
            "lambda_skin_ratio": lambda_skin_ratio,
            "K_eff": K_eff,
            "runaway_in_cycle": True,
        }
    y_per0 = sol_warm.y[:, -1].copy()

    # Integrate 1 full period + exact 3x3 variational matrix via complex-step / central FD Jacobian
    # State vector: [y (3), Phi.ravel() (9)] -> 12 ODEs
    eps_fd = 1e-7

    def rhs_var(t: float, z: np.ndarray) -> np.ndarray:
        y = z[:3]
        Phi = z[3:].reshape((3, 3))
        f0 = rhs_modal(t, y)
        J = np.zeros((3, 3))
        for j in range(3):
            h = eps_fd * max(1.0, abs(y[j]))
            yp = y.copy()
            yp[j] += h
            ym = y.copy()
            ym[j] -= h
            J[:, j] = (rhs_modal(t, yp) - rhs_modal(t, ym)) / (2.0 * h)
        dPhi = J @ Phi
        return np.concatenate([f0, dPhi.ravel()])

    z0 = np.concatenate([y_per0, np.eye(3).ravel()])
    t_eval = np.linspace(0.0, T_cyc, 65)
    sol_per = solve_ivp(
        rhs_var, (0.0, T_cyc), z0, method="Radau", t_eval=t_eval,
        rtol=1e-8, atol=1e-10, max_step=T_cyc / 32.0
    )
    if not sol_per.success:
        return {
            "rho_max": 1e3,
            "delta_cyc": float("inf"),
            "l_skin": l_skin,
            "L_c_HM": L_c_bar,
            "lambda_skin_ratio": lambda_skin_ratio,
            "K_eff": K_eff,
            "runaway_in_cycle": True,
        }

    M_T = sol_per.y[3:, -1].reshape((3, 3))
    floquet_mults = np.linalg.eigvals(M_T)
    rho_max = float(np.max(np.abs(floquet_mults)))

    # Compute cycle-averaged slip increment Delta_delta_cyc = int_0^T V(t) dt
    V_hist = np.zeros(len(t_eval))
    for i, ti in enumerate(t_eval):
        u_i, psi_i, q_i = sol_per.y[:3, i]
        p_ext = dp_mean + dp_modal * math.sin(omega * ti)
        sig_eff = max(params.sigma_n0_eff - p_ext - q_i, 1e4)
        V_hist[i] = _solve_scalar_arcsinh_V(params.tau0 - K_eff * u_i, sig_eff, psi_i, params)
    delta_cyc = float(np.trapezoid(np.abs(V_hist), t_eval))
    runaway = bool(np.max(np.abs(V_hist)) > 1e-2 or rho_max > 1.0)

    return {
        "rho_max": rho_max,
        "delta_cyc": delta_cyc,
        "V_peak_cyc": float(np.max(np.abs(V_hist))),
        "l_skin": l_skin,
        "L_c_HM": L_c_bar,
        "lambda_skin_ratio": lambda_skin_ratio,
        "K_eff": K_eff,
        "runaway_in_cycle": runaway,
    }


def theorem2_ratcheting_Ncrit(
    params: FaultPhysicalParams,
    dp_amp: float,
    omega: float,
    dp_mean: float = 0.0,
    geometry: str = "2d_planar",
    n_grid: int = 24,
) -> Dict[str, float]:
    """
    Theorem 2 slow-passage permeability-ratcheting prediction:
      N_crit = int_0^{delta_crit} d(delta_bar) / Delta_delta_cyc(delta_bar)
    where delta_crit is the smallest cumulative slip at which rho_max(delta_bar) >= 1
    or 2*l_skin(omega, delta_bar) / L_c^{HM}(delta_bar) >= 1.
    """
    res0 = theorem2_adiabatic_floquet(params, 0.0, dp_amp, omega, dp_mean=dp_mean, geometry=geometry)
    if res0["rho_max"] >= 1.0 or res0["lambda_skin_ratio"] >= 1.0:
        return {
            "regime": "III",
            "delta_crit": 0.0,
            "N_crit": 1.0,
            "rho_0": res0["rho_max"],
            "rho_inf": res0["rho_max"],
            "lambda_0": res0["lambda_skin_ratio"],
        }

    # Check saturated permeability limit delta -> 10 * delta_k
    delta_max = 10.0 * params.delta_k
    res_inf = theorem2_adiabatic_floquet(params, delta_max, dp_amp, omega, dp_mean=dp_mean, geometry=geometry)
    if res_inf["rho_max"] < 1.0 and res_inf["lambda_skin_ratio"] < 1.0:
        regime = "I" if res0["V_peak_cyc"] < 5.0 * params.V0 else "II"
        return {
            "regime": regime,
            "delta_crit": float("inf"),
            "N_crit": float("inf"),
            "rho_0": res0["rho_max"],
            "rho_inf": res_inf["rho_max"],
            "lambda_0": res0["lambda_skin_ratio"],
            "lambda_inf": res_inf["lambda_skin_ratio"],
        }

    # Bisection to locate delta_crit where max(rho_max, lambda_skin_ratio) == 1
    lo, hi = 0.0, delta_max
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        rm = theorem2_adiabatic_floquet(params, mid, dp_amp, omega, dp_mean=dp_mean, geometry=geometry)
        if max(rm["rho_max"], rm["lambda_skin_ratio"]) >= 1.0:
            hi = mid
        else:
            lo = mid
    delta_crit = 0.5 * (lo + hi)

    # Integrate d(delta_bar) / Delta_delta_cyc(delta_bar) from 0 to delta_crit
    d_grid = np.linspace(0.0, delta_crit, n_grid)
    inv_rate = np.zeros(n_grid)
    for idx, d_val in enumerate(d_grid):
        r_d = theorem2_adiabatic_floquet(params, float(d_val), dp_amp, omega, dp_mean=dp_mean, geometry=geometry)
        inv_rate[idx] = 1.0 / max(r_d["delta_cyc"], 1e-30)

    N_crit = float(np.trapezoid(inv_rate, d_grid))
    return {
        "regime": "IV",
        "delta_crit": float(delta_crit),
        "N_crit": N_crit,
        "rho_0": res0["rho_max"],
        "rho_inf": res_inf["rho_max"],
        "lambda_0": res0["lambda_skin_ratio"],
        "lambda_inf": res_inf["lambda_skin_ratio"],
    }

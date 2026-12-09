"""Monotonic dispersion relation, critical stiffness, and nucleation length calculations."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Literal, Tuple

import numpy as np
import sympy as sp

LawType = Literal["aging", "slip"]
GeomType = Literal["2d_planar", "3d_radial"]

# Crack-geometry stiffness and nucleation-length prefactors (2D vs. 3D)
GAMMA_2D = 2.0 / math.pi            # 0.6366197723675814: 2D plane-strain Griffith/Eshelby half-length (L_c^{2D} = (2/pi) G*/K_c)
GAMMA_2D_UR_HALF = 0.5789           # Uenishi & Rice (2003) 2D planar eigenmode nucleation half-length (0.5789 G*/K_c)
GAMMA_2D_UR_FULL = 1.1578           # Uenishi & Rice (2003) 2D planar eigenmode nucleation full-length (1.1578 G*/K_c)
GAMMA_3D = 7.0 * math.pi / 24.0     # 0.9162978572970231: 3D circular Eshelby peak-slip radius (R_c^{3D} = (7*pi/24) G/K_c at nu=0.25)
GAMMA_3D_EIGEN = 0.9926             # 3D radial axisymmetric eigenmode prefactor used in 2D radial PDE solver (0.9926 G_3D/K_c)
J01_BESSEL = 2.4048255576957727     # First zero of J_0(r) for 3D radial axisymmetric diffusion mode
RADIAL_DRAIN_FACTOR = (J01_BESSEL / GAMMA_3D) ** 2 / 4.0  # ~1.72202x faster radial drainage at fixed K

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "theory"


def _to_jsonable(obj):
    """Recursively convert non-finite floats (Inf, -Inf, NaN) to None for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_json(path: Path, data: dict) -> None:
    """Serialize data as JSON without NaN/Inf values."""
    clean = _to_jsonable(data)
    path.write_text(json.dumps(clean, indent=2, allow_nan=False), encoding="utf-8")


# 1. Exact SymPy Symbolic Derivation & Machine Verification
def derive_symbolic_theorem1() -> Dict[str, object]:
    """
    Derive exact dimensionless cubic dispersion polynomials for both Aging and Slip laws
    including finite pressurization rate, Linker-Dieterich coupling, reversible & irreversible
    dilatancy, drainage, convective channeling Xi_ch, and radiation damping eta_hat.
    Verify all 6 canonical literature reductions symbolically and numerically (< 1e-12).
    """
    s, lam = sp.symbols("s lam", complex=True)
    K, sigma0, V0, Dc, a, b, mu0 = sp.symbols("K sigma0 V0 Dc a b mu0", positive=True)
    S, omega_d, eps_dil, beta_irr, alpha_LD, p_dot0 = sp.symbols(
        "S omega_d eps_dil beta_irr alpha_LD p_dot0", nonnegative=True
    )
    eta_rad = sp.Symbol("eta_rad", nonnegative=True)
    kappa_w = sp.Symbol("kappa_w", positive=True)
    gamma_ch = sp.Symbol("gamma_ch", real=True)

    # Dimensionless groups
    k_hat = sp.Symbol("k_hat", positive=True)
    B = sp.Symbol("B", positive=True)
    Pi_d = sp.Symbol("Pi_d", nonnegative=True)
    Pi_irr = sp.Symbol("Pi_irr", nonnegative=True)
    W_d = sp.Symbol("W_d", positive=True)
    Pi_p = sp.Symbol("Pi_p", nonnegative=True)
    A_LD = sp.Symbol("A_LD", nonnegative=True)          # alpha_LD / b
    Xi_ch = sp.Symbol("Xi_ch", real=True)
    eta_hat = sp.Symbol("eta_hat", nonnegative=True)    # eta_rad * V0 / (a * sigma0)
    chi_DLD = sp.Symbol("chi_DLD", nonnegative=True)    # A_LD * a * Pi_d / mu0
    r_p = sp.Symbol("r_p", nonnegative=True)            # A_LD * Pi_p

    # State variables for exact symbolic differentiation of both RSF laws
    V_sym, th_sym, p_sym, pdot_sym = sp.symbols("V_sym th_sym p_sym pdot_sym", positive=True)

    F_aging = 1 - V_sym * th_sym / Dc + (alpha_LD * th_sym / (b * (sigma0 - p_sym))) * pdot_sym
    F_slip = -(V_sym * th_sym / Dc) * sp.log(V_sym * th_sym / Dc) + (
        alpha_LD * th_sym / (b * (sigma0 - p_sym))
    ) * pdot_sym

    th0_aging = sp.simplify(
        sp.solve(F_aging.subs({V_sym: V0, p_sym: 0, pdot_sym: p_dot0}), th_sym)[0]
    )
    # Slip quasi-steady state: -x ln(x) + (alpha_LD*p_dot0*Dc/(b*sigma0*V0))*x = 0 => x = exp(r_p)
    r_p_dim = alpha_LD * p_dot0 * Dc / (b * sigma0 * V0)
    th0_slip = (Dc / V0) * sp.exp(r_p_dim)
    # Verify zero of F_slip at th0_slip
    res_slip_ss = sp.simplify(F_slip.subs({V_sym: V0, th_sym: th0_slip, p_sym: 0, pdot_sym: p_dot0}))
    assert res_slip_ss == 0, f"Slip quasi-steady state residual nonzero: {res_slip_ss}"

    dim_subs = {
        s: (V0 / Dc) * lam,
        K: k_hat * a * sigma0 / Dc,
        eta_rad: eta_hat * a * sigma0 / V0,
        b: B * a,
        omega_d: W_d * V0 / Dc,
        p_dot0: Pi_p * sigma0 * V0 / Dc,
        eps_dil: Pi_d * S * sigma0 * a / mu0,
        beta_irr: Pi_irr * S * sigma0 * a / (Dc * mu0),
        gamma_ch: Xi_ch * a * sigma0 * V0 / (kappa_w * Dc**2 * mu0),
    }

    law_results = {}
    for law_name, F_law, th0_law in [
        ("aging", F_aging, th0_aging),
        ("slip", F_slip, th0_slip),
    ]:
        subs_ss = {V_sym: V0, th_sym: th0_law, p_sym: 0, pdot_sym: p_dot0}
        dF_dV = sp.simplify(sp.diff(F_law, V_sym).subs(subs_ss))
        dF_dth = sp.simplify(sp.diff(F_law, th_sym).subs(subs_ss))
        dF_dp = sp.simplify(sp.diff(F_law, p_sym).subs(subs_ss))
        dF_dpdot = sp.simplify(sp.diff(F_law, pdot_sym).subs(subs_ss))

        # Eq 1: force balance with radiation damping
        eq1_u = K + (eta_rad + a * sigma0 / V0) * s
        eq1_w = b * sigma0
        eq1_q = -mu0

        # Eq 2: state evolution (divided by th0_law)
        eq2_u = sp.simplify(-dF_dV * s / th0_law)
        eq2_w = sp.simplify(s - dF_dth)
        eq2_q = sp.simplify(-(dF_dp + s * dF_dpdot) / th0_law)

        # Eq 3: fluid mass conservation with dilatancy & convective channeling
        eq3_u = beta_irr * s + sp.I * S * kappa_w * gamma_ch
        eq3_w = -eps_dil * s
        eq3_q = S * (s + omega_d)

        M = sp.Matrix([[eq1_u, eq1_w, eq1_q], [eq2_u, eq2_w, eq2_q], [eq3_u, eq3_w, eq3_q]])
        det_dim = sp.simplify(M.det().subs(dim_subs) / (S * a * sigma0 * (V0 / Dc) ** 2 / Dc))
        det_dim = sp.simplify(det_dim.subs(alpha_LD, A_LD * B * a))

        # Verify unified (nu_V, nu_th) representation:
        #   Aging: nu_V = 1, nu_th = 1 - r_p
        #   Slip: nu_V = 1 + r_p, nu_th = 1
        nu_V_val = sp.Integer(1) if law_name == "aging" else 1 + A_LD * Pi_p
        nu_th_val = 1 - A_LD * Pi_p if law_name == "aging" else sp.Integer(1)

        M_dim_unified = sp.Matrix([
            [k_hat + (1 + eta_hat) * lam, B, -mu0 / a],
            [nu_V_val * lam, lam + nu_th_val, -A_LD * (Pi_p + lam)],
            [(a / mu0) * (Pi_irr * lam + sp.I * Xi_ch), -(a / mu0) * Pi_d * lam, lam + W_d],
        ])
        diff_unified = sp.simplify(det_dim - M_dim_unified.det())
        assert diff_unified == 0, f"Unified matrix mismatch for {law_name}: {diff_unified}"

        # Extract exact polynomial coefficients in lam (both with and without Xi_ch)
        poly_full = sp.Poly(sp.expand(det_dim), lam)
        coeffs_full = [sp.simplify(c) for c in poly_full.all_coeffs()]

        poly_sym = sp.Poly(sp.expand(det_dim.subs(Xi_ch, 0)), lam)
        d3, d2, d1, d0 = [sp.simplify(c) for c in poly_sym.all_coeffs()]

        # Express in terms of chi_DLD = A_LD * a * Pi_d / mu0 and r_p = A_LD * Pi_p
        # Keep A_LD*a/mu0 -> chi_DLD / Pi_d where clean, and also save exact raw forms
        C2 = sp.simplify(d2 / d3)
        C1 = sp.simplify(d1 / d3)
        C0 = sp.simplify(d0 / d3)

        # Verify compact explicit formulas for d3, d2, d1, d0
        # Let eta_1 = 1 + eta_hat, chi = A_LD * a * Pi_d / mu0, chi_irr = A_LD * a * Pi_irr / mu0
        chi_expr = A_LD * a * Pi_d / mu0
        chi_irr_expr = A_LD * a * Pi_irr / mu0
        eta1 = 1 + eta_hat

        d3_exact = eta1 * (1 - chi_expr)
        d2_exact = (
            k_hat * (1 - chi_expr)
            + eta1 * (nu_th_val + W_d - chi_expr * Pi_p)
            - B * (nu_V_val + chi_irr_expr)
            + Pi_d * nu_V_val
            + Pi_irr
        )
        d1_exact = (
            k_hat * (nu_th_val + W_d - chi_expr * Pi_p)
            + eta1 * W_d * nu_th_val
            - B * (W_d * nu_V_val + chi_irr_expr * Pi_p)
            + Pi_irr * nu_th_val
        )
        d0_exact = k_hat * W_d * nu_th_val

        assert sp.simplify(d3 - d3_exact) == 0, f"d3 exact mismatch ({law_name}): {sp.simplify(d3 - d3_exact)}"
        assert sp.simplify(d2 - d2_exact) == 0, f"d2 exact mismatch ({law_name}): {sp.simplify(d2 - d2_exact)}"
        assert sp.simplify(d1 - d1_exact) == 0, f"d1 exact mismatch ({law_name}): {sp.simplify(d1 - d1_exact)}"
        assert sp.simplify(d0 - d0_exact) == 0, f"d0 exact mismatch ({law_name}): {sp.simplify(d0 - d0_exact)}"

        # Also verify complex channeling corrections (Xi_ch != 0):
        # Adding +i*(a/mu0)*Xi_ch to M[2,0] adds to det:
        #   -B * [ +A_LD*(Pi_p+lam) * i*(a/mu0)*Xi_ch ] + (-mu0/a)*[-(lam+nu_th)*i*(a/mu0)*Xi_ch]
        #   = i * Xi_ch * [ (1 - B*A_LD*a/mu0)*lam + (nu_th - B*A_LD*Pi_p*a/mu0) ]
        # Identity: B*A_LD*a/mu0 = (b/a)*(alpha_LD/b)*(a/mu0) = alpha_LD/mu0.
        ch_add = sp.I * Xi_ch * ((1 - B * A_LD * a / mu0) * lam + (nu_th_val - B * A_LD * Pi_p * a / mu0))
        assert sp.simplify(det_dim - (det_dim.subs(Xi_ch, 0) + ch_add)) == 0, (
            f"Channeling term mismatch ({law_name}): {sp.simplify(det_dim - (det_dim.subs(Xi_ch, 0) + ch_add))}"
        )

        # Verify canonical reductions symbolically
        # (1) Ruina (1983): Pi_d=Pi_irr=Pi_p=Xi_ch=eta_hat=0
        det_ruina = sp.factor(det_dim.subs({Pi_d: 0, Pi_irr: 0, Pi_p: 0, Xi_ch: 0, eta_hat: 0}))
        expected_ruina = (lam + W_d) * (lam**2 + (k_hat + 1 - B) * lam + k_hat)
        assert sp.simplify(det_ruina - expected_ruina) == 0

        # (2) Segall & Rice (1995): Pi_irr=Pi_p=A_LD=Xi_ch=eta_hat=0
        RH_sr = sp.simplify((d2 * d1 - d3 * d0).subs({Pi_irr: 0, Pi_p: 0, A_LD: 0, eta_hat: 0}))
        Delta = k_hat - (B - 1)
        expected_RH_sr = (Delta + Pi_d) * k_hat + W_d * Delta * (Delta + W_d + Pi_d)
        assert sp.simplify(RH_sr - expected_RH_sr) == 0

        # (3) Alghannam & Juanes (2020) finite-rate drained limit: Pi_d=Pi_irr=Xi_ch=eta_hat=0
        det_aj = sp.factor(det_dim.subs({Pi_d: 0, Pi_irr: 0, Xi_ch: 0, eta_hat: 0}))
        expected_aj = (lam + W_d) * (lam**2 + (k_hat + nu_th_val - B * nu_V_val) * lam + k_hat * nu_th_val)
        assert sp.simplify(det_aj - expected_aj) == 0

        # (4) Heimisson et al. (2021) undrained dilatancy + Linker-Dieterich: W_d->0, Pi_irr=Pi_p=Xi_ch=eta_hat=0
        # Cubic becomes lam * [ (1-chi)*lam^2 + ((1-chi)*k_hat + 1 - B + Pi_d)*lam + k_hat ] = 0
        det_h21 = sp.simplify(det_dim.subs({W_d: 0, Pi_irr: 0, Pi_p: 0, Xi_ch: 0, eta_hat: 0}))
        expected_h21 = lam * ((1 - chi_expr) * lam**2 + ((1 - chi_expr) * k_hat + 1 - B + Pi_d) * lam + k_hat)
        assert sp.simplify(det_h21 - expected_h21) == 0

        law_results[law_name] = {
            "nu_V": str(nu_V_val),
            "nu_theta": str(nu_th_val),
            "d3_latex": sp.latex(sp.factor(d3)),
            "d2_latex": sp.latex(d2_exact),
            "d1_latex": sp.latex(d1_exact),
            "d0_latex": sp.latex(sp.factor(d0_exact)),
            "C2_latex": sp.latex(sp.factor(C2)),
            "C1_latex": sp.latex(sp.factor(C1)),
            "C0_latex": sp.latex(sp.factor(C0)),
            "channeling_correction_latex": sp.latex(ch_add),
            "drained_kc_formula": (
                "B - 1 + A_LD * Pi_p - eta_hat"
                if law_name == "aging"
                else "B * (1 + A_LD * Pi_p) - 1 - eta_hat"
            ),
        }

    # (5) Dunham (2024) constant-friction aseismic limit (dimensional M as a->0, b->0, eps_dil->0, eta_rad->0)
    M_dunham = sp.Matrix([
        [K, 0, -mu0],
        [s / Dc, s + V0 / Dc, 0],
        [beta_irr * s + sp.I * S * kappa_w * gamma_ch, 0, S * (s + omega_d)],
    ])
    det_dunham = sp.factor(M_dunham.det())
    s_dunham = sp.simplify(sp.solve(det_dunham / (s + V0 / Dc), s)[0])
    s_dunham_expected = -(S * K * omega_d + sp.I * S * kappa_w * gamma_ch * mu0) / (S * K + beta_irr * mu0)
    assert sp.simplify(s_dunham - s_dunham_expected) == 0

    # (6) Solvability limit: dynamic well-posedness horizon under finite overpressure Delta_p:
    #     As pore pressure rises by Delta_p, effective normal stress falls to sigma'_n = sigma0 - dp,
    #     amplifying chi_DLD(dp) = chi_0 / (1 - dp / sigma0). Leading inertial-free cubic coefficient
    #     d3 = (1 + eta_hat)*(1 - chi_DLD(dp)) vanishes at Delta_p_wp = sigma0 * (1 - chi_0) < sigma0,
    #     triggering Hadamard short-wavelength ill-posedness strictly BEFORE hydraulic fracturing (dp = sigma0)
    dp_sym, chi0_sym = sp.symbols("dp chi0", positive=True)
    chi_dp = chi0_sym / (1 - dp_sym / sigma0)
    dp_wp_expr = sp.simplify(sp.solve(sp.Eq(chi_dp, 1), dp_sym)[0])
    assert sp.simplify(dp_wp_expr - sigma0 * (1 - chi0_sym)) == 0

    nu_ref = 0.25
    return {
        "laws": law_results,
        "dunham2024_aseismic_root_latex": sp.latex(s_dunham),
        "critical_pressurization_rate": {
            "aging_saddle_node": "p_dot_crit = b * sigma'_0 * V0 / (alpha_LD * Dc)  [r_p = 1]",
            "slip_behavior": "Smooth V0*theta0/Dc = exp(r_p), no finite-r_p saddle node; stronger small-r_p destabilization slope d(k_hat_c)/d(r_p) = b/a > 1",
        },
        "dilatancy_LD_wellposedness": "chi_DLD = alpha_LD * eps_dil / (b * S * sigma'_0) < 1",
        "dynamic_wellposedness_horizon_remark": {
            "formula": "Delta_p_wp = sigma'_n0 * (1 - chi_0), where chi_0 = alpha_LD * eps_dil / (b * S * sigma'_n0)",
            "latex": sp.latex(dp_wp_expr),
            "chi_DLD_of_dp_latex": sp.latex(chi_dp),
            "physical_meaning": (
                "Under finite overpressure Delta_p, chi_DLD(Delta_p) = chi_0 / (1 - Delta_p/sigma'_n0) reaches unity "
                "at Delta_p_wp = sigma'_n0 * (1 - chi_0) < sigma'_n0, causing Hadamard ultra-short-wavelength "
                "blow-up (d3 -> 0+) strictly prior to tensile hydraulic fracturing (Delta_p = sigma'_n0)."
            ),
            "normalized_horizon_at_chi0_0p08": 1.0 - 0.08,
            "normalized_horizon_at_chi0_0p23": 1.0 - 0.23,
            "symbolic_verified": True,
        },
        "geometry_prefactors": {
            "gamma_2D_griffith_half_length": GAMMA_2D,
            "gamma_2D_uenishi_rice_half_length": GAMMA_2D_UR_HALF,
            "gamma_2D_uenishi_rice_full_length": GAMMA_2D_UR_FULL,
            "gamma_3D_eshelby_radius_nu025": GAMMA_3D,
            "gamma_3D_axisymmetric_eigenmode": GAMMA_3D_EIGEN,
            "modulus_convention_note": (
                "2D plane-strain uses G* = G/(1-nu) for Mode II (or G for Mode III): L_c^{2D} = (2/pi) G*/K_c, "
                "L_c^{UR} = 1.1578 G*/K_c (full length). 3D circular Eshelby crack uses shear modulus G: "
                "R_c^{3D} = (7*pi/24) G/K_c at nu=0.25 (peak-slip stiffness), with axisymmetric PDE eigenmode "
                "prefactor 0.9926 G_3D/K_c."
            ),
            "ratio_Rc3D_to_Lc2D_ModeIII_Gstar_eq_G": GAMMA_3D / GAMMA_2D,
            "ratio_Rc3D_to_Lc2D_ModeII_nu025": (GAMMA_3D * (1.0 - nu_ref)) / GAMMA_2D,
            "radial_bessel_drainage_factor": RADIAL_DRAIN_FACTOR,
        },
        "symbolic_assertions_passed": True,
    }


# 2. Fast Exact Numerical Dispersion Solver (Both Aging & Slip Laws)
def dispersion_coeffs(
    k_hat: float,
    B: float = 1.875,
    Pi_d: float = 0.40,
    Pi_irr: float = 0.15,
    W_d: float = 0.50,
    Pi_p: float = 0.0,
    A_LD: float = 15.0,
    Xi_ch: float = 0.0,
    eta_hat: float = 0.0,
    a: float = 0.008,
    mu0: float = 0.60,
    law: LawType = "aging",
) -> Tuple[complex, complex, complex, complex]:
    """
    Return cubic dispersion polynomial coefficients (d3, d2, d1, d0) in lam
    for P(lam) = d3*lam^3 + d2*lam^2 + d1*lam + d0 = 0.
    match to the SymPy-verified determinant.
    """
    r_p = A_LD * Pi_p
    if law == "aging":
        nu_V = 1.0
        nu_th = 1.0 - r_p
    elif law == "slip":
        nu_V = 1.0 + r_p
        nu_th = 1.0
    else:
        raise ValueError(f"Unknown law: {law}")

    chi = A_LD * a * Pi_d / mu0          # chi_DLD
    chi_irr = A_LD * a * Pi_irr / mu0
    alpha_over_mu = B * A_LD * a / mu0   # alpha_LD / mu0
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
    return (complex(d3), complex(d2), complex(d1), complex(d0))


def max_growth_rate(
    k_hat: float,
    **kwargs,
) -> Tuple[float, complex]:
    """Return (max Re(lam), leading eigenvalue lam*) for given parameters."""
    coeffs = dispersion_coeffs(k_hat, **kwargs)
    roots = np.roots(coeffs)
    idx = int(np.argmax(roots.real))
    return float(roots[idx].real), complex(roots[idx])


def critical_stiffness_modal(
    B: float = 1.875,
    Pi_d: float = 0.40,
    Pi_irr: float = 0.15,
    W_d: float = 0.50,
    Pi_p: float = 0.0,
    A_LD: float = 15.0,
    Xi_ch: float = 0.0,
    eta_hat: float = 0.0,
    a: float = 0.008,
    mu0: float = 0.60,
    law: LawType = "aging",
    k_max: float = 200.0,
) -> Tuple[float, float]:
    """
    Compute exact modal critical stiffness k_hat_c (at fixed W_d) and Hopf frequency Im(lam*).
    Returns (0.0, 0.0) if unconditionally stable for all k_hat > 0.
    Returns (np.inf, 0.0) if saddle-node unstable (r_p >= 1 in aging law) or chi_DLD >= 1.
    """
    chi = A_LD * a * Pi_d / mu0
    r_p = A_LD * Pi_p
    if chi >= 1.0 - 1e-12:
        return float("inf"), 0.0
    if law == "aging" and r_p >= 1.0 - 1e-12:
        return float("inf"), 0.0

    kw = dict(
        B=B, Pi_d=Pi_d, Pi_irr=Pi_irr, W_d=W_d, Pi_p=Pi_p,
        A_LD=A_LD, Xi_ch=Xi_ch, eta_hat=eta_hat, a=a, mu0=mu0, law=law,
    )

    # For symmetric real case (Xi_ch == 0), check quadratic Routh-Hurwitz first
    if abs(Xi_ch) < 1e-15:
        nu_V = 1.0 if law == "aging" else 1.0 + r_p
        nu_th = (1.0 - r_p) if law == "aging" else 1.0
        chi_irr = A_LD * a * Pi_irr / mu0
        eta1 = 1.0 + eta_hat

        # d2 = p2*k + q2, d1 = p1*k + q1, d0 = p0*k, d3 = const > 0
        p2 = 1.0 - chi
        q2 = eta1 * (nu_th + W_d - chi * Pi_p) - B * (nu_V + chi_irr) + Pi_d * nu_V + Pi_irr
        p1 = nu_th + W_d - chi * Pi_p
        q1 = eta1 * W_d * nu_th - B * (W_d * nu_V + chi_irr * Pi_p) + Pi_irr * nu_th
        p0 = W_d * nu_th
        d3 = eta1 * (1.0 - chi)

        # Routh-Hurwitz stability requires d2 > 0, d1 > 0, d0 > 0, and H(k) = d2*d1 - d3*d0 > 0.
        # H(k) = (p2*p1)*k^2 + (p2*q1 + q2*p1 - d3*p0)*k + q2*q1
        A_q = p2 * p1
        B_q = p2 * q1 + q2 * p1 - d3 * p0
        C_q = q2 * q1

        # Candidate boundary values where d2=0, d1=0, or H(k)=0
        candidates = [0.0]
        if p2 > 0 and -q2 / p2 > 0:
            candidates.append(-q2 / p2)
        if abs(p1) > 1e-15 and -q1 / p1 > 0:
            candidates.append(-q1 / p1)
        if abs(A_q) > 1e-15:
            disc = B_q * B_q - 4.0 * A_q * C_q
            if disc >= 0.0:
                sq = math.sqrt(disc)
                for rt in [(-B_q - sq) / (2.0 * A_q), (-B_q + sq) / (2.0 * A_q)]:
                    if rt > 0.0:
                        candidates.append(rt)
        elif abs(B_q) > 1e-15:
            rt = -C_q / B_q
            if rt > 0.0:
                candidates.append(rt)

        # Find largest root where instability transitions to stability (max Re(lam) crosses 0 downward)
        # First check if stable even at k -> 0+
        mr_tiny, _ = max_growth_rate(1e-9, **kw)
        if mr_tiny <= 1e-12:
            # Check if there is any unstable intermediate pocket
            kc_found = 0.0
            for c in sorted(candidates, reverse=True):
                if c > 1e-9:
                    mr_below, _ = max_growth_rate(max(1e-10, c * (1.0 - 1e-5)), **kw)
                    mr_above, _ = max_growth_rate(c * (1.0 + 1e-5), **kw)
                    if mr_below > 0.0 and mr_above <= 0.0:
                        kc_found = c
                        break
            if kc_found == 0.0:
                return 0.0, 0.0
            _, rt_star = max_growth_rate(kc_found, **kw)
            return float(kc_found), float(abs(rt_star.imag))

        # Unstable at k -> 0+; pick the largest positive candidate that actually transitions + -> -
        for c in sorted(candidates, reverse=True):
            if c > 0.0:
                mr_above, _ = max_growth_rate(c * (1.0 + 1e-6) + 1e-9, **kw)
                mr_below, _ = max_growth_rate(max(1e-10, c * (1.0 - 1e-6)), **kw)
                if mr_above <= 1e-9 and mr_below >= -1e-9:
                    _, rt_star = max_growth_rate(c, **kw)
                    return float(c), float(abs(rt_star.imag))

    # General bisection fallback (used for Xi_ch != 0 or edge cases)
    mr_lo, _ = max_growth_rate(1e-8, **kw)
    if mr_lo <= 0.0:
        # Probe grid to verify no intermediate instability pocket
        probe_grid = np.geomspace(1e-6, 10.0, 60)
        mrs = [max_growth_rate(float(k), **kw)[0] for k in probe_grid]
        if max(mrs) <= 0.0:
            return 0.0, 0.0
        lo = float(probe_grid[int(np.argmax(mrs))])
    else:
        lo = 1e-8

    hi = max(lo * 2.0, 2.0)
    while max_growth_rate(hi, **kw)[0] > 0.0:
        hi *= 2.0
        if hi > k_max:
            return float("inf"), 0.0

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if max_growth_rate(mid, **kw)[0] > 0.0:
            lo = mid
        else:
            hi = mid
    kc = 0.5 * (lo + hi)
    _, rt_star = max_growth_rate(kc, **kw)
    return float(kc), float(abs(rt_star.imag))


def critical_continuum_nucleation(
    R_k: float = 1.0,
    Pi_diff: float = 0.05,
    W_leak: float = 0.01,
    B: float = 1.875,
    Pi_d: float = 0.40,
    Pi_irr: float = 0.15,
    Pi_p: float = 0.0,
    A_LD: float = 15.0,
    Xi_ch: float = 0.0,
    eta_hat: float = 0.0,
    a: float = 0.008,
    mu0: float = 0.60,
    law: LawType = "aging",
    geom: GeomType = "2d_planar",
) -> Tuple[float, float, float]:
    """
    Solve the coupled continuum dispersion relation where drainage depends on wavenumber:
        W_d(k_hat) = drain_geom * R_k * Pi_diff * k_hat^2 + W_leak
    with drain_geom = 1.0 (2D planar) or RADIAL_DRAIN_FACTOR = (j_{0,1}/gamma_3D)^2 / 4 (3D radial).

    Returns:
        (k_hat_c, L_c_over_LR, hopf_freq)
    where:
        L_c^{HM} / L_R = gamma_geom * (B - 1) / k_hat_c
    (and for direct comparison to L_R = G* Dc / ((b-a)*sigma'_0), note that at Ruina drained limit
     k_hat_c = B - 1 => L_c^{2D} / L_R = 2/pi, R_c^{3D} / L_R = 7*pi/24, while normalized ratio
     L_c^{HM} / L_c^{Ruina,geom} = (B - 1) / k_hat_c).
    """
    chi = A_LD * a * Pi_d / mu0
    r_p = A_LD * Pi_p
    gamma_geom = GAMMA_2D if geom == "2d_planar" else GAMMA_3D
    drain_geom = 1.0 if geom == "2d_planar" else RADIAL_DRAIN_FACTOR

    if chi >= 1.0 - 1e-12 or (law == "aging" and r_p >= 1.0 - 1e-12):
        return float("inf"), 0.0, 0.0

    # Fast exact vectorized Routh-Hurwitz scan & bisection for real symmetric case (Xi_ch == 0):
    # For real cubic d3*lam^3 + d2*lam^2 + d1*lam + d0 = 0 with d3 > 0, d0 > 0:
    #   max Re(lam) > 0 <=> d2 <= 0 OR d1 <= 0 OR (d2*d1 - d3*d0) <= 0 (exact)
    if abs(Xi_ch) < 1e-15:
        nu_V = 1.0 if law == "aging" else 1.0 + r_p
        nu_th = (1.0 - r_p) if law == "aging" else 1.0
        chi_irr = A_LD * a * Pi_irr / mu0
        eta1 = 1.0 + eta_hat
        d3 = eta1 * (1.0 - chi)

        def is_unstable_vec(kh_arr: np.ndarray) -> np.ndarray:
            wd = drain_geom * R_k * Pi_diff * (kh_arr * kh_arr) + W_leak
            d2 = (
                kh_arr * (1.0 - chi)
                + eta1 * (nu_th + wd - chi * Pi_p)
                - B * (nu_V + chi_irr)
                + Pi_d * nu_V
                + Pi_irr
            )
            d1 = (
                kh_arr * (nu_th + wd - chi * Pi_p)
                + eta1 * wd * nu_th
                - B * (wd * nu_V + chi_irr * Pi_p)
                + Pi_irr * nu_th
            )
            d0 = kh_arr * wd * nu_th
            return (d2 <= 0.0) | (d1 <= 0.0) | (d2 * d1 - d3 * d0 <= 0.0)

        def is_unstable_scalar(kh: float) -> bool:
            wd = drain_geom * R_k * Pi_diff * (kh * kh) + W_leak
            d2 = (
                kh * (1.0 - chi)
                + eta1 * (nu_th + wd - chi * Pi_p)
                - B * (nu_V + chi_irr)
                + Pi_d * nu_V
                + Pi_irr
            )
            if d2 <= 0.0:
                return True
            d1 = (
                kh * (nu_th + wd - chi * Pi_p)
                + eta1 * wd * nu_th
                - B * (wd * nu_V + chi_irr * Pi_p)
                + Pi_irr * nu_th
            )
            if d1 <= 0.0:
                return True
            d0 = kh * wd * nu_th
            return (d2 * d1 - d3 * d0) <= 0.0

        k_scan = np.concatenate([
            np.geomspace(1e-5, 0.05, 40),
            np.linspace(0.05, 3.0, 120),
            np.geomspace(3.0, 30.0, 40),
        ])
        unst = is_unstable_vec(k_scan)
        if not np.any(unst):
            return 0.0, float("inf"), 0.0

        i_last = int(np.where(unst)[0][-1])
        lo = float(k_scan[i_last])
        if i_last + 1 < len(k_scan):
            hi = float(k_scan[i_last + 1])
        else:
            hi = lo * 2.0
            while is_unstable_scalar(hi):
                hi *= 2.0
                if hi > 500.0:
                    return float("inf"), 0.0, 0.0

        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if is_unstable_scalar(mid):
                lo = mid
            else:
                hi = mid
        kc = 0.5 * (lo + hi)
        wd_c = drain_geom * R_k * Pi_diff * (kc * kc) + W_leak
        _, rt_star = max_growth_rate(
            kc, B=B, Pi_d=Pi_d, Pi_irr=Pi_irr, W_d=wd_c, Pi_p=Pi_p,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0, law=law,
        )
        Lc_over_LR = gamma_geom * (B - 1.0) / kc
        return float(kc), float(Lc_over_LR), float(abs(rt_star.imag))

    def eval_mr(kh: float) -> Tuple[float, complex]:
        wd = drain_geom * R_k * Pi_diff * (kh ** 2) + W_leak
        return max_growth_rate(
            kh, B=B, Pi_d=Pi_d, Pi_irr=Pi_irr, W_d=wd, Pi_p=Pi_p,
            A_LD=A_LD, Xi_ch=Xi_ch, eta_hat=eta_hat, a=a, mu0=mu0, law=law,
        )

    k_scan = np.concatenate([
        np.geomspace(1e-5, 0.05, 40),
        np.linspace(0.05, 3.0, 120),
        np.geomspace(3.0, 30.0, 40),
    ])
    mrs = np.array([eval_mr(float(k))[0] for k in k_scan])

    if np.max(mrs) <= 1e-12:
        # Unconditionally stable at all wavenumbers
        return 0.0, float("inf"), 0.0

    # Find highest index with mrs > 0
    pos_idx = np.where(mrs > 0.0)[0]
    i_last = int(pos_idx[-1])
    lo = float(k_scan[i_last])
    if i_last + 1 < len(k_scan):
        hi = float(k_scan[i_last + 1])
    else:
        hi = lo * 2.0
        while eval_mr(hi)[0] > 0.0:
            hi *= 2.0
            if hi > 500.0:
                return float("inf"), 0.0, 0.0

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if eval_mr(mid)[0] > 0.0:
            lo = mid
        else:
            hi = mid
    kc = 0.5 * (lo + hi)
    _, rt_star = eval_mr(kc)
    Lc_over_LR = gamma_geom * (B - 1.0) / kc
    return float(kc), float(Lc_over_LR), float(abs(rt_star.imag))


# 3. Quantitative Verification of All 6 Literature Reductions (< 1e-12)
def verify_six_reductions() -> Dict[str, Dict[str, float]]:
    """Explicitly assert all 6 canonical literature reductions to < 1e-12 error."""
    B = 1.875
    a = 0.008
    mu0 = 0.60
    A_LD = 15.0
    checks = {}

    # 1. Ruina (1983)
    for law in ("aging", "slip"):
        kc, wf = critical_stiffness_modal(
            B=B, Pi_d=0.0, Pi_irr=0.0, W_d=1.0, Pi_p=0.0, A_LD=0.0,
            Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law=law,
        )
        kc_exact = B - 1.0
        wf_exact = math.sqrt(B - 1.0)
        err_k = abs(kc - kc_exact)
        err_w = abs(wf - wf_exact)
        assert err_k < 1e-12 and err_w < 1e-12, f"Ruina reduction failed ({law}): {err_k}, {err_w}"
        checks[f"ruina1983_{law}"] = {
            "computed_kc": kc, "exact_kc": kc_exact, "abs_err_kc": err_k,
            "computed_omega": wf, "exact_omega": wf_exact, "abs_err_omega": err_w,
        }

    # 2. Segall & Rice (1995) -- both finite W_d and undrained limit W_d -> 0
    Pi_d_sr = 0.40
    W_d_sr = 0.50
    # quadratic: (k - (B-1) + Pi_d)*k + W_d*(k - (B-1))*(k - (B-1) + W_d + Pi_d) = 0
    # Let D = k - (B-1) => (1 + W_d)*D^2 + (B - 1 + Pi_d + W_d*(W_d + Pi_d))*D + Pi_d*(B - 1) = 0
    qa = 1.0 + W_d_sr
    qb = (B - 1.0) + Pi_d_sr + W_d_sr * (W_d_sr + Pi_d_sr)
    qc = Pi_d_sr * (B - 1.0)
    D_exact = (-qb + math.sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa)
    kc_sr_exact = (B - 1.0) + D_exact
    kc_sr_comp, _ = critical_stiffness_modal(
        B=B, Pi_d=Pi_d_sr, Pi_irr=0.0, W_d=W_d_sr, Pi_p=0.0, A_LD=0.0,
        Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
    )
    err_sr = abs(kc_sr_comp - kc_sr_exact)
    assert err_sr < 1e-12, f"Segall & Rice 1995 finite-W_d failed: {err_sr}"
    # Undrained W_d = 1e-12
    kc_sr_undr, _ = critical_stiffness_modal(
        B=B, Pi_d=Pi_d_sr, Pi_irr=0.0, W_d=1e-13, Pi_p=0.0, A_LD=0.0,
        Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
    )
    err_sr_undr = abs(kc_sr_undr - (B - 1.0 - Pi_d_sr))
    assert err_sr_undr < 1e-12, f"Segall & Rice 1995 undrained failed: {err_sr_undr}"
    checks["segall_rice1995"] = {
        "computed_kc_finite_Wd": kc_sr_comp, "exact_kc_finite_Wd": kc_sr_exact, "abs_err": err_sr,
        "computed_kc_undrained": kc_sr_undr, "exact_kc_undrained": B - 1.0 - Pi_d_sr, "abs_err_undrained": err_sr_undr,
    }

    # 3. Alghannam & Juanes (2020) finite pressurization rate (Aging & Slip)
    Pi_p_aj = 0.02
    r_p_aj = A_LD * Pi_p_aj  # 0.30
    kc_aj_aging, _ = critical_stiffness_modal(
        B=B, Pi_d=0.0, Pi_irr=0.0, W_d=2.0, Pi_p=Pi_p_aj, A_LD=A_LD,
        Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
    )
    kc_aj_aging_exact = (B - 1.0) + r_p_aj
    err_aj_a = abs(kc_aj_aging - kc_aj_aging_exact)
    assert err_aj_a < 1e-12, f"Alghannam & Juanes 2020 aging failed: {err_aj_a}"

    kc_aj_slip, _ = critical_stiffness_modal(
        B=B, Pi_d=0.0, Pi_irr=0.0, W_d=2.0, Pi_p=Pi_p_aj, A_LD=A_LD,
        Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="slip",
    )
    kc_aj_slip_exact = B * (1.0 + r_p_aj) - 1.0
    err_aj_s = abs(kc_aj_slip - kc_aj_slip_exact)
    assert err_aj_s < 1e-12, f"Alghannam & Juanes 2020 slip failed: {err_aj_s}"
    checks["alghannam_juanes2020"] = {
        "aging_computed": kc_aj_aging, "aging_exact": kc_aj_aging_exact, "aging_abs_err": err_aj_a,
        "slip_computed": kc_aj_slip, "slip_exact": kc_aj_slip_exact, "slip_abs_err": err_aj_s,
    }

    # 4. Heimisson et al. (2021) undrained dilatancy + Linker-Dieterich
    chi_h21 = A_LD * a * Pi_d_sr / mu0
    kc_h21_exact = (B - 1.0 - Pi_d_sr) / (1.0 - chi_h21)
    kc_h21_comp, _ = critical_stiffness_modal(
        B=B, Pi_d=Pi_d_sr, Pi_irr=0.0, W_d=1e-13, Pi_p=0.0, A_LD=A_LD,
        Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0, law="aging",
    )
    err_h21 = abs(kc_h21_comp - kc_h21_exact)
    assert err_h21 < 1e-12, f"Heimisson et al. 2021 failed: {err_h21}"
    checks["heimisson2021"] = {
        "chi_DLD": chi_h21, "computed_kc": kc_h21_comp, "exact_kc": kc_h21_exact, "abs_err": err_h21,
    }

    # 5. Dunham (2024) constant-friction aseismic limit (dimensional check as a, b -> 1e-14)
    K_d, sig_d, V0_d, Dc_d, S_d, wd_d, beta_d, mu_d = 5e8, 30e6, 1e-6, 1e-4, 1e-10, 0.2, 5e-5, 0.6
    eps_ab = 1e-14
    # Assemble exact dimensional 3x3 determinant coefficients in s with a = b = eps_ab, eps_dil = 0, gamma_ch = 0
    # M = [[K + (a*sig/V0)*s, b*sig, -mu], [s/Dc, s + V0/Dc, 0], [beta*s, 0, S*(s + wd)]]
    # Exact Dunham root: s_D = -wd / (1 + mu*beta/(S*K))
    s_dunham_exact = -wd_d / (1.0 + mu_d * beta_d / (S_d * K_d))
    # Characteristic polynomial in s for small a = b = eps_ab:
    # (K + a_s*s)*(s + w0)*S*(s + wd) - b*sig*(s/Dc)*S*(s + wd) + mu*beta*s*(s + w0) = 0
    a_s = eps_ab * sig_d / V0_d
    w0 = V0_d / Dc_d
    # Coeffs of s^3, s^2, s^1, s^0:
    c3 = a_s * S_d
    c2 = S_d * (K_d + a_s * (w0 + wd_d) - eps_ab * sig_d / Dc_d) + mu_d * beta_d
    c1 = S_d * (K_d * (w0 + wd_d) + a_s * w0 * wd_d - (eps_ab * sig_d / Dc_d) * wd_d) + mu_d * beta_d * w0
    c0 = S_d * K_d * w0 * wd_d
    roots_d = np.roots([c3, c2, c1, c0])
    # Pick the physical diffusive-aseismic root closest to s_dunham_exact
    s_dunham_num = min(roots_d, key=lambda z: abs(z - s_dunham_exact))
    rel_err_d = abs(s_dunham_num - s_dunham_exact) / abs(s_dunham_exact)
    assert rel_err_d < 1e-12 and float(s_dunham_num.real) < 0.0, f"Dunham 2024 failed: {rel_err_d}"
    checks["dunham2024_aseismic"] = {
        "computed_s": float(s_dunham_num.real), "exact_s": s_dunham_exact, "rel_err": float(rel_err_d),
    }

    # 6. Saez & Lecampion (2024) constant-k 3D circular crack nucleation bound
    kc_sl24, Rc_over_LR, _ = critical_continuum_nucleation(
        R_k=1.0, Pi_diff=0.5, W_leak=0.01, B=B, Pi_d=0.0, Pi_irr=0.0,
        Pi_p=0.0, A_LD=0.0, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0,
        law="aging", geom="3d_radial",
    )
    err_sl24_k = abs(kc_sl24 - (B - 1.0))
    err_sl24_R = abs(Rc_over_LR - GAMMA_3D)
    assert err_sl24_k < 1e-12 and err_sl24_R < 1e-12, f"Saez & Lecampion 2024 failed: {err_sl24_k}, {err_sl24_R}"
    checks["saez_lecampion2024_3d"] = {
        "computed_kc": kc_sl24, "exact_kc": B - 1.0, "abs_err_kc": err_sl24_k,
        "computed_Rc_over_LR": Rc_over_LR, "exact_gamma_3D": GAMMA_3D, "abs_err_Rc": err_sl24_R,
    }

    # Bonus check: Quasi-dynamic radiation damping exact reduction (Rice, Lapusta & Ranjith 2001)
    eta_test = 0.25
    kc_rad, _ = critical_stiffness_modal(
        B=B, Pi_d=0.0, Pi_irr=0.0, W_d=1.0, Pi_p=0.0, A_LD=0.0,
        Xi_ch=0.0, eta_hat=eta_test, a=a, mu0=mu0, law="aging",
    )
    kc_rad_exact = B - 1.0 - eta_test
    err_rad = abs(kc_rad - kc_rad_exact)
    assert err_rad < 1e-12, f"Radiation damping reduction failed: {err_rad}"
    checks["radiation_damping_RLR2001"] = {
        "eta_hat": eta_test, "computed_kc": kc_rad, "exact_kc": kc_rad_exact, "abs_err": err_rad,
    }

    # Eigenvalue crossing check for Aging and Slip laws (including Xi_ch and eta_hat)
    for law in ("aging", "slip"):
        kw_full = dict(
            B=B, Pi_d=0.40, Pi_irr=0.15, W_d=0.50, Pi_p=0.015, A_LD=A_LD,
            Xi_ch=0.12, eta_hat=0.05, a=a, mu0=mu0, law=law,
        )
        kc_f, wf_f = critical_stiffness_modal(**kw_full)
        mr_minus, _ = max_growth_rate(kc_f * 0.99, **kw_full)
        mr_zero, _ = max_growth_rate(kc_f, **kw_full)
        mr_plus, _ = max_growth_rate(kc_f * 1.01, **kw_full)
        assert mr_minus > 0.0 and abs(mr_zero) < 1e-9 and mr_plus < 0.0, (
            f"Eigenvalue crossing failed ({law}): {mr_minus}, {mr_zero}, {mr_plus}"
        )
        checks[f"eigenvalue_crossing_{law}"] = {
            "kc_full": kc_f, "hopf_freq": wf_f,
            "max_Re_below": mr_minus, "max_Re_at_kc": mr_zero, "max_Re_above": mr_plus,
        }

    return checks


# 4. Generate Dense Publication-Ready Theorem 1 Sweep Datasets
def generate_theorem1_sweeps() -> Dict[str, object]:
    """Generate dense sweep arrays and export to results/theory/dispersion_sweeps.npz."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # Baseline canonical rock-mechanics parameters
    B = 1.875      # b/a = 0.015 / 0.008
    a = 0.008
    mu0 = 0.60
    A_LD = 15.0    # alpha_LD = 0.225, b = 0.015 => alpha_LD / b = 15
    kc_ruina = B - 1.0  # 0.875
    Pi_diff_base = 0.05
    W_leak_base = 0.01
    Pi_irr_base = 0.15

    # (a1) Modal K_c^{HM} / K_c^{Ruina} vs (Pi_d, Pi_p) for both Aging & Slip laws
    Pi_d_grid = np.linspace(0.0, 2.0, 41)
    Pi_p_grid = np.linspace(0.0, 0.06, 49)  # r_p in [0, 0.90]
    kc_ratio_Pi_d_Pi_p = {}
    for law in ("aging", "slip"):
        arr = np.zeros((len(Pi_d_grid), len(Pi_p_grid)))
        for i, pd in enumerate(Pi_d_grid):
            for j, pp in enumerate(Pi_p_grid):
                kc, _ = critical_stiffness_modal(
                    B=B, Pi_d=float(pd), Pi_irr=Pi_irr_base, W_d=0.50,
                    Pi_p=float(pp), A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0,
                    a=a, mu0=mu0, law=law,
                )
                arr[i, j] = kc / kc_ruina
        kc_ratio_Pi_d_Pi_p[law] = arr

    # (a2) Modal K_c^{HM} / K_c^{Ruina} vs (Xi_ch, W_d) and vs (eta_hat) for Aging & Slip
    Xi_ch_grid = np.linspace(0.0, 1.0, 41)
    W_d_grid = np.geomspace(1e-2, 1e2, 41)
    kc_ratio_Xi_Wd = {}
    for law in ("aging", "slip"):
        arr = np.zeros((len(Xi_ch_grid), len(W_d_grid)))
        for i, xi in enumerate(Xi_ch_grid):
            for j, wd in enumerate(W_d_grid):
                kc, _ = critical_stiffness_modal(
                    B=B, Pi_d=0.40, Pi_irr=Pi_irr_base, W_d=float(wd),
                    Pi_p=0.01, A_LD=A_LD, Xi_ch=float(xi), eta_hat=0.0,
                    a=a, mu0=mu0, law=law,
                )
                arr[i, j] = kc / kc_ruina
        kc_ratio_Xi_Wd[law] = arr

    eta_hat_grid = np.linspace(0.0, 0.8, 33)
    kc_ratio_eta = {}
    for law in ("aging", "slip"):
        arr = np.zeros(len(eta_hat_grid))
        for i, eh in enumerate(eta_hat_grid):
            kc, _ = critical_stiffness_modal(
                B=B, Pi_d=0.40, Pi_irr=Pi_irr_base, W_d=0.50,
                Pi_p=0.01, A_LD=A_LD, Xi_ch=0.0, eta_hat=float(eh),
                a=a, mu0=mu0, law=law,
            )
            arr[i] = kc / kc_ruina
        kc_ratio_eta[law] = arr

    # (b) Continuum L_c^{HM} / L_R vs R_k in [1, 10^3] across Pi_d in {0, 0.2, 0.5, 1.0, 2.0}
    #     and Pi_p in {0.0, 0.005, 0.02, 0.04} for both 2D planar & 3D radial, and Aging & Slip
    R_k_grid = np.geomspace(1.0, 1000.0, 61)
    Pi_d_levels = np.array([0.0, 0.2, 0.5, 1.0, 2.0])
    Pi_p_levels = np.array([0.0, 0.005, 0.02, 0.04])

    Lc_cont = {}
    kc_cont = {}
    for law in ("aging", "slip"):
        for geom in ("2d_planar", "3d_radial"):
            key = f"{law}_{geom}"
            arr_L = np.zeros((len(Pi_d_levels), len(Pi_p_levels), len(R_k_grid)))
            arr_k = np.zeros_like(arr_L)
            for i, pd in enumerate(Pi_d_levels):
                for j, pp in enumerate(Pi_p_levels):
                    for m, rk in enumerate(R_k_grid):
                        kc, Lc_LR, _ = critical_continuum_nucleation(
                            R_k=float(rk), Pi_diff=Pi_diff_base, W_leak=W_leak_base,
                            B=B, Pi_d=float(pd), Pi_irr=Pi_irr_base if pd > 0 else 0.0,
                            Pi_p=float(pp), A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0,
                            a=a, mu0=mu0, law=law, geom=geom,
                        )
                        arr_k[i, j, m] = kc
                        arr_L[i, j, m] = Lc_LR
            Lc_cont[key] = arr_L
            kc_cont[key] = arr_k

    # (c) asymptotic WKBJ validity envelope: Lambda_WKBJ = kappa_w * ell_diff_inj
    #     Lambda_WKBJ = 2 * sqrt((R_k * Pi_diff * k_hat_c^2) / Pi_p)
    wkbj_Pi_p_grid = np.geomspace(1e-4, 5e-2, 45)
    wkbj_RkPidiff_grid = np.geomspace(1e-3, 1e2, 51)
    wkbj_Lambda_aging = np.zeros((len(wkbj_Pi_p_grid), len(wkbj_RkPidiff_grid)))
    wkbj_Lambda_slip = np.zeros_like(wkbj_Lambda_aging)
    wkbj_kc_aging = np.zeros_like(wkbj_Lambda_aging)
    wkbj_kc_slip = np.zeros_like(wkbj_Lambda_aging)

    for i, pp in enumerate(wkbj_Pi_p_grid):
        for j, rkp in enumerate(wkbj_RkPidiff_grid):
            for law, arr_L, arr_k in [
                ("aging", wkbj_Lambda_aging, wkbj_kc_aging),
                ("slip", wkbj_Lambda_slip, wkbj_kc_slip),
            ]:
                kc, _, _ = critical_continuum_nucleation(
                    R_k=1.0, Pi_diff=float(rkp), W_leak=W_leak_base,
                    B=B, Pi_d=0.40, Pi_irr=Pi_irr_base, Pi_p=float(pp),
                    A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0, a=a, mu0=mu0,
                    law=law, geom="2d_planar",
                )
                arr_k[i, j] = kc
                if math.isfinite(kc) and kc > 0.0:
                    arr_L[i, j] = 2.0 * math.sqrt(rkp * (kc ** 2) / pp)
                else:
                    arr_L[i, j] = np.nan

    # Save dense.npz
    npz_path = RESULTS_DIR / "dispersion_sweeps.npz"
    np.savez_compressed(
        npz_path,
        # Baseline scalars
        B=B, a=a, mu0=mu0, A_LD=A_LD, Pi_diff_base=Pi_diff_base,
        W_leak_base=W_leak_base, Pi_irr_base=Pi_irr_base,
        GAMMA_2D=GAMMA_2D, GAMMA_2D_UR_HALF=GAMMA_2D_UR_HALF, GAMMA_2D_UR_FULL=GAMMA_2D_UR_FULL,
        GAMMA_3D=GAMMA_3D, GAMMA_3D_EIGEN=GAMMA_3D_EIGEN, RADIAL_DRAIN_FACTOR=RADIAL_DRAIN_FACTOR,
        # Sweep (a1)
        Pi_d_grid=Pi_d_grid,
        Pi_p_grid=Pi_p_grid,
        kc_ratio_Pi_d_Pi_p_aging=kc_ratio_Pi_d_Pi_p["aging"],
        kc_ratio_Pi_d_Pi_p_slip=kc_ratio_Pi_d_Pi_p["slip"],
        # Sweep (a2)
        Xi_ch_grid=Xi_ch_grid,
        W_d_grid=W_d_grid,
        kc_ratio_Xi_Wd_aging=kc_ratio_Xi_Wd["aging"],
        kc_ratio_Xi_Wd_slip=kc_ratio_Xi_Wd["slip"],
        eta_hat_grid=eta_hat_grid,
        kc_ratio_eta_aging=kc_ratio_eta["aging"],
        kc_ratio_eta_slip=kc_ratio_eta["slip"],
        # Sweep (b)
        R_k_grid=R_k_grid,
        Pi_d_levels=Pi_d_levels,
        Pi_p_levels=Pi_p_levels,
        Lc_aging_2d=Lc_cont["aging_2d_planar"],
        Lc_aging_3d=Lc_cont["aging_3d_radial"],
        Lc_slip_2d=Lc_cont["slip_2d_planar"],
        Lc_slip_3d=Lc_cont["slip_3d_radial"],
        kc_aging_2d=kc_cont["aging_2d_planar"],
        kc_aging_3d=kc_cont["aging_3d_radial"],
        kc_slip_2d=kc_cont["slip_2d_planar"],
        kc_slip_3d=kc_cont["slip_3d_radial"],
        # Sweep (c)
        wkbj_Pi_p_grid=wkbj_Pi_p_grid,
        wkbj_RkPidiff_grid=wkbj_RkPidiff_grid,
        wkbj_Lambda_aging=wkbj_Lambda_aging,
        wkbj_Lambda_slip=wkbj_Lambda_slip,
        wkbj_kc_aging=wkbj_kc_aging,
        wkbj_kc_slip=wkbj_kc_slip,
    )

    elapsed = time.perf_counter() - t0
    # Compute concise headline numbers for summary
    # At Pi_d = 1.0 (index 3), Pi_p = 0.0 (index 0): L_c^{HM}/L_R collapse from R_k=1 to R_k=1000
    idx_pd10 = 3
    idx_pd05 = 2
    val_pid10_rk1 = float(Lc_cont["aging_2d_planar"][idx_pd10, 0, 0])
    summary = {
        "runtime_seconds": round(elapsed, 3),
        "npz_file": str(npz_path),
        "headline_metrics": {
            "Lc_2d_aging_Pid05_Pip0_Rk1": float(Lc_cont["aging_2d_planar"][idx_pd05, 0, 0]),
            "Lc_2d_aging_Pid05_Pip0_Rk1000": float(Lc_cont["aging_2d_planar"][idx_pd05, 0, -1]),
            "Lc_2d_collapse_factor_Pid05": float(
                Lc_cont["aging_2d_planar"][idx_pd05, 0, 0] / Lc_cont["aging_2d_planar"][idx_pd05, 0, -1]
            ),
            "Lc_2d_aging_Pid10_Pip0_Rk1": val_pid10_rk1 if math.isfinite(val_pid10_rk1) else None,
            "Lc_2d_aging_Pid10_Pip0_Rk1_is_unconditionally_stable": bool(math.isinf(val_pid10_rk1)),
            "Lc_2d_aging_Pid10_Pip0_Rk1000": float(Lc_cont["aging_2d_planar"][idx_pd10, 0, -1]),
            "Lc_3d_aging_Pid05_Pip0_Rk1": float(Lc_cont["aging_3d_radial"][idx_pd05, 0, 0]),
            "Lc_3d_aging_Pid05_Pip0_Rk1000": float(Lc_cont["aging_3d_radial"][idx_pd05, 0, -1]),
            "unconditionally_stable_points": {
                "aging_2d_planar": int(np.sum(np.isinf(Lc_cont["aging_2d_planar"]))),
                "aging_3d_radial": int(np.sum(np.isinf(Lc_cont["aging_3d_radial"]))),
                "slip_2d_planar": int(np.sum(np.isinf(Lc_cont["slip_2d_planar"]))),
                "slip_3d_radial": int(np.sum(np.isinf(Lc_cont["slip_3d_radial"]))),
                "total_points_per_sweep": int(Lc_cont["aging_2d_planar"].size),
            },
            "aging_vs_slip_kc_ratio_Pid04_Pip004": {
                "aging": float(kc_ratio_Pi_d_Pi_p["aging"][8, 32]),
                "slip": float(kc_ratio_Pi_d_Pi_p["slip"][8, 32]),
            },
            "channeling_boost_Xi05_Wd05_aging": float(
                kc_ratio_Xi_Wd["aging"][20, 17] / kc_ratio_Xi_Wd["aging"][0, 17]
            ),
            "wkbj_fraction_valid_gt3_aging": float(
                np.nanmean(wkbj_Lambda_aging > 3.0)
            ),
            "wkbj_fraction_valid_gt10_aging": float(
                np.nanmean(wkbj_Lambda_aging > 10.0)
            ),
        },
    }
    return summary


def main() -> None:
    print("Running Theorem 1 symbolic checks and limiting cases")
    sym_info = derive_symbolic_theorem1()
    print("  [PASS] All symbolic Aging & Slip cubic coefficients, 5 symbolic reductions, and Dynamic Well-Posedness Horizon verified")
    red_checks = verify_six_reductions()
    max_err = max(
        v.get("abs_err", v.get("abs_err_kc", v.get("rel_err", v.get("aging_abs_err", 0.0))))
        for k, v in red_checks.items()
        if not k.startswith("eigenvalue_crossing")
    )
    print(f"  [PASS] All 6 canonical literature reductions + radiation damping verified (max error = {max_err:.3e} < 1e-12)")
    for k, v in red_checks.items():
        print(f"    - {k}: {v}")

    print("\nGenerating Theorem 1 Dense Publication Sweeps")
    sweep_summary = generate_theorem1_sweeps()
    print(f"  [PASS] Sweeps saved in {sweep_summary['runtime_seconds']} s to {sweep_summary['npz_file']}")
    print("  Headline metrics:", json.dumps(_to_jsonable(sweep_summary["headline_metrics"]), indent=2, allow_nan=False))

    out = {
        "symbolic": sym_info,
        "reduction_checks": red_checks,
        "sweeps": sweep_summary,
    }
    out_json = RESULTS_DIR / "dispersion_verification.json"
    save_json(out_json, out)
    print(f"  Saved {out_json}")


if __name__ == "__main__":
    main()

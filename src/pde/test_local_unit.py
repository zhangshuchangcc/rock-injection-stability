"""Numerical checks for axisymmetric elasticity, conservation, and fault slip."""

import math
import time
import numpy as np

from src.pde.theory_reference import (
    FaultPhysicalParams,
    theorem1_critical_wavenumber_and_Lc,
)
from src.pde.biem_fvm_1d import InjectionProtocol, PlanarFaultBIEMFVMSolver
from src.pde.axisym_crack_2d import AxisymmetricCrackBIEMFVMSolver


def main():
    t0_all = time.perf_counter()
    print("[1] Eshelby 3D Circular-Crack Exact Kernel Verification")
    p_base = FaultPhysicalParams(
        G_star=20.0e9, nu=0.25, c_s=3000.0,
        mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
        alpha_LD=0.225, law="aging",
        sigma_n0_eff=20.0e6, p0=10.0e6,
        S=1.0e-10, k0=5.0e-16, eta_f=1.0e-3, t_leak=1.0e6,
        R_k=20.0, delta_k=3.0e-4, eps_dil=1.2e-5, dphi_max=2.0e-4, delta_dil=5.0e-4,
    )
    ax_test = AxisymmetricCrackBIEMFVMSolver(p_base, Nr=160, R_dom=120.0)
    esh_err, c_3D = ax_test.verify_eshelby_kernel(R_crack=30.0)
    print(f"  Eshelby penny-crack stress error (r < 0.8 R): {esh_err:.4e}, exact c_3D = {c_3D:.5f}")
    assert esh_err < 1.5e-2

    print("\n[2] Theorem 1 Exact Periodic-Mode PDE Dispersion Verification (Aging vs Slip)")
    for law in ("aging", "slip"):
        p_disp = FaultPhysicalParams(
            G_star=20.0e9, nu=0.25, c_s=3000.0,
            mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
            alpha_LD=0.225, law=law,
            sigma_n0_eff=20.0e6, p0=10.0e6,
            S=1.0e-10, k0=2.0e-14, eta_f=1.0e-3, t_leak=1.0e4,
            R_k=1.0, delta_k=1.0e-3, eps_dil=1.0e-5, dphi_max=0.0,
        )
        p_disp.tau0 = p_disp.mu0 * p_disp.sigma_n0_eff + p_disp.eta_rad * p_disp.V0
        thm1 = theorem1_critical_wavenumber_and_Lc(p_disp, delta0=0.0, p_dot0=0.0)
        lam_c = thm1["lambda_c"]
        growth_rates = {}
        for tag, fac in [("stable (-3%)", 0.97), ("unstable (+3%)", 1.03)]:
            L_test = fac * lam_c
            solver = PlanarFaultBIEMFVMSolver(
                p_disp, Nx=64, L_dom=L_test, bc_type="periodic", jac_bandwidth=16,
                k0_backslip=10.0 * thm1["K_c_HM"], V_pl=p_disp.V0,
            )
            d_init = 1.0e-4 * p_disp.Dc * np.cos(2.0 * math.pi * solver.x / L_test)
            proto = InjectionProtocol(mode="uniform_ramp", dp_rate=0.0)
            res = solver.run(
                t_end=60.0 * p_disp.t_R, protocol=proto, delta_init=d_init,
                rtol=1e-9, atol=1e-11, save_fields=True, n_snapshots=60,
            )
            f_del = res["fields"]["delta"]
            amp1 = np.array([2.0 * abs(np.fft.rfft(f_del[i])[1]) / solver.Nx for i in range(len(f_del))])
            a_early = float(np.max(amp1[len(amp1) // 4 : len(amp1) // 2]))
            a_late = float(np.max(amp1[3 * len(amp1) // 4 :]))
            growth_rates[tag] = (a_early, a_late, res["max_mass_err"], res["max_momentum_res"])
        print(f"  [{law:5s}] Thm1 lam_c={lam_c:.3f}m: stable(-3%) {growth_rates['stable (-3%)'][0]:.2e}->{growth_rates['stable (-3%)'][1]:.2e}, unstable(+3%) {growth_rates['unstable (+3%)'][0]:.2e}->{growth_rates['unstable (+3%)'][1]:.2e}, mass_err={growth_rates['unstable (+3%)'][2]:.2e}")
        assert growth_rates["stable (-3%)"][1] < growth_rates["stable (-3%)"][0]
        assert growth_rates["unstable (+3%)"][1] > growth_rates["unstable (+3%)"][0]

    print("\n[3] 1D Cyclic Regime IV Permeability-Ratcheting & Shut-in/Flowback Prototype")
    t2 = time.perf_counter()
    p_cyc = FaultPhysicalParams(
        G_star=20.0e9, nu=0.25, c_s=3000.0,
        mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
        alpha_LD=0.225, law="aging",
        sigma_n0_eff=20.0e6, p0=10.0e6, tau0=0.92 * 0.60 * 20.0e6,
        S=1.0e-10, k0=4.0e-14, eta_f=1.0e-3, t_leak=1.0e6,
        R_k=30.0, delta_k=8.0e-4, eps_dil=1.5e-5, dphi_max=2.0e-4, delta_dil=1.0e-3,
    )
    T_cyc = 200.0
    omega = 2.0 * math.pi / T_cyc
    l0 = math.sqrt(2.0 * p_cyc.alpha_h0 / omega)
    print(f"  Cyclic T={T_cyc}s: 2*l_skin(0)={2*l0:.2f} m vs 2*l_skin(sat)={2*l0*math.sqrt(p_cyc.R_k):.2f} m vs L_R={p_cyc.L_R:.2f} m")
    proto_cyc = InjectionProtocol(
        mode="well_pressure", sigma_src=0.25 * p_cyc.L_R,
        dp_mean=3.5e6, dp_amp=3.5e6, omega=omega,
    )
    solver_cyc = PlanarFaultBIEMFVMSolver(p_cyc, Nx=256, L_dom=16.0 * p_cyc.L_R, bc_type="dirichlet", jac_bandwidth=12)
    res_r4 = solver_cyc.run(t_end=20.0 * T_cyc, protocol=proto_cyc, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2, max_step=T_cyc / 16.0)
    p_cyc_rk1 = FaultPhysicalParams(**{**p_cyc.__dict__, "R_k": 1.0})
    solver_rk1 = PlanarFaultBIEMFVMSolver(p_cyc_rk1, Nx=256, L_dom=16.0 * p_cyc_rk1.L_R, bc_type="dirichlet", jac_bandwidth=12)
    res_r2 = solver_rk1.run(t_end=20.0 * T_cyc, protocol=proto_cyc, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2, max_step=T_cyc / 16.0)
    dt2 = time.perf_counter() - t2
    print(f"  Cyclic R_k=30: runaway={res_r4['runaway']} at N={res_r4['t_nuc']/T_cyc:.2f}, peak_V={res_r4['peak_V']:.2e}, L_nuc={res_r4['L_nuc']:.2f}m, mass_err={res_r4['max_mass_err']:.2e}")
    print(f"  Cyclic R_k= 1: runaway={res_r2['runaway']} at N={res_r2['t_nuc']/T_cyc:.2f}, peak_V={res_r2['peak_V']:.2e}, mass_err={res_r2['max_mass_err']:.2e} ({dt2:.2f}s)")

    p_fb = FaultPhysicalParams(
        G_star=20.0e9, nu=0.25, c_s=3000.0,
        mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
        alpha_LD=0.225, law="aging",
        sigma_n0_eff=20.0e6, p0=10.0e6, tau0=0.90 * 0.60 * 20.0e6,
        S=1.0e-10, k0=2.0e-14, eta_f=1.0e-3, t_leak=1.0e6,
        R_k=40.0, delta_k=5.0e-4, eps_dil=1.5e-5, dphi_max=2.0e-4, delta_dil=8.0e-4,
    )
    s_fb = PlanarFaultBIEMFVMSolver(p_fb, Nx=256, L_dom=16.0 * p_fb.L_R, bc_type="dirichlet", jac_bandwidth=12)
    proto_si = InjectionProtocol(mode="shutin_flowback", sigma_src=0.25 * p_fb.L_R, dp_rate=5e4, dp_max=7e6, t_shutin=130.0, flowback_dp=None)
    r_si = s_fb.run(t_end=600.0, protocol=proto_si, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2)
    proto_fb = InjectionProtocol(mode="shutin_flowback", sigma_src=0.25 * p_fb.L_R, dp_rate=5e4, dp_max=7e6, t_shutin=130.0, flowback_dp=1.0e6)
    r_fb = s_fb.run(t_end=600.0, protocol=proto_fb, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2)
    print(f"  Shut-in  (t_si=130s): runaway={r_si['runaway']} at t_nuc={r_si['t_nuc']:.2f}s (POST={r_si['t_nuc']>130}), dp_well_end={r_si['dp_center'][-1]/1e6:.2f} MPa, mass_err={r_si['max_mass_err']:.2e}")
    print(f"  Flowback (t_si=130s): runaway={r_fb['runaway']} at t_nuc={r_fb['t_nuc']:.2f}s (POST={r_fb['t_nuc']>130}), dp_well_end={r_fb['dp_center'][-1]/1e6:.2f} MPa, mass_err={r_fb['max_mass_err']:.2e}")

    print("\n[4] 2D Radial-Axisymmetric Circular-Crack Runaway Test")
    t3 = time.perf_counter()
    p_ax = FaultPhysicalParams(
        G_star=20.0e9, nu=0.25, c_s=3000.0,
        mu0=0.60, a=0.008, b=0.015, Dc=1.0e-4, V0=1.0e-6,
        alpha_LD=0.225, law="aging",
        sigma_n0_eff=20.0e6, p0=10.0e6, tau0=0.90 * 0.60 * 20.0e6,
        S=1.0e-10, k0=5.0e-14, eta_f=1.0e-3, t_leak=1.0e6,
        R_k=20.0, delta_k=5.0e-4, eps_dil=1.0e-5, dphi_max=1.0e-4, delta_dil=5.0e-4,
    )
    ax_solver = AxisymmetricCrackBIEMFVMSolver(p_ax, Nr=96, R_dom=8.0 * p_ax.L_R, stretch=1.2, jac_bandwidth=24)
    proto_ax = InjectionProtocol(mode="well_pressure", sigma_src=0.30 * p_ax.L_R, dp_rate=3.0e4, dp_max=10.0e6)
    res_ax = ax_solver.run(t_end=1000.0, protocol=proto_ax, rtol=1e-8, atol=1e-10, stop_on_runaway=True, V_runaway=1e-2)
    dt3 = time.perf_counter() - t3
    print(f"  2D Radial (Nr=96): runtime={dt3:.2f}s, success={res_ax['success']}, runaway={res_ax['runaway']}, t_nuc={res_ax['t_nuc']:.2f}s, R_nuc={res_ax['R_nuc']:.2f}m, mass_err={res_ax['max_mass_err']:.2e}")
    assert res_ax["success"] and res_ax["max_mass_err"] < 1e-8
    print(f"\nLocal unit checks finished in {time.perf_counter() - t0_all:.2f} s")


if __name__ == "__main__":
    main()

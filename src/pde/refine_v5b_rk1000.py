import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.pde.biem_fvm_1d import FaultPhysicalParams, InjectionProtocol, PlanarFaultBIEMFVMSolver

a, b, mu0, sig0, S = 0.008, 0.015, 0.60, 20.0e6, 1.0e-10
eps_dil = 1.0 * S * sig0 * a / mu0
p = FaultPhysicalParams(
    G_star=20e9,
    nu=0.25,
    c_s=3000,
    mu0=mu0,
    a=a,
    b=b,
    Dc=5e-5,
    V0=1e-6,
    alpha_LD=0.225,
    law="aging",
    sigma_n0_eff=sig0,
    p0=10e6,
    tau0=0.90 * mu0 * sig0,
    S=S,
    k0=2.0e-15,
    eta_f=1e-3,
    t_leak=1e6,
    R_k=1000.0,
    delta_k=3e-4,
    eps_dil=eps_dil,
    dphi_max=2e-4,
    delta_dil=4e-4,
)
t0 = time.perf_counter()
solver = PlanarFaultBIEMFVMSolver(p, Nx=256, L_dom=20.0 * p.L_R, bc_type="dirichlet", jac_bandwidth=12)
proto = InjectionProtocol(mode="well_pressure", sigma_src=0.20 * p.L_R, dp_rate=3.0e4, dp_max=8.0e6)
res = solver.run(t_end=400.0, protocol=proto, rtol=1e-10, atol=1e-12, stop_on_runaway=True, V_runaway=1e-2)
rt = round(time.perf_counter() - t0, 2)
print(
    f"v5b_Rk1000 refined ({rt}s): t_nuc={res['t_nuc']:.4f}, L_nuc={res['L_nuc']:.4f}, "
    f"mass_err={res['max_mass_err']:.3e}, mom_res={res['max_momentum_res']:.3e}"
)

v5_p = str(Path(__file__).resolve().parents[2] / "results" / "pde" / "v5_stress_tests.json")
with open(v5_p, encoding="utf-8") as fh:
    v5 = json.load(fh)
for r in v5["runs"]:
    if r.get("tag") == "v5b_Rk1000":
        r.update(
            {
                "success": int(bool(res["success"])),
                "runaway": int(bool(res["runaway"])),
                "t_nuc": float(res["t_nuc"]),
                "L_nuc": float(res["L_nuc"]),
                "peak_V": float(res["peak_V"]),
                "k_max_ratio": float(res["k_max"][-1] / p.k0),
                "max_mass_err": float(res["max_mass_err"]),
                "max_momentum_res": float(res["max_momentum_res"]),
                "runtime_s": rt,
            }
        )
v5["max_mass_err_all_V5"] = max(float(r["max_mass_err"]) for r in v5["runs"])
v5["max_momentum_res_all_V5"] = max(float(r["max_momentum_res"]) for r in v5["runs"])
with open(v5_p, "w", encoding="utf-8") as fh:
    json.dump(v5, fh, indent=2, allow_nan=False)

sum_p = str(Path(__file__).resolve().parents[2] / "results" / "pde" / "pde_verification_summary.json")
with open(sum_p, encoding="utf-8") as fh:
    sm = json.load(fh)
sm["V5_stress_tests"]["max_mass_err"] = v5["max_mass_err_all_V5"]
sm["V5_stress_tests"]["max_momentum_res"] = v5["max_momentum_res_all_V5"]
sm["global_max_mass_conservation_error"] = max(
    sm["V1_convergence"]["max_mass_err_all_V1"],
    sm["V2_theorem1"]["v2a"]["max_mass_err"],
    sm["V2_theorem1"]["v2b"]["max_mass_err"],
    sm["V3_theorem2_3"]["v3a1_floquet"]["max_mass_err"],
    sm["V3_theorem2_3"]["v3a2_phase"]["max_mass_err"],
    sm["V3_theorem2_3"]["v3b2_spatial_ratcheting"]["max_mass_err"],
    sm["V4_axisym_2d"]["max_mass_err"],
    sm["V5_stress_tests"]["max_mass_err"],
)
with open(sum_p, "w", encoding="utf-8") as fh:
    json.dump(sm, fh, indent=2, allow_nan=False)
print("Updated global_max_mass_conservation_error =", sm["global_max_mass_conservation_error"])

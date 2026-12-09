"""Check the fault theory and recalculate selected statistics from the released case rows."""
from pathlib import Path
import json
import math
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pde.axisym_crack_2d import AxisymmetricCrackBIEMFVMSolver
from src.pde.theory_reference import FaultPhysicalParams
from src.theory.monotonic_dispersion import critical_stiffness_modal


def read_result(relative_path):
    return json.loads((ROOT / "results" / relative_path).read_text(encoding="utf-8"))


def main():
    # Dry steady sliding has the nondimensional threshold B - 1 for both laws.
    for law in ("aging", "slip"):
        stiffness, _ = critical_stiffness_modal(
            B=1.875, Pi_d=0, Pi_irr=0, Pi_p=0, Xi_ch=0, eta_hat=0, law=law
        )
        if not math.isclose(stiffness, 0.875, abs_tol=1e-6):
            raise RuntimeError(f"Dry limit, {law}: {stiffness}")

    solver = AxisymmetricCrackBIEMFVMSolver(FaultPhysicalParams(), Nr=160, R_dom=120.0)
    elastic_error, _ = solver.verify_eshelby_kernel(R_crack=30.0)
    if elastic_error >= 0.015:
        raise RuntimeError(f"Axisymmetric crack elastic error: {elastic_error}")

    cases = read_result("pde/monotonic_dispersion_pde.json")["v2a_runs"]
    errors = [abs(row["K_c_pde"] / row["K_c_thm1"] - 1) * 100 for row in cases]
    if len(cases) != 36 or not math.isclose(statistics.mean(errors), 1.5734664, abs_tol=1e-5):
        raise RuntimeError("Monotonic stiffness discrepancy")

    cyclic = read_result("pde/cyclic_subcritical_cases.json")["part1_24pt_signed_table"]
    counts = {}
    for law in ("aging", "slip"):
        group = [row for row in cyclic if row["law"] == law]
        if len(group) != 12:
            raise RuntimeError(f"Unexpected cyclic case count for {law}")
        counts[law] = sum(row["PiA_pde_r3"] < 0.9 * row["PiA_thm2"] for row in group)
    if counts != {"aging": 0, "slip": 7}:
        raise RuntimeError(f"Unexpected cyclic thresholds: {counts}")

    experiment = read_result("experiments/b4_results.json")
    snapshots = experiment["forecast_cutoff_sensitivity"]
    lengths = [row["analytical_replay_diffusivity"]["L_coupled_HM_mm"] for row in snapshots[:4]]
    if lengths != [63.9, 69.3, 75.1, 81.7]:
        raise RuntimeError(f"Unexpected replay results: {lengths}")
    print(f"Dry stiffness 0.875 for both laws; circular-crack kernel error {100*elastic_error:.3f}%.")
    print(f"{len(cases)} monotonic comparisons: mean absolute discrepancy {statistics.mean(errors):.4f}%.")
    print("Cyclic thresholds >10% below linear estimates: Aging 0/12, Slip 7/12.")
    print(f"Exp. II retrospective analytical half-lengths (mm): {lengths}.")


if __name__ == "__main__":
    main()

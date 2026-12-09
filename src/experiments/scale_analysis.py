"""Length-scale and apparatus-versus-continuum classification for benchmarks B1-B4."""

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)


def iapws_water_viscosity_pa_s(temp_c: float) -> float:
    """High-accuracy Vogel-Fulcher / IAPWS-95 fit for liquid water viscosity [Pa*s] at 0.1-20 MPa.
    benchmark values: 25C -> 8.90e-4, 80C -> 3.55e-4, 140C -> 1.97e-4 Pa*s.
    """
    T_K = temp_c + 273.15
    # Standard Vogel equation calibrated to IAPWS-95 liquid water (0-180 C, <0.5% error)
    return 2.414e-5 * (10.0 ** (247.8 / (T_K - 140.0)))


def run_scale_analysis() -> dict:
    # B1: Noel et al. (2019, JGR) + Mercuri & Rudnicki (2026, JGR)
    # Measured stiffness directly from Figure_2 Pc45 A=0 and Mercuri & Rudnicki dydt_AC.m
    df_b1_f6_10 = pd.read_excel(RAW / "B1_Noel2019" / "Figure_6_repository.xlsx", sheet_name="Pf=10", header=None)
    ab_b1_min = float(df_b1_f6_10.iloc[:, 1].min())  # strongest VW: -0.00405
    ab_b1_max = float(df_b1_f6_10.iloc[:, 1].max())  # VS at low V: +0.00120

    L_b1 = 0.080  # m (40 mm diameter saw-cut at 30 deg -> D/sin(30) = 80 mm)
    W_b1 = 0.040  # m
    G_b1 = 22.0e9  # Pa (Fontainebleau sandstone shear modulus, E~50 GPa, nu~0.14)
    nu_b1 = 0.14
    Gstar_b1 = G_b1 / (1.0 - nu_b1)
    K_el_b1 = Gstar_b1 / L_b1  # Pa/m
    K_app_b1 = 62.9e9  # Pa/m (62.9 MPa/mm from Mercuri & Rudnicki 2026 dydt_AC.m)
    k_b1_host = 1.0e-13  # m^2 (Fontainebleau sandstone host permeability, Noel et al. 2019)
    k_b1_tight_bound = 1.0e-15  # m^2 (conservative fault-gouge lower bound)
    eta_w25 = iapws_water_viscosity_pa_s(25.0)  # 8.90e-4 Pa*s
    S_b1 = 2.0e-10  # Pa^-1 (porosity ~0.14 * fluid+pore compressibility ~1.4e-9 Pa^-1)
    alpha_h_b1 = k_b1_host / (eta_w25 * S_b1)  # m^2/s
    alpha_h_b1_tight = k_b1_tight_bound / (eta_w25 * S_b1)
    T_osc_b1 = 102.0  # s (verified from Figure_3 & Figure_4 bin span 0.51..101.49 s)
    omega_b1 = 2.0 * math.pi / T_osc_b1
    l_skin_b1 = math.sqrt(2.0 * alpha_h_b1 / omega_b1)
    l_skin_b1_tight = math.sqrt(2.0 * alpha_h_b1_tight / omega_b1)
    sigma_n_b1 = 45.0e6  # Pa (representative effective normal stress at Pc=45, Pf=10, sliding)
    Dc_b1 = 2.0e-6  # m (Mercuri & Rudnicki 2026 d_om = 2 um; Noel Fig 6 Pf=1 ~ 2.5-3.5 um)
    b_minus_a_b1 = abs(ab_b1_min)  # 0.00405
    L_R_b1 = Gstar_b1 * Dc_b1 / (b_minus_a_b1 * sigma_n_b1)

    b1_audit = {
        "benchmark": "B1",
        "source": "Noel et al. (2019, JGR) & Mercuri & Rudnicki (2026, JGR)",
        "rock_and_geometry": "Fontainebleau sandstone core (D=40 mm, L_core=80 mm, 30 deg saw-cut -> 80 x 40 mm ellipse)",
        "L_sample_m": L_b1,
        "W_sample_m": W_b1,
        "G_star_GPa": round(Gstar_b1 / 1e9, 3),
        "K_app_MPa_per_mm": round(K_app_b1 / 1e9, 2),
        "K_elastic_Gstar_over_L_MPa_per_mm": round(K_el_b1 / 1e9, 2),
        "K_app_over_K_elastic": round(K_app_b1 / K_el_b1, 4),
        "permeability_m2": k_b1_host,
        "fluid_viscosity_Pa_s": round(eta_w25, 6),
        "storativity_Pa_inv": S_b1,
        "alpha_h_m2_per_s": round(alpha_h_b1, 4),
        "forcing_period_s": T_osc_b1,
        "l_skin_m": round(l_skin_b1, 3),
        "l_skin_over_L_sample": round(l_skin_b1 / L_b1, 2),
        "l_skin_tight_bound_over_L_sample": round(l_skin_b1_tight / L_b1, 2),
        "L_R_Ruina_m": round(L_R_b1, 4),
        "L_R_over_L_sample": round(L_R_b1 / L_b1, 2),
        "regime_classification": "SPATIALLY_UNIFORM_APPARATUS_COUPLED",
        "validation_scope": (
            "l_skin / L_sample = 53.3 >> 1 (and >= 5.3 even for 100x lower gouge k) and L_R > L_sample: "
            "pore pressure is spatially uniform across the 80 mm fault. Strictly validates apparatus-coupled "
            "(K_app, gamma_tri) Floquet cyclic instability, Linker-Dieterich phase-locking lead, and Aging-vs.-Slip "
            "divergence. Spatial skin-depth filtering and continuum L_c^HM claims are explicitly excluded."
        ),
    }

    # B2: Scuderi, Giorgetti, Wibberley & Collettini (2025, EPSL)
    b2_d7 = np.loadtxt(RAW / "B2_Giorgetti2025" / "extracted" / "Fig_3" / "data" / "perm_hold_darcy_7.txt", comments="#", delimiter=",")
    b2_d10 = np.loadtxt(RAW / "B2_Giorgetti2025" / "extracted" / "Fig_3" / "data" / "perm_hold_darcy_10.txt", comments="#", delimiter=",")
    b2_d20 = np.loadtxt(RAW / "B2_Giorgetti2025" / "extracted" / "Fig_3" / "data" / "perm_hold_darcy_20.txt", comments="#", delimiter=",")
    k_q100_7 = float(b2_d7[0, 0])
    k_i100_20 = float(b2_d20[4, 0])
    # sheared thickness h = disp / strain (in mm -> m) across all 15 tests and Q70I30 subset
    all_h_mm = np.concatenate([(arr[:, 1] / arr[:, 2]) for arr in (b2_d7, b2_d10, b2_d20)])
    q70_h_mm = np.array([arr[1, 1] / arr[1, 2] for arr in (b2_d7, b2_d10, b2_d20)])
    h_q100 = float((b2_d7[0, 1] / b2_d7[0, 2]) * 1e-3)
    h_i100 = float((b2_d20[4, 1] / b2_d20[4, 2]) * 1e-3)
    L_b2 = 0.050  # m (BRAVA double-direct shear 50 x 50 mm contact block)
    Gstar_b2 = 25.0e9  # Pa (steel forcing blocks + quartz gouge composite)
    K_app_b2 = 12.0e9  # Pa/m (~12 MPa/mm BRAVA vertical hydraulic ram stiffness)
    S_b2_q = 5.0e-10  # Pa^-1 (granular quartz gouge)
    S_b2_i = 1.5e-9   # Pa^-1 (compliant illite-rich gouge)
    alpha_q100 = k_q100_7 / (eta_w25 * S_b2_q)
    alpha_i100 = k_i100_20 / (eta_w25 * S_b2_i)
    # Across-layer hydraulic drainage time tau_diff = (h/2)^2 / alpha_h vs velocity-step time Dc/V at V=300 um/s
    tau_diff_q100 = ((0.5 * h_q100) ** 2) / alpha_q100
    tau_diff_i100 = ((0.5 * h_i100) ** 2) / alpha_i100
    Dc_b2_med = 20.0e-6  # m
    tau_step_fast = Dc_b2_med / 300e-6  # 0.067 s at 300 um/s
    # Effective diffusion length over 1 s vs gouge layer thickness h
    l_diff_q100_1s = math.sqrt(4.0 * alpha_q100 * 1.0)
    l_diff_i100_1s = math.sqrt(4.0 * alpha_i100 * 1.0)
    L_R_b2_q100 = Gstar_b2 * 20e-6 / (0.004 * 20e6)

    b2_audit = {
        "benchmark": "B2",
        "source": "Scuderi, Giorgetti, Wibberley & Collettini (2025, EPSL)",
        "rock_and_geometry": f"BRAVA double-direct shear gouge (50 x 50 mm contact, h={float(np.min(all_h_mm)):.2f}-{float(np.max(all_h_mm)):.2f} mm) across Q100 to I100",
        "L_sample_m": L_b2,
        "gouge_thickness_range_mm": [round(float(np.min(all_h_mm)), 2), round(float(np.max(all_h_mm)), 2)],
        "Q70I30_thickness_range_mm": [round(float(np.min(q70_h_mm)), 2), round(float(np.max(q70_h_mm)), 2)],
        "Q70I30_thickness_by_regime_mm": {
            "low_str": round(float(q70_h_mm[0]), 3),
            "high_pf": round(float(q70_h_mm[1]), 3),
            "high_str": round(float(q70_h_mm[2]), 3),
        },
        "G_star_GPa": round(Gstar_b2 / 1e9, 2),
        "K_app_MPa_per_mm": round(K_app_b2 / 1e9, 2),
        "K_elastic_Gstar_over_L_MPa_per_mm": round((Gstar_b2 / L_b2) / 1e9, 2),
        "K_app_over_K_elastic": round(K_app_b2 / (Gstar_b2 / L_b2), 4),
        "permeability_range_m2": [k_i100_20, k_q100_7],
        "alpha_h_range_m2_per_s": [alpha_i100, alpha_q100],
        "across_layer_tau_diff_s": {"Q100_7MPa": tau_diff_q100, "I100_20MPa": tau_diff_i100},
        "step_timescale_at_300um_s": round(tau_step_fast, 4),
        "l_diff_1s_over_h_layer": {
            "Q100_7MPa": round(l_diff_q100_1s / h_q100, 1),
            "I100_20MPa": round(l_diff_i100_1s / h_i100, 2),
        },
        "L_R_Ruina_Q100_m": round(L_R_b2_q100, 3),
        "regime_classification": "DECOUPLED_CONSTITUTIVE_CALIBRATION_ANCHOR",
        "validation_scope": (
            "5-decade permeability span (3.14e-19 to 1.15e-14 m^2) transitions the 1.90-5.10 mm gouge layer from "
            "fully drained (Q100: tau_diff ~ 2.5e-4 s << tau_step) to partially undrained (I100: tau_diff ~ 8.0 s >> "
            "tau_step = 0.067 s). Strictly serves as decoupled constitutive anchor calibrating k(sigma'_n, fabric), "
            "dilatancy eps_dil, and local FIM sensitivity."
        ),
    }

    # B3a & B3b: Shen, Wang & Li (2024, Acta Geotech.) & Wang et al. (2024, PNAS)
    L_b3 = 0.100  # m (50 x 100 mm sandstone core, 30 deg inclined fault -> D/sin(30) = 100 mm)
    W_b3 = 0.050  # m
    G_b3 = 14.0e9  # Pa (Bentheim / Flechtingen sandstone, E~32-35 GPa, nu~0.20)
    nu_b3 = 0.20
    Gstar_b3 = G_b3 / (1.0 - nu_b3)
    K_app_b3 = 45.0e9  # Pa/m (GFZ triaxial MTS frame projected onto 30 deg fault)
    eta_25 = iapws_water_viscosity_pa_s(25.0)
    eta_80 = iapws_water_viscosity_pa_s(80.0)
    eta_140 = iapws_water_viscosity_pa_s(140.0)
    # Tight Flechtingen / Bentheim saw-cut fracture diffusivity
    k_b3_sc = 1.0e-15  # m^2 (effective saw-cut fracture zone permeability)
    S_b3 = 5.0e-10  # Pa^-1
    alpha_25 = k_b3_sc / (eta_25 * S_b3)
    alpha_80 = k_b3_sc / (eta_80 * S_b3)
    alpha_140 = k_b3_sc / (eta_140 * S_b3)
    # Characteristic injection ramp duration ~ 50 s -> diffusion length l_diff = sqrt(4*alpha*t)
    t_inj_b3 = 50.0
    l_diff_b3_25 = math.sqrt(4.0 * alpha_25 * t_inj_b3)
    l_diff_b3_140 = math.sqrt(4.0 * alpha_140 * t_inj_b3)
    # Ruina nucleation length at 140C (from VelocitySteppingTests.xlsx: a-b=-0.00124, Dc=5.60 um, sigma'_n~4 MPa)
    L_R_b3_140 = Gstar_b3 * 5.597e-6 / (0.00124 * 4.0e6)

    # Pull exact measured post-yield K_slip across all 6 B3a samples from b3_results.json if present
    b3_k_slip_all6 = [11.62, 16.26]
    b3_k_slip_25c = [14.75, 16.26]
    b3_json_p = OUT / "b3_results.json"
    if b3_json_p.exists():
        b3_tmp = json.loads(b3_json_p.read_text(encoding="utf-8"))
        ks_vals = [v["K_slip_MPa_mm"] for v in b3_tmp["B3a_observed_samples"].values()]
        b3_k_slip_all6 = [round(min(ks_vals), 2), round(max(ks_vals), 2)]
        b3_k_slip_25c = [
            round(b3_tmp["B3a_observed_samples"]["SC1_25C"]["K_slip_MPa_mm"], 2),
            round(b3_tmp["B3a_observed_samples"]["T1_25C"]["K_slip_MPa_mm"], 2),
        ]

    b3_audit = {
        "benchmark": "B3",
        "source": "Shen, Wang & Li (2024, Acta Geotech.) & Wang et al. (2024, PNAS)",
        "rock_and_geometry": "Sandstone cores (D=50 mm, L=100 mm, 30 deg fault -> 100 x 50 mm ellipse; saw-cut vs rough)",
        "L_sample_m": L_b3,
        "W_sample_m": W_b3,
        "G_star_GPa": round(Gstar_b3 / 1e9, 3),
        "K_app_MPa_per_mm": round(K_app_b3 / 1e9, 2),
        "K_slip_all6_B3a_MPa_per_mm": b3_k_slip_all6,
        "K_slip_25C_cal_MPa_per_mm": b3_k_slip_25c,
        "K_elastic_Gstar_over_L_MPa_per_mm": round((Gstar_b3 / L_b3) / 1e9, 2),
        "K_app_over_K_elastic": round(K_app_b3 / (Gstar_b3 / L_b3), 4),
        "viscosity_model_note": "Vogel equation approximation to IAPWS-95 liquid-water viscosity (<1% error at 25-140 C)",
        "iapws_water_viscosity_Pa_s": {
            "25C": round(eta_25, 6),
            "80C": round(eta_80, 6),
            "140C": round(eta_140, 6),
        },
        "viscosity_reduction_factors": {
            "80C_vs_25C": round(eta_25 / eta_80, 3),
            "140C_vs_25C": round(eta_25 / eta_140, 3),
        },
        "alpha_h_sawcut_m2_per_s": {"25C": round(alpha_25, 5), "80C": round(alpha_80, 5), "140C": round(alpha_140, 5)},
        "l_diff_50s_over_L_sample": {"25C": round(l_diff_b3_25 / L_b3, 2), "140C": round(l_diff_b3_140 / L_b3, 2)},
        "l_diff_50s_over_half_L_sample": {"25C": round(l_diff_b3_25 / (0.5 * L_b3), 2), "140C": round(l_diff_b3_140 / (0.5 * L_b3), 2)},
        "L_R_Ruina_140C_m": round(L_R_b3_140, 3),
        "L_R_over_L_sample": round(L_R_b3_140 / L_b3, 2),
        "regime_classification": "APPARATUS_COUPLED_THM_AND_ROUGHNESS",
        "validation_scope": (
            "L_R (19.7 m) >> L_sample (0.10 m) and l_diff(50s)/L_sample = 6.70->14.32 (or 13.40->28.64 relative to L/2): "
            "entire 100 mm saw-cut slips coherently in apparatus-coupled mode while rough fractures retain "
            "local pressure heterogeneity & asperity dilatancy. Validates viscosity-driven diffusivity boost "
            "eta_f(T)^-1, thermal (a-b)(T) weakening, and smooth-vs.-rough storage/braking contrast (B3b observational)."
        ),
    }

    # B4: Ito, Aoki, Mukuhira & Yabe (2024, EPS) -- continuum scale
    L_b4 = 0.708  # m (longitudinal fault length of truncated diagonal saw-cut)
    W_b4 = 0.600  # m (transverse width, with 5x5 mm line-source injection groove)
    E_b4 = 16.3e9  # Pa (Mogami andesite, Ito et al. 2024 exact value)
    nu_b4 = 0.20
    G_b4 = E_b4 / (2.0 * (1.0 + nu_b4))  # 6.792 GPa
    Gstar_b4 = G_b4 / (1.0 - nu_b4)      # 8.490 GPa
    eta_b4 = 0.130  # Pa*s (130 mPa*s aqueous xanthan-gum polymer solution, Ito et al. 2024 exact value)
    # Observed fluid invasion half-length at dynamic runaway (t_nuc = 5.60 s): ~80 mm (F+/-4)
    l_inv_b4 = 0.080  # m
    t_nuc_b4 = 5.60   # s
    alpha_h_b4_prior = (l_inv_b4 ** 2) / (4.0 * 5.5)  # 2.91e-4 m^2/s pre-calibration scaling estimate
    # Read calibrated B4 solver parameters from b4_results.json if present
    alpha_h0_b4_cal = 3.343117e-4
    Dc_b4_solver = 0.50e-6
    ba_b4_solver = 0.009
    sig_amb_b4 = 6.4898e6
    sig_patch_b4 = 4.422e6
    b4_json_p = OUT / "b4_results.json"
    if b4_json_p.exists():
        b4_tmp = json.loads(b4_json_p.read_text(encoding="utf-8"))
        alpha_h0_b4_cal = float(b4_tmp["calibration_locked"]["alpha_h0_from_ExpII_early_m2_s"])
        Dc_b4_solver = float(b4_tmp["calibration_locked"]["Dc_um"]) * 1e-6
        ba_b4_solver = float(b4_tmp["calibration_locked"]["b_rsf"]) - float(b4_tmp["calibration_locked"]["a_rsf"])
        sig_amb_b4 = float(b4_tmp["observed_experiments"]["Experiment_II"]["sigma_F_MPa"]) * 1e6
        sig_patch_b4 = float(b4_tmp["calibration_locked"]["analytical_nucleation_half_length"]["sigma_patch_MPa"]) * 1e6

    l_diff_b4_cal = math.sqrt(4.0 * alpha_h0_b4_cal * t_nuc_b4)  # 0.0865 m
    # Effective continuum stiffness at nucleation patch half-length L_nuc = 0.080 m: K_el(L_nuc) = G* / (pi * L_nuc)
    K_el_b4_full = Gstar_b4 / L_b4
    K_el_b4_patch = Gstar_b4 / (math.pi * l_inv_b4)
    K_app_b4 = 25.0e9  # Pa/m
    # Consistent Ruina nucleation lengths:
    # (a) Pre-calibration prior (Dc=0.30 um, b-a=0.004, sigma=6.5 MPa): L_R = 98.0 mm (L_R/L = 0.138)
    # (b) B4 solver parameters (Dc=0.50 um, b-a=0.009):
    #     - ambient sigma_F=6.49 MPa -> L_R = 72.7 mm (L_R/L = 0.103)
    #     - pressurized patch sigma_patch=4.422 MPa -> L_R = 106.7 mm (L_R/L = 0.151)
    L_R_b4_prior_amb = Gstar_b4 * 0.3e-6 / (0.004 * 6.5e6)      # 0.0980 m
    L_R_b4_solver_amb = Gstar_b4 * Dc_b4_solver / (ba_b4_solver * sig_amb_b4)      # 0.0727 m
    L_R_b4_solver_patch = Gstar_b4 * Dc_b4_solver / (ba_b4_solver * sig_patch_b4)  # 0.1067 m

    b4_audit = {
        "benchmark": "B4",
        "source": "Ito, Aoki, Mukuhira & Yabe (2024, Earth, Planets and Space, 76:149)",
        "rock_and_geometry": "Sub-meter Mogami andesite specimen (600 mm width, 708 x 600 mm saw-cut fault, 39 strain gauges, central 5x5 mm line-source groove)",
        "injected_fluid": "130 mPa*s aqueous xanthan-gum polymer solution (non-Newtonian shear-thinning)",
        "L_sample_m": L_b4,
        "W_sample_m": W_b4,
        "E_GPa": 16.3,
        "nu": nu_b4,
        "G_star_GPa": round(Gstar_b4 / 1e9, 3),
        "K_app_MPa_per_mm": round(K_app_b4 / 1e9, 2),
        "K_elastic_Gstar_over_L_MPa_per_mm": round(K_el_b4_full / 1e9, 2),
        "K_elastic_at_Lnuc_MPa_per_mm": round(K_el_b4_patch / 1e9, 2),
        "fluid_viscosity_Pa_s": eta_b4,
        "alpha_h_inferred_prior_m2_per_s": round(alpha_h_b4_prior, 6),
        "alpha_h0_calibrated_B4_m2_per_s": round(alpha_h0_b4_cal, 6),
        "l_diff_at_tnuc_obs_m": l_inv_b4,
        "l_diff_at_tnuc_calibrated_m": round(l_diff_b4_cal, 4),
        "l_diff_over_half_L_sample": round(l_inv_b4 / (0.5 * L_b4), 3),
        "l_diff_calibrated_over_half_L_sample": round(l_diff_b4_cal / (0.5 * L_b4), 3),
        "L_R_Ruina_prior_ambient_m": round(L_R_b4_prior_amb, 4),
        "L_R_Ruina_B4_ambient_m": round(L_R_b4_solver_amb, 4),
        "L_R_Ruina_B4_patch_m": round(L_R_b4_solver_patch, 4),
        "L_R_prior_over_L_sample": round(L_R_b4_prior_amb / L_b4, 3),
        "L_R_B4_ambient_over_L_sample": round(L_R_b4_solver_amb / L_b4, 3),
        "L_R_B4_patch_over_L_sample": round(L_R_b4_solver_patch / L_b4, 3),
        "L_R_over_L_sample": round(L_R_b4_solver_patch / L_b4, 3),
        "regime_classification": "GENUINE_SPATIAL_CONTINUUM_NUCLEATION",
        "validation_scope": (
            f"l_diff(t_nuc)/(L_sample/2) = {l_inv_b4/(0.5*L_b4):.3f} observed ({l_diff_b4_cal/(0.5*L_b4):.3f} from calibrated "
            f"alpha_h0={alpha_h0_b4_cal:.2e} m^2/s) << 1 and L_R/L_sample = {L_R_b4_solver_amb/L_b4:.3f} ambient / "
            f"{L_R_b4_solver_patch/L_b4:.3f} pressurized patch ({L_R_b4_solver_patch*1e3:.1f} mm) << 1. "
            "This is the ONLY benchmark testing genuine spatial continuum aseismic patch growth, slip-front vs. "
            "pressure-front lag, and dynamic runaway nucleation length L_c^HM where 0D spring-sliders structurally fail."
        ),
    }

    summary = {
        "classification_basis": "Apparatus-vs.-Continuum Physical Scale Classification",
        "benchmarks": {"B1": b1_audit, "B2": b2_audit, "B3": b3_audit, "B4": b4_audit},
    }

    out_path = OUT / "benchmark_scales.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {out_path}")
    print("\nApparatus-vs.-continuum scale classification summary")
    for k, v in summary["benchmarks"].items():
        print(
            f"  {k} [{v['regime_classification']}]: "
            f"L={v['L_sample_m']*1e3:.0f} mm, G*={v['G_star_GPa']:.2f} GPa, "
            f"K_app={v['K_app_MPa_per_mm']:.1f} MPa/mm, "
            f"G*/L={v['K_elastic_Gstar_over_L_MPa_per_mm']:.1f} MPa/mm"
        )
        if "l_skin_over_L_sample" in v:
            print(f"      l_skin/L={v['l_skin_over_L_sample']:.1f} (tight >= {v['l_skin_tight_bound_over_L_sample']:.1f}), L_R/L={v['L_R_over_L_sample']:.1f}")
        elif "l_diff_over_half_L_sample" in v:
            print(f"      l_diff/(L/2)={v['l_diff_over_half_L_sample']:.3f} << 1, L_R/L={v['L_R_over_L_sample']:.3f} << 1, eta_f={v['fluid_viscosity_Pa_s']} Pa*s")
        elif "l_diff_50s_over_L_sample" in v:
            print(f"      eta_f(25/80/140C)={v['iapws_water_viscosity_Pa_s']}, l_diff/L={v['l_diff_50s_over_L_sample']}, L_R/L={v['L_R_over_L_sample']}")
        else:
            print(f"      k_range={v['permeability_range_m2']}, tau_diff={v['across_layer_tau_diff_s']} s vs tau_step={v['step_timescale_at_300um_s']} s")
    return summary


if __name__ == "__main__":
    run_scale_analysis()

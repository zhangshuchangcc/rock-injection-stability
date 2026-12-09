#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 4: stability regime maps, PDE verification, and shut-in mitigation."""
from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

from _common_style import (
    RESULTS_DIR,
    TEAL,
    TEAL_LIGHT,
    BLUE,
    BLUE_LIGHT,
    AMBER,
    AMBER_LIGHT,
    CRIMSON,
    CRIMSON_LIGHT,
    INK,
    DARK_GRAY,
    MID_GRAY,
    LIGHT_GRAY,
    apply_plot_style,
    figure_size_mm,
    add_panel_tag,
    save_figure,
)


def main() -> None:
    apply_plot_style()

    tm = np.load(RESULTS_DIR / "theory" / "regime_phase_maps.npz")
    v1 = json.loads((RESULTS_DIR / "pde" / "v1_convergence.json").read_text(encoding="utf-8"))
    v2 = json.loads((RESULTS_DIR / "pde" / "monotonic_dispersion_pde.json").read_text(encoding="utf-8"))
    v3 = json.loads((RESULTS_DIR / "pde" / "cyclic_floquet_pde.json").read_text(encoding="utf-8"))
    v4 = json.loads((RESULTS_DIR / "pde" / "v4_axisym_2d_pde.json").read_text(encoding="utf-8"))
    v5 = json.loads((RESULTS_DIR / "pde" / "v5_stress_tests.json").read_text(encoding="utf-8"))
    stress = json.loads((RESULTS_DIR / "diagnostics" / "limit_check_results.json").read_text(encoding="utf-8"))
    flag_npz = np.load(RESULTS_DIR / "pde" / "flagship_spatiotemporal_fields.npz")
    v5c_traj = np.load(RESULTS_DIR / "pde" / "v5c_mitigation_trajectories.npz")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.09, hspace=0.11)

    # Panel (a): Monotonic 4-Regime Phase Diagram (Pi_p, Pi_diff) + V2b + V2a inset
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    pp_grid = tm["mono_Pi_p_grid"]
    pp_crit = float(tm["mono_Pi_p_crit_aging"])  # 0.06667

    b_I_II = tm["mono_Pid115_aging_bound_I_II"]
    b_II_IV = tm["mono_Pid115_aging_bound_II_IV"]
    b_IV_III = tm["mono_Pid115_aging_bound_IV_III"]
    b_IV_III_slip = tm["mono_Pid115_slip_bound_IV_III"]

    y_lo, y_hi = 1.5e-4, 1.0e2
    valid_ag = pp_grid < pp_crit - 1e-4
    pp_v = pp_grid[valid_ag]

    b1 = np.where(np.isfinite(b_I_II[valid_ag]), b_I_II[valid_ag], y_lo)
    b2 = np.where(np.isfinite(b_II_IV[valid_ag]), b_II_IV[valid_ag], y_lo)
    b3 = np.where(np.isfinite(b_IV_III[valid_ag]), b_IV_III[valid_ag], y_lo)

    ax.fill_between(pp_v, y_lo, np.minimum(b1, b2), color=BLUE_LIGHT, alpha=0.55, lw=0, zorder=0)
    ax.fill_between(pp_v, np.minimum(b1, b2), b2, color=TEAL_LIGHT, alpha=0.72, lw=0, zorder=0)
    ax.fill_between(pp_v, b2, np.maximum(b2, b3), color=AMBER_LIGHT, alpha=0.65, lw=0, zorder=0)
    ax.fill_between(pp_v, np.maximum(b2, b3), y_hi, color=CRIMSON_LIGHT, alpha=0.52, lw=0, zorder=0)
    ax.axvspan(pp_crit, 1.4e-1, color=CRIMSON_LIGHT, alpha=0.58, lw=0, zorder=0)

    m_b2 = np.isfinite(b_II_IV) & valid_ag
    m_b3 = np.isfinite(b_IV_III) & valid_ag
    m_sl = np.isfinite(b_IV_III_slip)
    ax.plot(pp_grid[m_b2], b_II_IV[m_b2], color=TEAL, lw=1.45, zorder=3)
    ax.plot(pp_grid[m_b3], b_IV_III[m_b3], color=CRIMSON, lw=1.55, zorder=3)
    ax.plot(pp_grid[m_sl], b_IV_III_slip[m_sl], color=DARK_GRAY, ls="--", lw=1.0, zorder=3)
    ax.axvline(pp_crit, color=CRIMSON, ls=":", lw=1.1, zorder=3)

    # zero-fudge dimensionless PDE coordinates straight from FaultPhysicalParams.dimensionless_groups():
    #   (1) V2a exact dispersion PDE points (r_p in {0.15, 0.30}, A_LD=25 => Pi_p={0.006, 0.012}; R_k*Pi_diff={0.05, 0.75})
    v2a_seen = set()
    v2a_x_i, v2a_y_i, v2a_x_iv, v2a_y_iv = [], [], [], []
    for row in v2["v2a_runs"]:
        rp_v = float(row["r_p"])
        if row["law"] == "aging" and rp_v > 0.0:
            key = (rp_v, float(row["R_k"]))
            if key in v2a_seen:
                continue
            v2a_seen.add(key)
            pi_p_ex = rp_v / 25.0
            pi_d_ex = float(row["R_k"]) * float(row["Pi_diff_eff"])
            if float(row["R_k"]) <= 1.0:
                v2a_x_i.append(pi_p_ex)
                v2a_y_i.append(pi_d_ex)
            else:
                v2a_x_iv.append(pi_p_ex)
                v2a_y_iv.append(pi_d_ex)

    #   (2) V2b exact domain-mean flux coordinates (k0=5e-15 => Pi_diff_0=0.256; Pi_p = Q_inj*Dc/(S*L_dom*sig0*V0))
    L_dom_v2b = 20.0 * (20e9 * 5e-5 / (0.007 * 20e6))  # 142.857 m
    pi_diff0_v2b = 0.256
    v2b_low_p = (1.2e-4 / (1e-10 * L_dom_v2b)) * 5e-5 / (20e6 * 1e-6)    # 0.02100 (Regime IV transition)
    v2b_med_p = (3.5e-4 / (1e-10 * L_dom_v2b)) * 5e-5 / (20e6 * 1e-6)    # 0.06125 (Regime III runaway)

    #   (3) pressure-ramp runaway PDE runs: V5b Rk=1000 (Pi_p=0.075, Pi_diff0=0.1024) & Flagship III (0.100, 0.256)
    ramp_r3_x = [v2b_med_p, 0.075, 0.100]
    ramp_r3_y = [pi_diff0_v2b, 0.1024, 0.256]

    ax.scatter(v2a_x_i, v2a_y_i, s=28, marker="s", facecolor=TEAL, edgecolor="#FFFFFF", lw=0.6, zorder=6)
    ax.scatter(v2a_x_iv + [v2b_low_p], v2a_y_iv + [pi_diff0_v2b], s=28, marker="o", facecolor=AMBER, edgecolor="#FFFFFF", lw=0.6, zorder=6)
    ax.scatter(ramp_r3_x, ramp_r3_y, s=30, marker="^", facecolor=CRIMSON, edgecolor="#FFFFFF", lw=0.55, zorder=6)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0e-4, 1.4e-1)
    ax.set_ylim(y_lo, y_hi)
    ax.set_yticks([1e-3, 1e-1, 1e1])
    ax.set_xlabel(r"Dimensionless pressurization rate, $\Pi_p$")
    ax.set_ylabel(r"Hydraulic diffusivity number, $\Pi_{\mathrm{diff}}$")

    # Unobstructed regime labels
    ax.text(1.4e-4, 48.0, "III: Immediate\nrunaway", fontsize=7.2, color=CRIMSON, ha="left", va="top", fontweight="bold")
    ax.text(1.4e-4, 0.72, "IV: Delayed\nchanneling", fontsize=7.2, color=AMBER, ha="left", va="center", fontweight="bold")
    ax.text(3.8e-2, 1.6e-3, "I: Stable\ncreep", fontsize=7.0, color=BLUE, ha="center", va="center", fontweight="bold")
    ax.text(5.8e-2, 34.0, r"$r_p=1$", fontsize=7.3, color=CRIMSON, ha="right", va="center", rotation=90)

    # V2a Exact Dispersion Accuracy Inset placed inside empty Regime I (y_frac in [0.22, 0.47], green line at 0.50)
    ax_in_a = ax.inset_axes([0.19, 0.21, 0.39, 0.26])
    ax_in_a.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_in_a.spines[sp].set_visible(False)

    v2a_runs = v2["v2a_runs"]
    ag_th = np.array([r["K_c_thm1"] / 1e9 for r in v2a_runs if r["law"] == "aging"])
    ag_pd = np.array([r["K_c_pde"] / 1e9 for r in v2a_runs if r["law"] == "aging"])
    sl_th = np.array([r["K_c_thm1"] / 1e9 for r in v2a_runs if r["law"] == "slip"])
    sl_pd = np.array([r["K_c_pde"] / 1e9 for r in v2a_runs if r["law"] == "slip"])

    ax_in_a.plot([0.35, 2.35], [0.35, 2.35], color=MID_GRAY, ls="--", lw=0.85, zorder=1)
    ax_in_a.scatter(ag_th, ag_pd, s=11, color=TEAL, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_in_a.scatter(sl_th, sl_pd, s=11, marker="D", color=BLUE, edgecolor="#FFFFFF", lw=0.35, zorder=4)
    ax_in_a.set_xlim(0.35, 2.40)
    ax_in_a.set_ylim(0.35, 2.70)
    ax_in_a.set_xticks([0.5, 1.5])
    ax_in_a.set_yticks([0.5, 1.5])
    ax_in_a.tick_params(labelsize=6.5, length=1.8, pad=1.2)
    # Avoid stacked sub+super on same letter so PyMuPDF extracts crisp single bbox
    ax_in_a.set_xlabel(r"$K_c$ Thm1 (GPa/m)", fontsize=7.2, labelpad=1.0)
    ax_in_a.set_ylabel(r"$K_c$ PDE", fontsize=7.2, labelpad=1.0)
    ax_in_a.text(0.40, 2.64, "V2a: 36/36 < 5%\nmean 1.57%", fontsize=6.1, color=INK, ha="left", va="top", linespacing=1.05)

    # Panel (b): Cyclic 4-Regime Phase Diagram (Omega_h, Pi_A) + iso-N_crit + V3a-2 PDE
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    oh = tm["cyc_Omega_h_grid"]
    cb1 = tm["cyc_Oh_aging_bound_I_II"]
    cb2 = tm["cyc_Oh_aging_bound_II_IV"]
    cb3 = tm["cyc_Oh_aging_bound_IV_III"]
    pi_0d = float(tm["cyc_Oh_aging_PiA_0d_baseline"])  # 0.0036
    iso_N = tm["cyc_Oh_aging_iso_N_curves"]
    iso_targets = tm["cyc_Oh_aging_iso_N_targets"]     # [5, 10, 25, 50, 100]

    ya_lo, ya_hi = 1.0e-3, 1.15
    ax.fill_between(oh, ya_lo, cb1, color=BLUE_LIGHT, alpha=0.55, lw=0, zorder=0)
    ax.fill_between(oh, cb1, cb2, color=TEAL_LIGHT, alpha=0.72, lw=0, zorder=0)
    ax.fill_between(oh, cb2, cb3, color=AMBER_LIGHT, alpha=0.62, lw=0, zorder=0)
    ax.fill_between(oh, cb3, ya_hi, color=CRIMSON_LIGHT, alpha=0.52, lw=0, zorder=0)

    ax.plot([oh[0], oh[-1]], [pi_0d, pi_0d], color=DARK_GRAY, ls=":", lw=1.0, zorder=3)
    ax.plot(oh, cb2, color=TEAL, lw=1.50, zorder=4)
    ax.plot(oh, cb3, color=CRIMSON, lw=1.55, zorder=4)

    for k_idx, n_val in enumerate(iso_targets):
        curve = iso_N[k_idx]
        m = np.isfinite(curve) & (curve > cb2 * 1.01) & (curve < cb3 * 0.99)
        ax.plot(oh[m], curve[m], color=AMBER, ls="--", lw=0.82, alpha=0.88, zorder=3)

    # Overlay V3a-2 localized cyclic PDE markers (R_k = 30 runs)
    v3a2_rk30 = [r for r in v3["v3a2_runs"] if abs(r["R_k"] - 30.0) < 1e-6]
    reg_styles = {
        "II":  ("s", TEAL,    "PDE II"),
        "IV":  ("o", AMBER,   "PDE IV"),
        "III": ("^", CRIMSON, "PDE III"),
    }
    for reg_key, (mk, col, lbl) in reg_styles.items():
        xs = [r["Omega_h"] for r in v3a2_rk30 if r["regime"] == reg_key]
        ys = [r["Pi_A"] for r in v3a2_rk30 if r["regime"] == reg_key]
        if xs:
            ax.scatter(xs, ys, s=25, marker=mk, facecolor=col, edgecolor="#FFFFFF", lw=0.55, zorder=6, label=lbl)

    ax.set_xscale("log")
    ax.set_yscale("log")
    # Clean right-margin direct end-of-line label gutter (Oh > 1000) for Nature-style zero-collision contour labeling
    ax.set_xlim(5.0e-2, 5.5e3)
    ax.set_xticks([1e-1, 1e0, 1e1, 1e2, 1e3])
    ax.set_ylim(ya_lo, ya_hi)
    ax.set_xlabel(r"Harmonic drainage number, $\Omega_h = \omega L_R^2 / (2\alpha_{h0})$")
    ax.set_ylabel(r"Wellhead forcing amplitude, $\Pi_A = \Delta p_{\mathrm{well}} / \sigma'_{n0}$")

    # Direct right-gutter contour & zone labels at Oh >= 1150
    x_gut = 1180.0
    ax.text(x_gut, float(iso_N[0, -1]) * 1.02, "N=5", fontsize=6.4, color=AMBER, ha="left", va="center")
    ax.text(x_gut, float(iso_N[1, -1]) * 0.96, "N=10", fontsize=6.4, color=AMBER, ha="left", va="center")
    ax.text(x_gut, float(iso_N[2, -1]) * 0.98, "N=25", fontsize=6.4, color=AMBER, ha="left", va="center")
    ax.text(x_gut, float(iso_N[3, -1]) * 0.90, "N=50", fontsize=6.4, color=AMBER, ha="left", va="center")

    ax.text(0.08, 1.75e-3, "I: Stable creep", fontsize=7.2, color=BLUE, ha="left", va="center", fontweight="bold")
    ax.text(x_gut, 7.6e-3, "II: 0D\nfalse-alarm", fontsize=6.2, color=TEAL, ha="left", va="center", fontweight="bold", linespacing=1.18)
    ax.text(x_gut, 0.26, "IV: const-k\nfalse-safety", fontsize=6.2, color=AMBER, ha="left", va="center", fontweight="bold", linespacing=1.18)
    ax.text(0.08, 0.56, "III: Cycle-1\nrunaway", fontsize=7.2, color=CRIMSON, ha="left", va="center", fontweight="bold")

    ax.legend(
        loc="upper center", ncol=3, frameon=False, fontsize=6.6,
        handletextpad=0.18, columnspacing=0.45, borderpad=0.05,
        bbox_to_anchor=(0.64, 1.03),
    )

    # Panel (c): V4 2D Radial-Axisymmetric Circular Crack + V1 Mesh Convergence Inset
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    v4_runs = v4["runs"]
    groups = [
        ("Dunham", [r for r in v4_runs if r["kind"] == "dunham"], MID_GRAY, "o"),
        ("Saez", [r for r in v4_runs if r["tag"].startswith("sl24_constk")], CRIMSON, "^"),
        ("FullHM", [r for r in v4_runs if r["tag"].startswith("sl24_fullHM")], TEAL, "s"),
        ("CycI_II", [r for r in v4_runs if r["kind"] == "cyclic_3d" and r.get("regime_3d") in ("I", "II")], BLUE, "D"),
        ("CycIV_III", [r for r in v4_runs if r["kind"] == "cyclic_3d" and r.get("regime_3d") in ("IV", "III")], AMBER, "^"),
    ]

    ax.axhspan(1.0e-2, 5.5e-2, color=CRIMSON_LIGHT, alpha=0.50, lw=0, zorder=0)
    ax.axhline(1.0e-2, color=CRIMSON, ls="--", lw=1.0, zorder=2)

    x_pos = np.arange(len(groups))
    for i_g, (_, subset, col, mk) in enumerate(groups):
        if i_g % 2 == 1:
            ax.axvspan(i_g - 0.36, i_g + 0.36, color="#F1F5F9", alpha=0.75, lw=0, zorder=0)
        vals = [float(r["peak_V_3d"]) for r in subset]
        offsets = np.linspace(-0.20, 0.20, len(vals)) if len(vals) > 1 else np.array([0.0])
        for ox, vpk in zip(offsets, vals):
            ax.scatter([i_g + ox], [vpk], s=42, marker=mk, facecolor=col, edgecolor="#FFFFFF", lw=0.65, zorder=5)

    ax.set_yscale("log")
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(2.0e-9, 5.5e-2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        ["Constant\nfriction", "Constant\npermeability", "Full HM\narrest", "3D Cyc.\nI & II", "3D Cyc.\nIV & III"],
        fontsize=7.2,
    )
    ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2])
    ax.set_ylabel(r"2D circular-crack peak rate, $V_{\mathrm{pk}}$ (m/s)")

    ax.text(-0.42, 1.65e-2, "Dynamic runaway", fontsize=6.8, color=CRIMSON, ha="left", va="bottom")
    ax.text(3.98, 2.0e-5, "Eshelby err 0.47%", fontsize=6.7, color=DARK_GRAY, ha="center", va="top")
    ax.text(3.98, 2.2e-6, r"Mean $R_{3\mathrm{D}}/R_{2\mathrm{D}}=2.91$", fontsize=7.3, color=DARK_GRAY, ha="center", va="top")

    # V1 3-Level Mesh Convergence Inset shifted right/up strictly clear of left & bottom main spines
    ax_in_c = ax.inset_axes([0.21, 0.20, 0.35, 0.27])
    ax_in_c.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_in_c.spines[sp].set_visible(False)

    cm = v1["convergence_metrics"]
    nx_pts = np.array([256.0, 512.0])
    err_mono = np.array([cm["mono_tnuc_err_256_vs_1024_pct"], cm["mono_tnuc_err_512_vs_1024_pct"]])
    err_cyc = np.array([cm["cycR4_Ncrit_err_256_vs_1024_pct"], cm["cycR4_Ncrit_err_512_vs_1024_pct"]])

    nx_ref = np.array([225.0, 600.0])
    y_ref2 = 0.0155 * (256.0 / nx_ref) ** 2
    ax_in_c.loglog(nx_ref, y_ref2, color=LIGHT_GRAY, ls=":", lw=0.95, zorder=1)
    ax_in_c.loglog(nx_pts, err_mono, color=TEAL, marker="o", ms=3.6, lw=1.3, zorder=3)
    ax_in_c.loglog(nx_pts, err_cyc, color=AMBER, marker="s", ms=3.3, lw=1.3, ls="--", zorder=3)

    ax_in_c.set_xlim(210.0, 650.0)
    ax_in_c.set_ylim(1.0e-3, 4.5e-2)
    ax_in_c.xaxis.set_minor_locator(NullLocator())
    ax_in_c.yaxis.set_minor_locator(NullLocator())
    ax_in_c.set_xticks([256, 512])
    ax_in_c.set_xticklabels(["256", "512"], fontsize=6.5)
    ax_in_c.set_yticks([2e-3, 1e-2])
    ax_in_c.set_yticklabels(["0.002", "0.01"], fontsize=6.4)
    ax_in_c.tick_params(length=1.8, pad=1.2)
    ax_in_c.set_xlabel(r"V1 $N_x$ (vs 1024)", fontsize=7.2, labelpad=1.0)
    ax_in_c.set_ylabel("Err (%)", fontsize=7.0, labelpad=1.0)
    ax_in_c.text(465.0, 0.018, r"$O(\Delta x^2)$", fontsize=7.3, color=MID_GRAY, ha="center", va="bottom")

    # Panel (d): V5c Post-Shut-In Flowback Mitigation + Duty-Cycle Inset
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    t_v5 = flag_npz["v5c_shutin_postrunaway__t"]
    V_v5 = flag_npz["v5c_shutin_postrunaway__V"]
    p_v5 = flag_npz["v5c_shutin_postrunaway__p"]
    p0_v5 = float(p_v5[0, -1])
    c_idx = p_v5.shape[1] // 2
    Vmax_v5 = np.max(V_v5, axis=1)
    dp_well_v5 = (p_v5[:, c_idx] - p0_v5) / 1.0e6

    v5_by = {r["tag"]: r for r in v5["runs"]}
    t_si = float(v5_by["v5c_shutin_postrunaway"]["t_shutin"])          # 21.5 s
    t_nuc_si = float(v5_by["v5c_shutin_postrunaway"]["t_nuc"])         # 105.79 s
    t_nuc_cont = float(v5_by["v5c_continuous_ref"]["t_nuc"])           # 25.84 s
    t_nuc_weak = float(v5_by["v5c_flowback_weak_runaway"]["t_nuc"])    # 68.03 s
    vpk_strong = float(v5_by["v5c_flowback_strong_arrest"]["peak_V"])  # 3.43e-4 m/s

    ax.axvline(t_si, color=DARK_GRAY, ls="--", lw=1.05, zorder=2)
    ax.semilogy(t_v5, Vmax_v5, color=CRIMSON, lw=1.65, zorder=4)

    # Integrated PDE trajectories from v5c_mitigation_trajectories.npz
    st_t, st_v = v5c_traj["strong_t"], v5c_traj["strong_Vmax"]
    m_st = (st_t >= t_si) & (st_t <= 112.0)
    ax.semilogy(st_t[m_st], st_v[m_st], color=TEAL, ls="-.", lw=1.45, zorder=5)
    ax.scatter([t_si], [vpk_strong], s=30, marker="s", facecolor=TEAL, edgecolor="#FFFFFF", lw=0.5, zorder=6)

    ct_t, ct_v = v5c_traj["cont_t"], v5c_traj["cont_Vmax"]
    m_ct = ct_t >= t_si
    ax.semilogy(ct_t[m_ct], ct_v[m_ct], color=DARK_GRAY, ls=":", lw=1.25, zorder=4)

    ax.scatter([t_nuc_cont], [1.0e-2], s=32, marker="^", facecolor=DARK_GRAY, edgecolor="#FFFFFF", lw=0.5, zorder=6)
    ax.scatter([t_nuc_weak], [1.0e-2], s=34, marker="D", facecolor=AMBER, edgecolor="#FFFFFF", lw=0.5, zorder=6)
    ax.scatter([t_nuc_si], [1.0e-1], s=36, marker="o", facecolor=CRIMSON, edgecolor="#FFFFFF", lw=0.5, zorder=6)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(BLUE)
    ax_r.tick_params(axis="y", colors=BLUE, labelsize=7.2)
    ax_r.set_ylabel(r"Wellhead $\Delta p_{\mathrm{well}}$ (MPa)", color=BLUE)
    ax_r.plot(t_v5, dp_well_v5, color=BLUE, ls="--", lw=1.25, zorder=3)
    # Keep decaying dp_well below inset and tick '0' clear of curves
    ax_r.set_ylim(-0.65, 11.2)
    ax_r.set_yticks([0, 2, 4, 6, 8, 10])

    ax.set_xlim(-5.0, 118.0)
    ax.set_ylim(1.5e-8, 6.5e-1)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    ax.set_xlabel(r"Elapsed time, $t$ (s)")
    ax.set_ylabel(r"Peak fault slip rate, $V_{\max}$ (m/s)")

    ax.text(t_si - 2.0, 3.2e-1, r"$t_{\mathrm{si}}$", fontsize=7.3, color=DARK_GRAY, ha="right", va="top")
    ax.text(t_nuc_cont + 2.5, 2.0e-2, "Cont.\n25.8 s", fontsize=6.5, color=DARK_GRAY, ha="left", va="bottom")
    ax.text(t_nuc_weak, 3.8e-2, "-5% Q0\n+45.0 s", fontsize=6.5, color=AMBER, ha="center", va="bottom")
    ax.text(t_nuc_si - 2.5, 2.0e-1, "0% (+84.3 s)", fontsize=6.6, color=CRIMSON, ha="right", va="bottom")
    ax.text(46.0, 1.0e-7, "-30% Q0 arrested", fontsize=6.6, color=TEAL, ha="center", va="bottom")

    # Duty-cycle inset positioned above the V_max(t) curve
    ax_in_d = ax.inset_axes([0.52, 0.49, 0.36, 0.19])
    ax_in_d.set_facecolor("#FFFFFF")
    for sp in ("top", "right"):
        ax_in_d.spines[sp].set_visible(False)

    t3_cases = stress["test3_intermittent_duty_cycle_UHS_CAES"]["cases"]
    t3_by = {c["tag"]: c for c in t3_cases}
    c_tags = [
        ("100%", "crit_continuous_100pct_Rk30", AMBER),
        ("50%",  "crit_intermittent_50pct_1pause_Rk30", AMBER),
        ("33%",  "crit_intermittent_33pct_2pause_Rk30", CRIMSON),
        ("Ctrl", "crit_continuous_100pct_Rk1_ctrl", TEAL),
    ]
    bx = np.arange(len(c_tags))
    k_vals = [float(t3_by[t]["final_k_max_ratio"]) for _, t, _ in c_tags]
    b_cols = [c for _, _, c in c_tags]
    ax_in_d.bar(bx, k_vals, width=0.54, color=b_cols, edgecolor=INK, linewidth=0.5, zorder=3)
    ax_in_d.set_ylim(0.0, 35.0)
    ax_in_d.set_xticks(bx)
    ax_in_d.set_xticklabels([lbl for lbl, _, _ in c_tags], fontsize=6.0)
    ax_in_d.set_yticks([10, 20, 30])
    ax_in_d.tick_params(labelsize=6.0, length=1.6, pad=1.2)
    ax_in_d.set_ylabel(r"$k_{\max}/k_0$", fontsize=7.2, labelpad=1.0)
    ax_in_d.text(3.0, 22.0, "T3\nduty", fontsize=6.2, color=INK, ha="center", va="center", linespacing=1.12)
    for i_b, kv in enumerate(k_vals):
        ax_in_d.text(i_b, kv + 1.4, f"{kv:.1f}", fontsize=5.8, color=INK, ha="center", va="bottom")

    save_figure(fig, "fig4_theorem3_phase_diagrams_pde")


if __name__ == "__main__":
    main()

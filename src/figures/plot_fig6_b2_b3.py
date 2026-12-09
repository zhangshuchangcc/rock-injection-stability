#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 7 (B2/B3): gouge permeability, Fisher identifiability, thermal slip, and roughness braking."""
from __future__ import annotations

import json
import math
import numpy as np
import matplotlib.pyplot as plt

from _common_style import (
    RESULTS_DIR,
    TEAL,
    BLUE,
    AMBER,
    CRIMSON,
    INK,
    DARK_GRAY,
    MID_GRAY,
    LIGHT_GRAY,
    PALE_GRAY,
    apply_plot_style,
    figure_size_mm,
    add_panel_tag,
    save_figure,
)


def _vogel_water_viscosity(temp_c: np.ndarray) -> np.ndarray:
    """Liquid-water dynamic viscosity (Pa s) from the Vogel correlation used in benchmark B3."""
    T_K = temp_c + 273.15
    return 2.414e-5 * (10.0 ** (247.8 / (T_K - 140.0)))


def main() -> None:
    apply_plot_style()

    b2_j = json.loads((RESULTS_DIR / "experiments" / "b2_results.json").read_text(encoding="utf-8"))
    b3_j = json.loads((RESULTS_DIR / "experiments" / "b3_results.json").read_text(encoding="utf-8"))
    b3_npz = np.load(RESULTS_DIR / "experiments" / "b3_arrays.npz")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.09, hspace=0.11)

    # Panel (a): B2 5-decade permeability vs quartz-illite fabric & stress
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    cal_p = b2_j["blind_validation"]["calibrated_params"]
    lk_q = cal_p["log10_k_quartz_7MPa"]
    lk_c = cal_p["log10_k_shale_7MPa"]
    f_p = cal_p["f_percolation_phyllo"]
    sig_k = cal_p["sigma_k_compaction_MPa"]

    f_dense = np.linspace(0.0, 0.68, 120)
    shale_dense = (f_dense / 0.68) * 100.0
    mix = (1.0 - np.exp(-f_dense / f_p)) / (1.0 - np.exp(-0.68 / f_p))

    regimes = [
        ("low_str",  7.0,  TEAL,  "-",  r"$\sigma'_n = 7$ MPa"),
        ("high_pf",  10.0, BLUE,  "--", r"$\sigma'_n = 10$ MPa"),
        ("high_str", 20.0, AMBER, "-.", r"$\sigma'_n = 20$ MPa"),
    ]
    for reg, sig_v, col, ls, lbl in regimes:
        lk_curve = lk_q + (lk_c - lk_q) * mix - (sig_v - 7.0) / (sig_k * math.log(10.0))
        ax.plot(shale_dense, lk_curve, color=col, ls=ls, lw=1.45, label=lbl, zorder=2)

        recs = [r for r in b2_j["all_15_experiments"] if r["regime"] == reg]
        x_cal = [r["shale_pct"] for r in recs if r["is_calibration"]]
        y_cal = [r["log10_k"] for r in recs if r["is_calibration"]]
        x_bl = [r["shale_pct"] for r in recs if not r["is_calibration"]]
        y_bl = [r["log10_k"] for r in recs if not r["is_calibration"]]
        ax.scatter(x_cal, y_cal, s=26, color=col, marker="o", edgecolor="#FFFFFF", lw=0.5, zorder=5)
        ax.scatter(x_bl, y_bl, s=34, facecolor="#FFFFFF", edgecolor=col, marker="D", lw=1.25, zorder=6)

    ax.scatter([], [], s=24, color=DARK_GRAY, marker="o", label=r"Cal. ($R^2 = 0.991$)")
    ax.scatter([], [], s=28, facecolor="#FFFFFF", edgecolor=DARK_GRAY, marker="D", lw=1.2,
               label="Blind (Q50/Q30)")

    ax.text(
        -2.0, -18.42,
        r"$\sigma_k = 10.44$ MPa",
        fontsize=7.2, color=DARK_GRAY, ha="left", va="bottom",
    )
    ax.text(
        -2.0, -18.96,
        "Blind RMSE 0.45 (+0.43)",
        fontsize=6.8, color=DARK_GRAY, ha="left", va="bottom",
    )
    ax.set_xlim(-5.0, 105.0)
    ax.set_ylim(-19.10, -13.40)
    ax.set_xticks([0, 30, 50, 70, 100])
    ax.set_xticklabels(["Q100", "Q70\nI30", "Q50\nI50", "Q30\nI70", "I100"])
    ax.set_xlabel("Quartz–illite gouge fabric (wt%)")
    ax.set_ylabel(r"Permeability, $\log_{10}(k\ [\mathrm{m}^2])$")
    ax.legend(
        loc="upper right", frameon=False, fontsize=7.2,
        handlelength=1.40, handletextpad=0.30, labelspacing=0.18,
    )

    # Panel (b): B2 FIM Identifiability Check (Eigenvalues + Split Corr Inset)
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    fim = b2_j["fim_identifiability"]
    ev_fr = np.sort(np.array(fim["friction_only_with_transient_Dc"]["eigenvalues"]))[::-1]
    ev_cp = np.sort(np.array(fim["coupled_b2_friction_dilation_perm_inversion"]["eigenvalues"]))[::-1]
    ev_st = np.sort(np.array(fim["friction_only_steady_rank_deficient"]["eigenvalues"]))[::-1]
    modes = np.arange(1, 6)

    # Steady friction is rank-4 deficient (mode 5 = 0, omitted on log scale)
    ax.semilogy(modes[:4], ev_st[:4] / ev_st[0], color=LIGHT_GRAY, ls=":", lw=1.2, marker="^", ms=3.8,
                label="Steady friction (rank 4)")
    ax.semilogy(modes, ev_fr / ev_fr[0], color=DARK_GRAY, ls="--", lw=1.45, marker="s", ms=4.0,
                markerfacecolor="#FFFFFF", markeredgewidth=1.15,
                label=r"Friction-only ($\kappa=478.5$)")
    ax.semilogy(modes, ev_cp / ev_cp[0], color=TEAL, ls="-", lw=1.75, marker="o", ms=4.4,
                label=r"Coupled B2 ($\kappa=33.0$)")

    # Place 14.5x better annotation in wide-open middle space below Coupled B2
    ax.text(4.52, 0.0085, "14.5x better", fontsize=6.9, color=TEAL, ha="center", va="center")
    ax.annotate(
        "", xy=(4.98, float(ev_cp[-1] / ev_cp[0]) * 0.85), xytext=(4.62, 0.012),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
    )

    ax.set_xlim(0.75, 5.35)
    ax.set_ylim(1.2e-4, 2.8)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("FIM eigenmode index")
    ax.set_ylabel(r"Normalized eigenvalue, $\lambda_i / \lambda_1$")
    ax.legend(
        loc="upper right", frameon=False, fontsize=7.0,
        handlelength=1.40, handletextpad=0.30, labelspacing=0.18,
    )

    # Compact split-triangle correlation inset positioned strictly clear of dotted line
    ax_in = ax.inset_axes([0.08, 0.07, 0.36, 0.36])
    c_fr = np.array(fim["friction_only_with_transient_Dc"]["corr_matrix"])
    c_cp = np.array(fim["coupled_b2_friction_dilation_perm_inversion"]["corr_matrix"])
    c_split = np.eye(5)
    for r_i in range(5):
        for c_i in range(5):
            if r_i < c_i:
                c_split[r_i, c_i] = c_fr[r_i, c_i]
            elif r_i > c_i:
                c_split[r_i, c_i] = c_cp[r_i, c_i]

    ax_in.imshow(c_split, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="equal")
    p_lbls = ["eps", "Rk", "sk", "Dc", "b-a"]
    ax_in.set_xticks(range(5))
    ax_in.set_yticks(range(5))
    ax_in.set_xticklabels(p_lbls, fontsize=5.8)
    ax_in.set_yticklabels(p_lbls, fontsize=5.8)
    ax_in.tick_params(length=0, pad=1.2)
    ax_in.text(1, 0, ".80", ha="center", va="center", fontsize=5.4, color="#FFFFFF", fontweight="bold")
    ax_in.text(0, 1, ".18", ha="center", va="center", fontsize=5.4, color=INK, fontweight="bold")
    ax_in.set_title("U:fric / L:B2", fontsize=5.8, pad=2.0, color=DARK_GRAY)
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_color(MID_GRAY)

    # Panel (c): B3a Calibration (25 C) vs Blind Predictions (80 & 140 C)
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    prop_rows = b3_j["B3a_thermal_blind_models"]["Proposed_THM_Coupled_IAPWS_RSFT"]["per_sample"]
    sc_rows = [r for r in prop_rows if r["fracture_type"] == "SawCut"]
    rt_rows = [r for r in prop_rows if r["fracture_type"] == "RoughTensile"]
    temps = np.array([r["temp_C"] for r in sc_rows], dtype=float)
    sc_obs = np.array([r["V_max_obs_um_s"] for r in sc_rows], dtype=float)
    sc_prd = np.array([r["V_max_pred_um_s"] for r in sc_rows], dtype=float)
    rt_obs = np.array([r["V_max_obs_um_s"] for r in rt_rows], dtype=float)
    rt_prd = np.array([r["V_max_pred_um_s"] for r in rt_rows], dtype=float)
    cal_idx = [i for i, r in enumerate(sc_rows) if not r["is_blind_test"]]
    blind_idx = [i for i, r in enumerate(sc_rows) if r["is_blind_test"]]

    # Limit blind-zone shading vertically below the top legend strip
    ax.fill_between([45.0, 152.0], 0.0, 0.275, color="#F8FAFC", lw=0, zorder=0)
    ax.plot([45.0, 45.0], [0.045, 0.275], color=PALE_GRAY, ls=":", lw=0.9, zorder=1)

    l1, = ax.plot(temps, sc_obs, color=DARK_GRAY, ls="-", lw=1.25, marker="o", ms=4.5,
                  zorder=4, label="Saw-cut obs.")
    l2, = ax.plot(temps, sc_prd, color=DARK_GRAY, ls="--", lw=1.20, marker="o", ms=4.2,
                  markevery=blind_idx, markerfacecolor="#FFFFFF", markeredgewidth=1.15,
                  zorder=4, label="Saw-cut blind")
    l3, = ax.plot(temps, rt_obs, color=TEAL, ls="-", lw=1.55, marker="s", ms=4.4,
                  zorder=4, label="Rough obs.")
    l4, = ax.plot(temps, rt_prd, color=TEAL, ls="--", lw=1.40, marker="s", ms=4.1,
                  markevery=blind_idx, markerfacecolor="#FFFFFF", markeredgewidth=1.15,
                  zorder=4, label="Rough blind")
    # Separate calibration symbol strictly for 25 C fitted points (never labeled blind)
    ax.plot(temps[cal_idx], rt_prd[cal_idx], color=TEAL, ls="none", marker="^", ms=5.0,
            markerfacecolor="#FFFFFF", markeredgewidth=1.20, zorder=5)
    ax.plot(temps[cal_idx], sc_prd[cal_idx], color=DARK_GRAY, ls="none", marker="^", ms=4.8,
            markerfacecolor="#FFFFFF", markeredgewidth=1.20, zorder=6)
    l_cal, = ax.plot([], [], color=DARK_GRAY, ls="none", marker="^", ms=4.8,
                     markerfacecolor="#FFFFFF", markeredgewidth=1.20, label="25 °C calibration")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AMBER)
    ax_r.tick_params(axis="y", colors=AMBER, labelsize=7.3)
    ax_r.set_ylabel(r"$(a-b)\times 10^3$ & Vogel $\eta_f/\eta_{25}$", color=AMBER)

    pc8 = b3_j["velocity_stepping_RSF_locked"]["Pc8"]
    ab_vals = np.array([pc8["25"]["a_minus_b"], pc8["80"]["a_minus_b"], pc8["140"]["a_minus_b"]]) * 1e3
    ab_errs = np.array([pc8["25"]["a_minus_b_err"], pc8["80"]["a_minus_b_err"], pc8["140"]["a_minus_b_err"]]) * 1e3
    l5 = ax_r.errorbar(temps, ab_vals, yerr=ab_errs, color=CRIMSON, ls="-.", lw=1.2,
                       marker="D", ms=3.8, capsize=2.2, label="(a-b)x1e3 (Pc=8)")
    t_dense = np.linspace(25.0, 140.0, 80)
    eta_ratio = _vogel_water_viscosity(t_dense) / _vogel_water_viscosity(np.array([25.0]))[0]
    l6, = ax_r.plot(t_dense, eta_ratio, color=AMBER, ls=":", lw=1.50, label="Vogel viscosity")
    ax_r.axhline(0.0, color=PALE_GRAY, ls=":", lw=0.75)

    # Clean bottom-right annotation right of T=45 C and below all curves
    ax.text(98.0, 0.015, "Vogel scaling: 4.57x (-78.1%)",
            fontsize=6.3, color=AMBER, ha="center", va="bottom")

    ax.set_xlim(14.0, 152.0)
    # Give generous top headroom so all curves stay below 0.275 and 4-row legend sits at top
    ax.set_ylim(0.0, 0.415)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xticks([25, 80, 140])
    ax_r.set_ylim(-1.90, 2.55)
    ax_r.set_yticks([-1.5, -0.5, 0.5, 1.5])
    ax.set_xlabel(r"Temperature, $T$ ($^\circ\mathrm{C}$)")
    ax.set_ylabel(r"Peak slip velocity, $V_{\max}$ ($\mu\mathrm{m/s}$)")
    ax.legend(
        handles=[l1, l3, l5, l6, l_cal, l2, l4],
        loc="upper center", ncol=2, frameon=False, fontsize=6.3,
        handlelength=1.25, handletextpad=0.28, columnspacing=0.55, labelspacing=0.14,
    )

    # Panel (d): B3b (Wang 2024, PNAS) Smooth vs Rough velocity braking and injected volume per unit slip
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    for key, col, ls, lw, lbl in [
        ("Smooth",  DARK_GRAY, "-",  1.45, "Smooth"),
        ("Rough_1", TEAL,  "-",  1.65, "Rough #1"),
        ("Rough_2", BLUE,  "--", 1.35, "Rough #2"),
    ]:
        t_v = b3_npz[f"b3b_{key}_t"] / 60.0
        v_v = np.clip(b3_npz[f"b3b_{key}_vel"], 0.0, None)
        ax.plot(t_v, v_v, color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AMBER)
    ax_r.tick_params(axis="y", colors=AMBER, labelsize=7.3)
    ax_r.set_ylabel(r"Cumulative slip, $\delta$ (mm)", color=AMBER)

    l_s1, = ax_r.plot(b3_npz["b3b_Smooth_t"] / 60.0, b3_npz["b3b_Smooth_slip"],
                      color=AMBER, ls=":", lw=1.15, alpha=0.85, label="Smooth slip")
    l_s2, = ax_r.plot(b3_npz["b3b_Rough_1_t"] / 60.0, b3_npz["b3b_Rough_1_slip"],
                      color=AMBER, ls="-.", lw=1.25, label="Rough slip")
    ax_r.set_ylim(-0.02, 0.96)
    ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])

    sm_pk_idx = int(np.argmax(b3_npz["b3b_Smooth_vel"]))
    sm_pk_t = float(b3_npz["b3b_Smooth_t"][sm_pk_idx] / 60.0)
    sm_pk_v = float(b3_npz["b3b_Smooth_vel"][sm_pk_idx])

    # Place braking and injected volume per unit slip summary strictly ABOVE all spikes with decoupled pointer arrow
    ax.text(47.0, 4.56, "3.00x braking\n(1.09x injected volume\nper unit slip)",
            fontsize=6.6, color=TEAL, ha="center", va="bottom")
    ax.annotate(
        "", xy=(sm_pk_t, sm_pk_v + 0.08), xytext=(49.2, 4.44),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
    )

    ax.set_xlim(0.0, 62.0)
    ax.set_ylim(-0.12, 5.45)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Injection time, $t$ (min)")
    ax.set_ylabel(r"Slip velocity, $V$ ($\mu\mathrm{m/s}$)")
    h_l, lbl_l = ax.get_legend_handles_labels()
    ax.legend(
        handles=h_l + [l_s1, l_s2],
        loc="upper left", ncol=2, frameon=False, fontsize=6.4,
        handlelength=1.35, handletextpad=0.28, columnspacing=0.55, labelspacing=0.18,
    )

    save_figure(fig, "fig6_b2_b3_constitutive_thm")


if __name__ == "__main__":
    main()

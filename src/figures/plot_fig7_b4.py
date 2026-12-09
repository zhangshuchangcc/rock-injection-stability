#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 8 (B4): sub-meter strain-front propagation, nucleation half-length, and model comparisons."""
from __future__ import annotations

import json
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
    bar_colors,
    add_panel_tag,
    save_figure,
)


def main() -> None:
    apply_plot_style()

    b4_j = json.loads((RESULTS_DIR / "experiments" / "b4_results.json").read_text(encoding="utf-8"))
    b4_npz = np.load(RESULTS_DIR / "experiments" / "b4_arrays.npz")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.09, hspace=0.11)

    # Panel (a): Row F (13 gauges of 39-gauge F/C/B array) shear-strain map
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    gx_mm = b4_npz["gauge_x_m"] * 1e3
    order_x = np.argsort(gx_mm)
    gx_sorted = gx_mm[order_x]

    t_e2 = b4_npz["exp2_t_rel"]
    m_t2 = (t_e2 >= 0.0) & (t_e2 <= 7.5)
    t_sub = t_e2[m_t2]
    dst_e2 = b4_npz["exp2_dst_rowF"][m_t2][:, order_x]

    im = ax.pcolormesh(
        t_sub, gx_sorted, np.abs(dst_e2).T,
        shading="auto", cmap="YlGnBu", vmin=0.0, vmax=80.0, rasterized=True,
    )

    arrivals = b4_j["observed_experiments"]["Experiment_II"]["front_arrivals"]
    t_cal = [r["t_rel_s"] for r in arrivals if r["is_early_cal"]]
    x_cal = [r["x_mm"] for r in arrivals if r["is_early_cal"]]
    t_bl = [r["t_rel_s"] for r in arrivals if not r["is_early_cal"]]
    x_bl = [r["x_mm"] for r in arrivals if not r["is_early_cal"]]
    ax.scatter(t_cal, x_cal, s=28, marker="s", facecolor="#FFFFFF", edgecolor=INK, lw=1.0, zorder=5)
    ax.scatter(t_bl, x_bl, s=30, marker="o", facecolor=AMBER, edgecolor="#FFFFFF", lw=0.6, zorder=5)

    ax.axvline(5.60, color=CRIMSON, ls="--", lw=1.2, zorder=4)
    ax.axhline(40.0, color="#FFFFFF", ls=":", lw=1.0, zorder=4)
    ax.axhline(-40.0, color="#FFFFFF", ls=":", lw=1.0, zorder=4)

    ax.text(5.38, 134.0, "Runaway\n" + r"$t_{\mathrm{nuc}} = 5.60$ s",
            fontsize=7.2, color=CRIMSON, ha="right", va="top")
    ax.text(0.25, -138.0, "Exp III arrest (+/-40 mm)", fontsize=6.6, color=INK, ha="left", va="bottom")

    cax = ax.inset_axes([0.06, 0.84, 0.34, 0.065])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 40, 80])
    cb.ax.tick_params(labelsize=6.4, length=2.0, pad=1.0)
    cb.set_label(r"$|\Delta\varepsilon|$ ($\mu\varepsilon$)", fontsize=6.6, labelpad=1.0)

    ax.set_xlim(0.0, 7.5)
    ax.set_ylim(-160.0, 160.0)
    ax.set_yticks([-160, -80, 0, 80, 160])
    ax.set_xlabel("Time since injection start, $t$ (s)")
    ax.set_ylabel("Fault coordinate, $x$ (mm)")

    # Panel (b): Blind slip-front & pore-pressure-front trajectories
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    t_prop = b4_npz["Proposed_Full_exp2_t"]
    L_prop = b4_npz["Proposed_Full_exp2_Lslip"] * 1e3
    Lp_prop = b4_npz["Proposed_Full_exp2_Lp"] * 1e3
    m_pr = L_prop <= 175.0

    t_sl24 = b4_npz["Baseline_SaezLecampion2024_exp2_t"]
    L_sl24 = b4_npz["Baseline_SaezLecampion2024_exp2_Lslip"] * 1e3
    m_sl = L_sl24 <= 175.0

    t_dun = b4_npz["Baseline_Dunham2024_exp2_t"]
    L_dun = b4_npz["Baseline_Dunham2024_exp2_Lslip"] * 1e3
    m_du = t_dun <= 7.2

    ax.plot(t_prop[m_pr], L_prop[m_pr], color=TEAL, ls="-", lw=1.75, label="Proposed slip")
    ax.plot(t_prop[m_pr], Lp_prop[m_pr], color=TEAL, ls=":", lw=1.35, label="Proposed fluid")
    ax.plot(t_sl24[m_sl], L_sl24[m_sl], color=BLUE, ls="--", lw=1.30, label="Const-perm. RSF")
    ax.plot(t_dun[m_du], L_dun[m_du], color=AMBER, ls="-.", lw=1.30, label=r"Const-$\mu$ coupled")
    ax.axvline(3.44, color=LIGHT_GRAY, ls=":", lw=1.15, label="0D RSF slider (3.44 s)")

    obs_x_cal = [r["abs_x_mm"] for r in arrivals if r["is_early_cal"]]
    obs_t_cal = [r["t_rel_s"] for r in arrivals if r["is_early_cal"]]
    obs_x_bl = [r["abs_x_mm"] for r in arrivals if not r["is_early_cal"]]
    obs_t_bl = [r["t_rel_s"] for r in arrivals if not r["is_early_cal"]]
    ax.scatter(obs_t_cal, obs_x_cal, s=26, marker="s", facecolor="#FFFFFF", edgecolor=INK, lw=1.0, zorder=6)
    ax.scatter(obs_t_bl, obs_x_bl, s=30, marker="o", facecolor=INK, edgecolor="#FFFFFF", lw=0.5, zorder=6, label="Obs. outer fronts")
    ax.scatter([5.60], [80.0], s=68, marker="*", color=CRIMSON, zorder=7, label="Obs. runaway")

    ax.axhline(40.0, color=PALE_GRAY, ls="--", lw=0.85, zorder=1)
    ax.text(0.15, 44.0, "Exp III arrest (40 mm)", fontsize=6.4, color=MID_GRAY, ha="left", va="bottom")

    ax.set_xlim(0.0, 7.2)
    ax.set_ylim(0.0, 168.0)
    ax.set_xlabel("Time since injection start, $t$ (s)")
    ax.set_ylabel("Front half-length, $L$ (mm)")
    ax.legend(
        loc="upper left", frameon=False, fontsize=6.2,
        handlelength=1.25, handletextpad=0.28, labelspacing=0.18,
    )

    # Panel (c): Nucleation half-length vs forecast issuance / runaway time
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    nuc_len = b4_j["calibration_locked"]["analytical_nucleation_half_length"]
    fc_rows = b4_j["forecast_cutoff_sensitivity"]
    models_b4 = b4_j["models_and_6_ablation"]

    fc_pre = [r for r in fc_rows if r.get("is_pre_bilateral_replay", False)]
    t_fc = [r["t_cut_s"] for r in fc_pre]
    hm_fc = [r["analytical_replay_diffusivity"]["L_coupled_HM_mm"] for r in fc_pre]
    ra_fc = [r["analytical_replay_diffusivity"]["L_dry_RA_mm"] for r in fc_pre]

    t_bilat = 5.10
    hm_bilat = nuc_len["bilateral_40mm_complete_t5p10s"]["Theorem1_Lc_HM_half_mm"]
    ra_bilat = nuc_len["bilateral_40mm_complete_t5p10s"]["Rubin_Ampuero_Lc_dry_half_mm"]

    t_pde_on = models_b4["Proposed_Full_Coupled_Continuum"]["exp2_t_nuc_pred_s"]
    t_obs = b4_j["observed_experiments"]["Experiment_II"]["t_nuc_rel_s"]
    L_obs = b4_j["observed_experiments"]["Experiment_II"]["L_nuc_obs_mm"]
    hm_cond = nuc_len["Theorem1_Lc_HM_half_mm"]
    ra_cond = nuc_len["Rubin_Ampuero_Lc_dry_half_mm"]

    # Subtle shading & cutoff divider strictly bounded below the upper-left legend (y <= 108)
    ax.fill_between([2.85, t_fc[-1]], 16.0, 108.0, color="#F1F5F9", alpha=0.80, lw=0, zorder=0)
    ax.plot([t_fc[-1], t_fc[-1]], [16.0, 108.0], color=LIGHT_GRAY, ls=":", lw=0.9, zorder=1)
    ax.axhline(L_obs, color=DARK_GRAY, ls="--", lw=1.0, zorder=1)

    # Analytical curves across retrospective pre-runaway cutoffs (3.00-4.40 s) + dashed extension to 5.10 & 5.60 s
    ax.plot([t_fc[-1], t_bilat, t_obs], [hm_fc[-1], hm_bilat, hm_cond],
            color=TEAL, ls="--", lw=1.15, marker="o", ms=3.8, markevery=[1, 2],
            markerfacecolor="#FFFFFF", markeredgecolor=TEAL, markeredgewidth=1.0, zorder=3)
    ax.plot(t_fc, hm_fc, color=TEAL, ls="-", lw=1.65, marker="o", ms=4.2,
            markeredgecolor="#FFFFFF", markeredgewidth=0.5, zorder=4, label="Coupled analytical")

    ax.plot([t_fc[-1], t_bilat, t_obs], [ra_fc[-1], ra_bilat, ra_cond],
            color=MID_GRAY, ls="--", lw=1.0, marker="s", ms=3.4, markevery=[1, 2],
            markerfacecolor="#FFFFFF", markeredgecolor=MID_GRAY, markeredgewidth=0.9, zorder=2)
    ax.plot(t_fc, ra_fc, color=MID_GRAY, ls="-", lw=1.35, marker="s", ms=3.6,
            markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=3, label="Dry Rubin–Ampuero")

    # Forward PDE predictions (inner-zone spatial calibration) placed at their predicted runaway times (t_nuc, L_nuc)
    l_prop_pde = models_b4["Proposed_Full_Coupled_Continuum"]["exp2_L_nuc_pred_mm"]
    t_saez = models_b4["ConstPermeability_RSF"]["exp2_t_nuc_pred_s"]
    l_saez = models_b4["ConstPermeability_RSF"]["exp2_L_nuc_pred_mm"]
    t_ab3 = models_b4["Ablation3_NoDilatancy_Eps0"]["exp2_t_nuc_pred_s"]
    l_ab3 = models_b4["Ablation3_NoDilatancy_Eps0"]["exp2_L_nuc_pred_mm"]

    ax.scatter([t_pde_on], [l_prop_pde], s=44, marker="D", facecolor=BLUE, edgecolor="#FFFFFF", lw=0.6,
               zorder=6, label="Proposed PDE")
    ax.scatter([t_saez], [l_saez], s=42, marker="^", facecolor=AMBER, edgecolor="#FFFFFF", lw=0.6,
               zorder=6, label="Const-perm. RSF")
    ax.scatter([t_ab3], [l_ab3], s=36, marker="v", facecolor=DARK_GRAY, edgecolor="#FFFFFF", lw=0.5,
               zorder=6, label="Ab3 (no dil.)")
    ax.scatter([t_obs], [L_obs], s=76, marker="*", color=CRIMSON, zorder=7, label="Obs. (80 mm)")

    ax.text(2.91, 20.5, "Retrospective replay", fontsize=6.2, color=MID_GRAY, ha="left", va="bottom")
    ax.text(5.88, 72.5, "Obs. 80.0", fontsize=6.3, color=CRIMSON, ha="right", va="top")
    ax.text(t_fc[-1] - 0.05, hm_fc[-1] + 4.5, f"{hm_fc[-1]:.1f}", fontsize=6.2, color=TEAL, ha="right", va="bottom")
    ax.text(t_pde_on + 0.09, l_prop_pde + 1.0, f"{l_prop_pde:.1f}", fontsize=6.3, color=BLUE, ha="left", va="bottom")
    ax.text(t_obs + 0.06, hm_cond + 2.5, f"{hm_cond:.1f}", fontsize=6.3, color=TEAL, ha="left", va="bottom")
    ax.text(t_saez + 0.09, l_saez - 5.0, f"{l_saez:.1f}", fontsize=6.2, color=AMBER, ha="left", va="top")
    ax.text(t_ab3 - 0.09, l_ab3 + 1.5, f"{l_ab3:.1f}", fontsize=6.2, color=DARK_GRAY, ha="right", va="center")

    ax.set_xlim(2.85, 5.98)
    ax.set_ylim(16.0, 152.0)
    ax.set_xticks([3.0, 3.6, 4.0, 4.4, 5.1, 5.6])
    ax.set_xticklabels(["3.0", "3.6", "4.0", "4.4", "5.1", "5.6"])
    ax.set_yticks([20, 40, 60, 80, 100, 120, 140])
    ax.set_xlabel("Replay cutoff or runaway time, $t$ (s)")
    ax.set_ylabel(r"Nucleation half-length, $L_{\mathrm{nuc}}$ (mm)")
    ax.legend(
        loc="upper left", ncol=2, frameon=False, fontsize=6.2,
        handlelength=1.15, handletextpad=0.25, columnspacing=0.55, labelspacing=0.20,
    )

    # Panel (d): 6-Mechanism Ablation & model comparison (RSS_norm & AIC)
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    order_d = [
        ("SpringSlider_Ab6",            "0D RSF slider (Ab6)"),
        ("ConstFriction_Coupled_Ab5",         r"Const-$\mu$ coupled (Ab5)"),
        ("ConstFriction_ConstPermeability", r"Const-$\mu$, const-$k$"),
        ("Ablation3_NoDilatancy_Eps0",                    "Ab3 (-Dilatancy)"),
        ("Ablation1_NoSlipPerm_Rk1",                      r"Ab1 (-$R_k$)"),
        ("Ablation2_NoCompaction_SigkInf",                r"Ab2 (-$\sigma_k$)"),
        ("ConstPermeability_RSF",         "Const-perm. RSF"),
        ("Ablation4_NoLinkerDieterich_aLD0",              r"Ab4 (-$\alpha_{\mathrm{LD}}$)"),
        ("Proposed_Full_Coupled_Continuum",               "Proposed Coupled"),
    ]
    # Keep only keys present on disk (backwards-safe)
    order_d = [(k, lbl) for k, lbl in order_d if k in models_b4]
    lbls_d = [x[1] for x in order_d]
    rss_d = [models_b4[k]["rss_norm"] for k, _ in order_d]
    aic_d = [models_b4[k]["AIC"] for k, _ in order_d]
    primary_i = next(i for i, (k, _) in enumerate(order_d) if k == "Proposed_Full_Coupled_Continuum")
    run_i = next(i for i, (k, _) in enumerate(order_d) if k == "Ablation4_NoLinkerDieterich_aLD0")
    cols_d = bar_colors(
        n_bars=len(order_d), primary_idx=primary_i, secondary_idx=run_i,
        primary_color=TEAL, base_color=LIGHT_GRAY, secondary_color="#475569",
    )
    for idx_k, (mk, _) in enumerate(order_d):
        if models_b4[mk].get("both_regimes_correct", 1) == 0:
            cols_d[idx_k] = PALE_GRAY

    yd = np.arange(len(order_d))
    ax.barh(yd, rss_d, height=0.62, color=cols_d, edgecolor="none", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(3.5, 5200.0)
    ax.set_ylim(-0.6, len(order_d) - 0.35)
    ax.set_yticks(yd)
    ax.set_yticklabels(lbls_d, fontsize=7.2)
    ax.set_xlabel(r"Normalized residual, $\mathrm{RSS}_{\mathrm{norm}}$ (log scale)")

    for yi, (r_v, a_v, (mk, _)) in enumerate(zip(rss_d, aic_d, order_d)):
        tag = f"{r_v:.2f} (AIC {a_v:.1f})" if r_v < 100 else f"{r_v:.0f} (AIC {a_v:.1f})"
        wt = "bold" if mk == "Proposed_Full_Coupled_Continuum" else "normal"
        col_t = TEAL if mk == "Proposed_Full_Coupled_Continuum" else INK
        ax.text(r_v * 1.15, yi, tag, va="center", ha="left", fontsize=6.3, color=col_t, fontweight=wt)

    save_figure(fig, "fig7_b4_ito_continuum")


if __name__ == "__main__":
    main()

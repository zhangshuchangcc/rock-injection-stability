#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 2: monotonic critical stiffness, nucleation scaling, and finite-rate effects."""
from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

from _common_style import (
    RESULTS_DIR,
    TEAL,
    BLUE,
    AMBER,
    CRIMSON,
    CRIMSON_LIGHT,
    BLUE_LIGHT,
    DARK_GRAY,
    MID_GRAY,
    LIGHT_GRAY,
    apply_plot_style,
    figure_size_mm,
    add_panel_tag,
    save_figure,
)
from monotonic_dispersion import critical_stiffness_modal, dispersion_coeffs


def main() -> None:
    apply_plot_style()

    t1_npz = np.load(RESULTS_DIR / "theory" / "dispersion_sweeps.npz")
    stress = json.loads((RESULTS_DIR / "diagnostics" / "limit_check_results.json").read_text(encoding="utf-8"))

    B = float(t1_npz["B"])            # 1.875
    a = float(t1_npz["a"])            # 0.008
    mu0 = float(t1_npz["mu0"])        # 0.60
    A_LD = float(t1_npz["A_LD"])      # 15.0
    kc_ruina = B - 1.0                # 0.875

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.08, hspace=0.10)

    # Panel (a): Critical stiffness K_{c,HM} / K_{c,Ruina} vs W_d + Xi_ch
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    W_d = t1_npz["W_d_grid"]
    pid_specs = [
        (0.0, MID_GRAY,  ":", 1.15, r"$\Pi_d = 0$ (Ruina)"),
        (0.2, DARK_GRAY, "-", 1.25, r"$\Pi_d = 0.2$"),
        (0.5, TEAL,  "-", 1.65, r"$\Pi_d = 0.5$"),
        (1.0, BLUE,  "-", 1.65, r"$\Pi_d = 1.0$"),
    ]
    for pd_val, col, ls, lw, lbl in pid_specs:
        kc_arr = np.zeros_like(W_d)
        for idx, wd_v in enumerate(W_d):
            kc_v, _ = critical_stiffness_modal(
                B=B, Pi_d=pd_val, Pi_irr=0.0, W_d=float(wd_v),
                Pi_p=0.0, A_LD=0.0, Xi_ch=0.0, eta_hat=0.0,
                a=a, mu0=mu0, law="aging",
            )
            kc_arr[idx] = kc_v / kc_ruina
        ax.semilogx(W_d, kc_arr, color=col, ls=ls, lw=lw, label=lbl, zorder=3)

    xi_grid = t1_npz["Xi_ch_grid"]
    kc_xw = t1_npz["kc_ratio_Xi_Wd_aging"]
    xi_specs = [
        (0.1, AMBER,   "--", 1.15, r"$\Xi_{\mathrm{ch}} = 0.1$"),
        (0.3, AMBER,   "-.", 1.30, r"$\Xi_{\mathrm{ch}} = 0.3$"),
        (0.5, CRIMSON, "--", 1.55, r"$\Xi_{\mathrm{ch}} = 0.5$"),
    ]
    for xi_val, col, ls, lw, lbl in xi_specs:
        ix = int(np.argmin(np.abs(xi_grid - xi_val)))
        ax.semilogx(W_d, kc_xw[ix], color=col, ls=ls, lw=lw, label=lbl, zorder=4)

    sr95_05 = (kc_ruina - 0.5) / kc_ruina
    ax.plot([1e-2, 0.032], [sr95_05, sr95_05], color=TEAL, lw=0.9, ls=":")
    ax.text(0.012, sr95_05 - 0.08, "SR95 undrained", fontsize=6.6, color=TEAL, va="top", ha="left")
    ax.text(3.2, 0.09, "Regime I\n(stable)", fontsize=6.6, color=BLUE, va="bottom", ha="center")
    ax.annotate(
        "1.86x boost",
        xy=(0.50, float(kc_xw[int(np.argmin(np.abs(xi_grid - 0.5))), 17])),
        xytext=(0.065, 1.56),
        fontsize=6.8, color=CRIMSON, ha="center",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8, shrinkA=3, shrinkB=3),
    )

    ax.set_xlim(1e-2, 1e2)
    ax.set_ylim(-0.05, 2.08)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel(r"Dimensionless drainage rate, $W_d$")
    ax.set_ylabel(r"Critical stiffness, $K_{c,\mathrm{HM}} / K_{c,\mathrm{Ruina}}$")
    ax.legend(
        loc="upper right", ncol=2, frameon=False, fontsize=7.2,
        handlelength=1.45, handletextpad=0.32, columnspacing=0.60, labelspacing=0.20,
        bbox_to_anchor=(1.01, 1.02),
    )

    # Panel (b): Continuum nucleation length collapse vs R_k (2D vs 3D)
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    Rk = t1_npz["R_k_grid"]
    Lc_2d = t1_npz["Lc_aging_2d"]
    Lc_3d = t1_npz["Lc_aging_3d"]
    gamma_2d = float(t1_npz["GAMMA_2D"])
    gamma_3d = float(t1_npz["GAMMA_3D"])

    lc_2d_00 = Lc_2d[0, 0, :]
    lc_2d_02 = Lc_2d[1, 0, :]
    lc_2d_05 = Lc_2d[2, 0, :]
    lc_2d_10 = Lc_2d[3, 0, :]
    lc_3d_05 = Lc_3d[2, 0, :]

    fin_10 = np.isfinite(lc_2d_10)
    rk_cliff = float(Rk[np.where(fin_10)[0][0]])
    ax.axvspan(1.0, rk_cliff, color=BLUE_LIGHT, alpha=0.45, lw=0, zorder=0)
    # Stop dotted cliff marker below legend band
    ax.plot([rk_cliff, rk_cliff], [0.35, 1.55], color=BLUE, ls=":", lw=0.95, zorder=2)

    ax.semilogx(Rk, lc_2d_00, color=MID_GRAY,  ls=":",  lw=1.15, label=r"2D dry ($\Pi_d=0$)")
    ax.semilogx(Rk, lc_2d_02, color=DARK_GRAY, ls="-",  lw=1.20, label=r"2D ($\Pi_d=0.2$)")
    ax.semilogx(Rk, lc_2d_05, color=TEAL,  ls="-",  lw=1.70, label=r"2D ($\Pi_d=0.5$)")
    ax.semilogx(Rk, lc_3d_05, color=AMBER, ls="--", lw=1.55, label=r"3D ($\Pi_d=0.5$)")
    ax.semilogx(Rk[fin_10], lc_2d_10[fin_10], color=BLUE, ls="-", lw=1.65, label=r"2D ($\Pi_d=1.0$)")

    ax.axhline(gamma_3d, color=AMBER, ls=":", lw=0.75, alpha=0.65)
    # Place Regime I label inside open corridor between Pi_d=0.2 (~0.95) and Pi_d=0.5 (~1.85)
    ax.text(4.2, 1.38, "Regime I\n" + r"($L_c = \infty$)", fontsize=7.2, color=BLUE, va="center", ha="center")
    # Place 2.84x collapse label in open space above 2D Pi_d=0.5 curve
    ax.annotate(
        "2.84x collapse",
        xy=(28.0, float(np.interp(28.0, Rk, lc_2d_05))),
        xytext=(5.5, 2.32),
        fontsize=6.9, color=TEAL, ha="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85, shrinkA=3, shrinkB=3),
    )
    ax.text(145.0, gamma_2d - 0.16, r"$2/\pi = 0.637$", fontsize=6.8, color=MID_GRAY, ha="left")

    ax.set_xlim(1.0, 1000.0)
    ax.set_ylim(0.35, 3.35)
    ax.set_xlabel(r"Permeability enhancement, $R_k = k/k_0$")
    ax.set_ylabel(r"Nucleation length, $L_{c,\mathrm{HM}} / L_R$ or $R_{c,\mathrm{HM}} / L_R$")
    ax.legend(
        loc="upper right", ncol=1, frameon=False, fontsize=7.2,
        handlelength=1.45, handletextpad=0.30, labelspacing=0.22,
        bbox_to_anchor=(1.01, 1.01),
    )

    # Panel (c): Aging vs Slip pressurization-rate dichotomy + live 1D PDE
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    rp_ag = np.linspace(0.0, 0.985, 160)
    rp_sl = np.linspace(0.0, 1.22, 160)
    kc_ag_dr = (B - 1.0) + rp_ag
    kc_sl_dr = B * (1.0 + rp_sl) - 1.0

    kc_ag_dil = np.array([
        critical_stiffness_modal(
            B=B, Pi_d=0.40, Pi_irr=0.0, W_d=0.50,
            Pi_p=float(r / A_LD), A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0,
            a=a, mu0=mu0, law="aging",
        )[0]
        for r in rp_ag
    ])
    kc_sl_dil = np.array([
        critical_stiffness_modal(
            B=B, Pi_d=0.40, Pi_irr=0.0, W_d=0.50,
            Pi_p=float(r / A_LD), A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0,
            a=a, mu0=mu0, law="slip",
        )[0]
        for r in rp_sl
    ])

    ax.axvline(1.0, color=MID_GRAY, ls=":", lw=1.0, zorder=1)
    ax.axhline(1.60, color=LIGHT_GRAY, ls="--", lw=0.85, zorder=1)
    l1, = ax.plot(rp_sl, kc_sl_dil, color=BLUE, ls="-", lw=1.65, label=r"Slip $\hat{k}_c$ ($W_d=0.5$)")
    l2, = ax.plot(rp_ag, kc_ag_dil, color=TEAL, ls="-", lw=1.65, label=r"Aging $\hat{k}_c$ ($W_d=0.5$)")
    ax.plot(rp_sl, kc_sl_dr, color=BLUE, ls="--", lw=1.0, alpha=0.60)
    ax.plot(rp_ag, kc_ag_dr, color=TEAL, ls="--", lw=1.0, alpha=0.60)

    ax.scatter([1.15], [1.60], marker="s", s=34, facecolor="#FFFFFF", edgecolor=TEAL, lw=1.3, zorder=6)
    ax.scatter([1.15], [2.45], marker="^", s=36, color=BLUE, zorder=6)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AMBER)
    ax_r.tick_params(axis="y", colors=AMBER, labelsize=7.3)
    ax_r.set_ylabel(r"1D PDE runaway $\Delta p_{\mathrm{nuc}}$ (MPa)", color=AMBER)

    pde_rows = stress["test2_aging_vs_slip_extreme_rp"]["unbounded_1d_pde_Nx128"]
    rp_pde = np.array([row["r_p"] for row in pde_rows if row["law"] == "aging"])
    dp_ag = np.array([row["dp_nuc_MPa"] for row in pde_rows if row["law"] == "aging"])
    dp_sl = np.array([row["dp_nuc_MPa"] for row in pde_rows if row["law"] == "slip"])

    l5, = ax_r.plot(rp_pde, dp_ag, color=AMBER, marker="o", ms=4.2, ls=":", lw=1.1,
                    markerfacecolor="#FFFFFF", markeredgewidth=1.2, label=r"PDE Aging $\Delta p_{\mathrm{nuc}}$")
    l6, = ax_r.plot(rp_pde, dp_sl, color=AMBER, marker="D", ms=4.0, ls="-.", lw=1.1,
                    label=r"PDE Slip $\Delta p_{\mathrm{nuc}}$")

    ax_r.set_ylim(0.95, 2.38)
    ax.set_xlim(0.0, 1.26)
    ax.set_ylim(0.50, 3.85)
    ax.set_xlabel(r"Dimensionless pressurization rate, $r_p = A_{\mathrm{LD}}\Pi_p$")
    ax.set_ylabel(r"Critical stiffness, $\hat{k}_c$")

    ax.text(0.96, 3.65, r"$r_p=1$", fontsize=7.2, color=MID_GRAY, ha="right", va="top")
    ax.text(0.03, 1.68, r"Stiff $\hat{k}=1.6$", fontsize=7.2, color=MID_GRAY, ha="left", va="bottom")
    # Open whitespace below Aging curve (y ~ 0.90 at x = 0.68)
    ax.text(0.68, 0.96, "Slip 18–20% lower", fontsize=6.6, color=AMBER, ha="center", va="top")
    ax.text(1.13, 1.26, "Aging lock\nSlip runaway", fontsize=6.4, color=DARK_GRAY, ha="center", va="top")

    ax.legend(
        handles=[l1, l2, l5, l6],
        loc="upper left", frameon=False, fontsize=7.2,
        handlelength=1.40, handletextpad=0.30, labelspacing=0.18,
    )

    # Panel (d): Hadamard Blow-Up at chi_DLD = 1 + Well-Posedness Horizon inset
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    chi_left = np.concatenate([np.linspace(0.0, 0.90, 45), np.linspace(0.91, 0.992, 40)])
    chi_right = np.concatenate([np.linspace(1.008, 1.06, 30), np.linspace(1.07, 1.22, 30)])

    def _fast_pole_fixed_ald(chi_arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(chi_arr)
        for i, ch in enumerate(chi_arr):
            pd_v = float(ch * mu0 / (A_LD * a))
            coeffs = dispersion_coeffs(
                k_hat=1.0, B=B, Pi_d=pd_v, Pi_irr=0.0, W_d=0.50,
                Pi_p=0.0, A_LD=A_LD, Xi_ch=0.0, eta_hat=0.0,
                a=a, mu0=mu0, law="aging",
            )
            roots = np.roots(coeffs)
            real_roots = roots[np.abs(roots.imag) < 1e-6].real
            out[i] = float(real_roots[np.argmax(np.abs(real_roots))])
        return out

    pole_left = _fast_pole_fixed_ald(chi_left)
    pole_right = _fast_pole_fixed_ald(chi_right)

    ax.axvspan(1.0, 1.24, color=CRIMSON_LIGHT, alpha=0.50, lw=0, zorder=0)
    ax.axvline(1.0, color=CRIMSON, ls="--", lw=1.1, zorder=2)
    ax.axhline(0.0, color=LIGHT_GRAY, ls=":", lw=0.8, zorder=1)

    ax.plot(chi_left, pole_left, color=TEAL, lw=1.65)
    ax.plot(chi_right, pole_right, color=CRIMSON, lw=1.65)

    t1_ald = stress["test1_chi_DLD_singular_limit"]["sweep_fixed_ALD15"]
    ch_pts = np.array([r["chi_DLD"] for r in t1_ald])
    pl_pts = np.array([r["pole_Re_at_k1"] for r in t1_ald])
    wp_mask = ch_pts < 1.0
    ax.scatter(ch_pts[wp_mask], pl_pts[wp_mask], s=24, color=TEAL, edgecolor="#FFFFFF", lw=0.5, zorder=5)
    ax.scatter(ch_pts[~wp_mask], pl_pts[~wp_mask], s=28, marker="D", color=CRIMSON, edgecolor="#FFFFFF", lw=0.5, zorder=5)

    ax.set_yscale("symlog", linthresh=2.0, linscale=0.55)
    ax.set_xlim(0.0, 1.24)
    ax.set_ylim(-650.0, 1400.0)
    yt_vals = [-500, -50, -5, 0, 5, 50, 500]
    ax.yaxis.set_major_locator(FixedLocator(yt_vals))
    ax.yaxis.set_major_formatter(FixedFormatter(["-500", "-50", "-5", "0", "5", "50", "500"]))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlabel(r"Dilatancy–LD coupling number, $\chi_{\mathrm{DLD}}$")
    ax.set_ylabel(r"Fast dispersion pole, $\mathrm{Re}(\lambda_{\mathrm{fast}})$")

    ax.text(1.03, -140.0, "Ill-posed\n" + r"($S_{\mathrm{eff}} \leq 0$)", fontsize=7.2, color=CRIMSON, ha="left", va="center")
    ax.text(0.92, -260.0, r"$\lambda \to -\infty$", fontsize=7.2, color=TEAL, ha="right", va="center")
    ax.text(1.13, 520.0, "+467", fontsize=7.0, color=CRIMSON, ha="center", va="center")

    # Clean inset shifted up-right so x-ticks & x-label stay above y=0 line
    ax_in = ax.inset_axes([0.19, 0.65, 0.48, 0.33])
    ax_in.set_facecolor("#FFFFFF")
    for sp_name in ("top", "right"):
        ax_in.spines[sp_name].set_visible(False)
    chi0_line = np.linspace(0.0, 1.0, 50)
    ax_in.plot(chi0_line, 1.0 - chi0_line, color=TEAL, lw=1.35)
    ax_in.fill_between(chi0_line, 1.0 - chi0_line, 1.0, color=CRIMSON_LIGHT, alpha=0.55, lw=0)
    ax_in.axhline(1.0, color=MID_GRAY, ls=":", lw=0.8)

    dwh_rows = stress["test1_chi_DLD_singular_limit"]["dynamic_wellposedness_horizon"]
    below_x = [r["chi0"] for r in dwh_rows if r["probe"] == "below_fold"]
    below_y = [r["dp_recovered_MPa"] / 20.0 for r in dwh_rows if r["probe"] == "below_fold"]
    ax_in.scatter(below_x, below_y, s=16, color=TEAL, zorder=5)
    ax_in.scatter([0.08, 0.80], [0.92, 0.20], s=18, marker="s", facecolor="#FFFFFF", edgecolor=CRIMSON, lw=1.0, zorder=6)

    ax_in.set_xlim(0.0, 1.0)
    ax_in.set_ylim(0.0, 1.08)
    ax_in.set_xticks([0.0, 0.5, 1.0])
    ax_in.set_yticks([0.0, 0.5, 1.0])
    ax_in.tick_params(labelsize=6.5, length=2.2, pad=1.5)
    ax_in.set_xlabel(r"Initial $\chi_0$", fontsize=7.2, labelpad=1.0)
    ax_in.set_ylabel(r"$\Delta p_{\mathrm{wp}} / \sigma_{n0}$", fontsize=7.2, labelpad=1.0)
    ax_in.text(0.62, 0.72, "Ill-posed", fontsize=6.4, color=CRIMSON, ha="center")
    ax_in.text(0.24, 0.18, "Safe", fontsize=6.4, color=TEAL, ha="center")

    save_figure(fig, "fig2_monotonic_dispersion")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 3: cyclic Floquet stability, skin-depth filtering, and permeability ratcheting."""
from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt

from _common_style import (
    RESULTS_DIR,
    TEAL,
    TEAL_LIGHT,
    BLUE,
    AMBER,
    CRIMSON,
    CRIMSON_LIGHT,
    DARK_GRAY,
    MID_GRAY,
    LIGHT_GRAY,
    apply_plot_style,
    figure_size_mm,
    add_panel_tag,
    save_figure,
)
from monotonic_dispersion import GAMMA_2D, critical_continuum_nucleation
from cyclic_floquet import FastOrbitParams, skin_depth_transfer, solve_floquet_orbit


def _compute_slow_passage_trajectory(
    Pi_A_well: float = 0.010160368,
    Pi_w: float = 1.85,
    Omega_h: float = 8.0,
    R_k_max: float = 25.0,
    delta_k_over_Dc: float = 150.0,
    delta_dil_over_Dc: float = 150.0,
    k_hat_sys: float = 1.02,
    Pi_diff_base: float = 0.20,
    W_leak: float = 0.01,
    Omega_leak: float = 0.02,
    law: str = "aging",
    n_pts: int = 32,
) -> dict[str, np.ndarray]:
    """Trace exact slow-passage evolution along cumulative slip d_bar -> cycle count N."""
    B, a, mu0, A_LD, eta_hat, Pi_d, Pi_irr_0 = 1.875, 0.008, 0.60, 15.0, 1e-4, 0.40, 0.15
    L_patch_tilde = GAMMA_2D * (B - 1.0) / k_hat_sys

    t2 = np.load(RESULTS_DIR / "theory" / "floquet_sweeps.npz")
    idx_pa = int(np.argmin(np.abs(t2["ratchet_PiA_grid"] - Pi_A_well)))
    Pi_A_exact = float(t2["ratchet_PiA_grid"][idx_pa])
    dbar_crit = float(t2[f"ratchet_dbar_{law}"][idx_pa])
    ncrit_disk = float(t2[f"ratchet_Ncrit_{law}"][idx_pa])

    dbar_grid = np.linspace(0.0, 0.992 * dbar_crit, n_pts)
    rho_arr = np.zeros(n_pts)
    lam_arr = np.zeros(n_pts)
    rk_arr = np.zeros(n_pts)
    dcyc_arr = np.zeros(n_pts)

    x_warm = None
    for i, db in enumerate(dbar_grid):
        frac_k = 1.0 - math.exp(-float(db) / delta_k_over_Dc)
        rk = 1.0 + (R_k_max - 1.0) * frac_k
        pi_irr = Pi_irr_0 * math.exp(-float(db) / delta_dil_over_Dc)
        wd = rk * Pi_diff_base * (k_hat_sys ** 2) + W_leak
        _, Lc_LR, _ = critical_continuum_nucleation(
            R_k=rk, Pi_diff=Pi_diff_base, W_leak=W_leak,
            B=B, Pi_d=Pi_d, Pi_irr=pi_irr, Pi_p=0.0,
            A_LD=A_LD, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0,
            law=law, geom="2d_planar",
        )
        H_abs, _, ell_LR = skin_depth_transfer(
            Omega_h=Omega_h, R_k=rk, L_tilde=L_patch_tilde, Omega_leak=Omega_leak,
        )
        fp = FastOrbitParams(
            k_hat=k_hat_sys, B=B, a=a, mu0=mu0, eta_hat=eta_hat,
            Pi_d=Pi_d, Pi_irr=pi_irr, W_d=wd, A_LD=A_LD,
            Pi_Aeff=Pi_A_exact * H_abs, Pi_w=Pi_w, p_bg=0.0, gamma_tri=0.0, law=law,
        )
        res = solve_floquet_orbit(fp, x0_guess=x_warm)
        if res.converged:
            x_warm = res.x0
            rho_arr[i] = res.rho_max
            dcyc_arr[i] = res.delta_cyc_dimless
        else:
            rho_arr[i] = 1.0
            dcyc_arr[i] = dcyc_arr[i - 1] if i > 0 else 1.0
        lam_arr[i] = 2.0 * ell_LR / Lc_LR
        rk_arr[i] = rk

    N_arr = np.zeros(n_pts)
    for i in range(1, n_pts):
        dd = dbar_grid[i] - dbar_grid[i - 1]
        N_arr[i] = N_arr[i - 1] + 0.5 * dd * (1.0 / dcyc_arr[i - 1] + 1.0 / dcyc_arr[i])
    frac_end = 1.0 - math.exp(-dbar_crit / delta_k_over_Dc)
    rk_end = 1.0 + (R_k_max - 1.0) * frac_end
    _, Lc_end, _ = critical_continuum_nucleation(
        R_k=rk_end, Pi_diff=Pi_diff_base, W_leak=W_leak,
        B=B, Pi_d=Pi_d, Pi_irr=Pi_irr_0 * math.exp(-dbar_crit / delta_dil_over_Dc),
        Pi_p=0.0, A_LD=A_LD, Xi_ch=0.0, eta_hat=eta_hat, a=a, mu0=mu0,
        law=law, geom="2d_planar",
    )
    _, _, ell_end = skin_depth_transfer(
        Omega_h=Omega_h, R_k=rk_end, L_tilde=L_patch_tilde, Omega_leak=Omega_leak,
    )
    N_arr = np.append(N_arr, ncrit_disk)
    rho_arr = np.append(rho_arr, 1.0)
    lam_arr = np.append(lam_arr, 2.0 * ell_end / Lc_end)
    rk_arr = np.append(rk_arr, rk_end)
    return {
        "N": N_arr,
        "rho": rho_arr,
        "Lambda": lam_arr,
        "Rk": rk_arr,
        "N_crit": np.array(ncrit_disk),
        "Pi_A": np.array(Pi_A_exact),
    }


def main() -> None:
    apply_plot_style()

    t2 = np.load(RESULTS_DIR / "theory" / "floquet_sweeps.npz")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.08, hspace=0.10)

    # Panel (a): Floquet critical amplitude vs Pi_omega
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    pw = t2["Pi_w_grid"]
    w0 = float(t2["omega_0_ruina"])

    # Stop resonance reference vertical lines around annotations & legend
    ax.plot([w0, w0], [1.7e-3, 1.15], color=LIGHT_GRAY, ls=":", lw=0.9, zorder=1)
    ax.plot([2.0 * w0, 2.0 * w0], [1.7e-3, 0.011], color=LIGHT_GRAY, ls=":", lw=0.9, zorder=1)
    ax.plot([2.0 * w0, 2.0 * w0], [0.46, 1.15], color=LIGHT_GRAY, ls=":", lw=0.9, zorder=1)

    ax.semilogy(pw, t2["trough_crit_dry_aging"],      color=MID_GRAY,    ls="-",  lw=1.25, label="Dry Aging")
    ax.semilogy(pw, t2["trough_crit_dry_slip"],       color=MID_GRAY,    ls="--", lw=1.15, label="Dry Slip")
    ax.semilogy(pw, t2["trough_crit_hm_tight_aging"], color=TEAL,    ls="-",  lw=1.70, label="Tight HM Aging")
    ax.semilogy(pw, t2["trough_crit_hm_tight_slip"],  color=BLUE,    ls="--", lw=1.55, label="Tight HM Slip")
    ax.semilogy(pw, t2["trough_crit_hm_chan_aging"],  color=AMBER,   ls="-",  lw=1.40, label="Chan. Aging")
    ax.semilogy(pw, t2["trough_crit_hm_chan_slip"],   color=CRIMSON, ls="--", lw=1.25, label="Chan. Slip")

    # Place 1:1 and 2:1 labels ABOVE all curves (y > 1.25)
    ax.text(w0, 1.38, r"1:1 ($\omega_0$)", fontsize=7.2, color=MID_GRAY, ha="center", va="bottom")
    ax.text(2.0 * w0, 1.38, r"2:1 ($\lambda=-1$)", fontsize=7.2, color=MID_GRAY, ha="center", va="bottom")

    # Inside the wide-open U-well of Tight HM Slip with clean separate pointer arrow
    ax.text(1.94, 0.24, "3.86x / 5.91x", fontsize=6.6, color=TEAL, ha="center", va="bottom")
    ax.annotate(
        "", xy=(1.91, 0.016), xytext=(1.94, 0.19),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8),
    )
    # Wide-open lower-right corridor below rising right branch
    ax.annotate(
        "-73% to -82%",
        xy=(2.05, 0.0028), xytext=(3.18, 0.0052),
        fontsize=6.6, color=CRIMSON, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.8, shrinkA=3, shrinkB=2),
    )

    ax.set_xlim(0.2, 4.0)
    ax.set_ylim(2.2e-4, 3.6)
    ax.set_xlabel(r"Dimensionless forcing frequency, $\Pi_\omega$")
    ax.set_ylabel(r"Critical amplitude, $\Pi_{A,\mathrm{crit}}$")
    ax.legend(
        loc="lower center", ncol=3, frameon=False, fontsize=6.4,
        handlelength=1.30, handletextpad=0.28, columnspacing=0.55, labelspacing=0.18,
    )

    # Panel (b): Hydraulic skin-depth filtering expansion vs Omega_h [0.05, 10^3]
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    oh_ext = np.geomspace(0.05, 1000.0, 75)
    L_tilde_ref = GAMMA_2D * (1.875 - 1.0) / float(t2["k_hat_base"])
    Omega_leak_ref = 0.02

    def _extend_skin(key: str, rk_val: float) -> np.ndarray:
        aeff_c = float(t2[f"skin_well_crit_{key}"][0] * t2[f"skin_H_abs_{key}"][0])
        out = np.zeros_like(oh_ext)
        for i, oh in enumerate(oh_ext):
            h_abs, _, _ = skin_depth_transfer(float(oh), R_k=rk_val, L_tilde=L_tilde_ref, Omega_leak=Omega_leak_ref)
            out[i] = aeff_c / max(h_abs, 1e-12)
        return out

    ag_r1 = _extend_skin("aging_Rk1", 1.0)
    ag_r25 = _extend_skin("aging_Rk25", 25.0)
    sl_r1 = _extend_skin("slip_Rk1", 1.0)
    sl_r25 = _extend_skin("slip_Rk25", 25.0)

    ax.fill_between(oh_ext, ag_r25, ag_r1, color=TEAL_LIGHT, alpha=0.45, lw=0, zorder=0)
    ax.loglog(oh_ext, ag_r1,  color=TEAL,    ls="-",  lw=1.70, label=r"Aging, $R_k = 1$")
    ax.loglog(oh_ext, sl_r1,  color=BLUE,    ls="--", lw=1.45, label=r"Slip, $R_k = 1$")
    ax.loglog(oh_ext, ag_r25, color=AMBER,   ls="-",  lw=1.55, label=r"Aging, $R_k = 25$")
    ax.loglog(oh_ext, sl_r25, color=CRIMSON, ls="--", lw=1.35, label=r"Slip, $R_k = 25$")

    y_hi_100 = float(t2["skin_well_crit_aging_Rk1"][-1])
    y_lo_100 = float(t2["skin_well_crit_aging_Rk25"][-1])
    ax.annotate(
        "", xy=(100.0, y_lo_100 * 1.08), xytext=(100.0, y_hi_100 * 0.92),
        arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.0),
    )
    # Place erosion text to the RIGHT of x=100 in open teal fill
    ax.text(135.0, math.sqrt(y_hi_100 * y_lo_100) * 1.15, "13.8–18.8x\nerosion", fontsize=6.6,
            color=CRIMSON, ha="left", va="center")
    ax.annotate(
        "7.00x gain",
        xy=(100.0, y_hi_100), xytext=(8.5, 0.16),
        fontsize=6.9, color=TEAL, ha="center",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8, shrinkA=3, shrinkB=3),
    )

    ax.set_xlim(0.05, 1000.0)
    ax.set_ylim(2.2e-3, 1.65)
    ax.set_xlabel(r"Harmonic drainage number, $\Omega_h = \omega L_R^2 / (2\alpha_{h0})$")
    ax.set_ylabel(r"Safe wellhead amplitude, $\Pi_{A,\mathrm{well}}$")
    ax.legend(
        loc="upper left", frameon=False, fontsize=7.2,
        handlelength=1.45, handletextpad=0.30, labelspacing=0.18,
    )

    # Panel (c): Slow-passage permeability-ratcheting evolution vs cycle count N
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    traj = _compute_slow_passage_trajectory(Pi_A_well=0.010160368, law="aging", n_pts=32)
    N_t = traj["N"]
    rho_t = traj["rho"]
    lam_t = traj["Lambda"]
    rk_t = traj["Rk"]
    ncrit_val = float(traj["N_crit"])

    ax.axhline(1.0, color=CRIMSON, ls=":", lw=0.95, zorder=1)
    ax.axvline(ncrit_val, color=DARK_GRAY, ls="--", lw=1.0, zorder=1)

    l1, = ax.plot(N_t, rho_t, color=TEAL, lw=1.75, label=r"Floquet $\rho_{\max}(\bar{\delta})$")
    l2, = ax.plot(N_t, lam_t, color=BLUE, lw=1.50, ls="-.", label=r"Patch $\Lambda_{\mathrm{patch}}(\bar{\delta})$")
    ax.scatter([ncrit_val], [1.0], s=32, color=CRIMSON, zorder=6)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AMBER)
    ax_r.tick_params(axis="y", colors=AMBER, labelsize=7.3)
    ax_r.set_ylabel(r"Permeability ratio, $k(\bar{\delta}) / k_0$", color=AMBER)

    l3, = ax_r.plot(N_t, rk_t, color=AMBER, ls="--", lw=1.55, label=r"Permeability $k/k_0$")
    ax_r.set_ylim(0.0, 26.0)

    ax.set_xlim(0.0, ncrit_val * 1.18)
    ax.set_ylim(0.22, 1.62)
    ax.set_xlabel("Injection cycle count, $N$")
    ax.set_ylabel(r"Floquet $\rho_{\max}$ & patch ratio $\Lambda_{\mathrm{patch}}$")

    ax.text(ncrit_val - 0.35, 0.28, rf"$N_{{\mathrm{{crit}}}} = {ncrit_val:.2f}$",
            fontsize=7.2, color=DARK_GRAY, ha="right", va="bottom")
    # Place instability threshold label in open corridor right of crossing
    ax.text(10.1, 1.03, r"$\rho_{\max}=1$", fontsize=7.2, color=CRIMSON, ha="right", va="bottom")

    ax.legend(
        handles=[l1, l2, l3],
        loc="upper left", frameon=False, fontsize=7.2,
        handlelength=1.45, handletextpad=0.30, labelspacing=0.18,
    )

    # Panel (d): Contiguous Regime IV N_crit(Pi_A) & Slip Arnold tongue / island
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    pa = t2["ratchet_PiA_grid"]
    nc_ag = t2["ratchet_Ncrit_aging"]
    nc_sl = t2["ratchet_Ncrit_slip"]
    rc_ag = t2["ratchet_regime_code_aging"]
    rc_sl = t2["ratchet_regime_code_slip"]

    ax.axvspan(0.0014, 0.00344, color=TEAL_LIGHT, alpha=0.45, lw=0, zorder=0)
    ax.axvspan(0.0267, 0.175, color=CRIMSON_LIGHT, alpha=0.50, lw=0, zorder=0)

    m_ag_prim = (rc_ag == 4) & (pa < 0.03)
    m_sl_prim = (rc_sl == 4) & (pa < 0.03)
    m_sl_isl = (rc_sl == 4) & (pa > 0.15)

    ax.loglog(pa[m_ag_prim], nc_ag[m_ag_prim], color=TEAL, ls="-", lw=1.70,
              marker="o", ms=3.5, label="Aging Regime IV")
    ax.loglog(pa[m_sl_prim], nc_sl[m_sl_prim], color=BLUE, ls="--", lw=1.50,
              marker="s", ms=3.3, markerfacecolor="#FFFFFF", markeredgewidth=1.1, label="Slip Regime IV")
    ax.loglog(pa[m_sl_isl], nc_sl[m_sl_isl], color=AMBER, ls="none",
              marker="D", ms=5.5, markeredgecolor=DARK_GRAY, markeredgewidth=0.7,
              label="Slip island", zorder=6)

    # Centered inside Regime II band (rotated 90 deg to clear borders)
    ax.text(0.0022, 1.5, "Regime II (safe)", fontsize=6.8, color=TEAL,
            ha="center", va="center", rotation=90)
    ax.text(0.072, 3.6, "Regime III\n2:1 Arnold tongue\n" + r"($N_{\mathrm{crit}}=0$)",
            fontsize=7.2, color=CRIMSON, ha="center", va="center")
    ax.annotate(
        "Re-entrant\n" + r"$N=31.4$",
        xy=(0.20, 31.38), xytext=(0.078, 48.0),
        fontsize=6.8, color=AMBER, ha="center",
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.85, shrinkA=3, shrinkB=4),
    )

    ax.set_xlim(0.0014, 0.30)
    ax.set_ylim(0.055, 190.0)
    ax.set_xlabel(r"Wellhead forcing amplitude, $\Pi_A$")
    ax.set_ylabel(r"Critical cycle count, $N_{\mathrm{crit}}$")
    # Put legend inside Regime III band (away from x=0.175 right edge)
    ax.legend(
        loc="lower right", frameon=False, fontsize=6.5,
        handlelength=1.35, handletextpad=0.28, labelspacing=0.18,
        bbox_to_anchor=(0.89, 0.02),
    )

    save_figure(fig, "fig3_cyclic_floquet_ratcheting")


if __name__ == "__main__":
    main()

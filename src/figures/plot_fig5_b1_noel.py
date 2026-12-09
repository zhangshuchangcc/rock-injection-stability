#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 6 (B1): cyclic sandstone calibration, hold-out trajectories, and model comparison."""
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

    b1_j = json.loads((RESULTS_DIR / "experiments" / "b1_results.json").read_text(encoding="utf-8"))
    b1_npz = np.load(RESULTS_DIR / "experiments" / "b1_arrays.npz")

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, wspace=0.09, hspace=0.11)

    # Panel (a): Independent velocity-stepping RSF calibration (Figure 6)
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    cal = b1_j["calibration_locked"]
    V10 = np.array(cal["V10_mm_s"])
    ab10 = np.array(cal["ab10"]) * 1e3
    V1 = np.array(cal["V1_mm_s"])
    ab1 = np.array(cal["ab1"]) * 1e3
    dc1 = np.array(cal["dc1_um"])

    v_line = np.geomspace(1.0e-5, 4.5e-3, 80)
    ab_fit = (cal["ab_slope_lnV_Pf10"] * np.log(v_line) + cal["ab_intercept_Pf10"]) * 1e3
    dc_fit = cal["dc_readme_slope_um"] * np.log(v_line) + cal["dc_readme_intercept_um"]

    ax.axhline(0.0, color=MID_GRAY, ls=":", lw=0.9, zorder=1)
    l1 = ax.scatter(V10, ab10, s=26, color=TEAL, marker="o", edgecolor="#FFFFFF", lw=0.45,
                    zorder=5, label="(a-b), Pf=10 MPa")
    l2 = ax.scatter(V1, ab1, s=26, facecolor="#FFFFFF", edgecolor=BLUE, marker="s", lw=1.1,
                    zorder=5, label="(a-b), Pf=1 MPa")
    l3, = ax.semilogx(v_line, ab_fit, color=TEAL, ls="-", lw=1.50, label="Locked fit (Pf=10)")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(AMBER)
    ax_r.tick_params(axis="y", colors=AMBER, labelsize=7.3)
    ax_r.set_ylabel(r"Critical slip distance, $D_c$ ($\mu$m)", color=AMBER)

    l4 = ax_r.scatter(V1, dc1, s=24, color=AMBER, marker="^", zorder=4, label="Dc (Pf=1 MPa)")
    l5, = ax_r.semilogx(v_line, dc_fit, color=AMBER, ls="--", lw=1.25, label="Locked Dc(V)")
    # Push right axis baseline lower so Dc line stays strictly ABOVE lower-left legend
    ax_r.set_ylim(-2.6, 7.2)
    ax_r.set_yticks([0, 2, 4, 6])

    ax.text(1.3e-5, 1.85, "VS", fontsize=6.8, color=MID_GRAY, ha="left", va="bottom")
    ax.text(1.3e-5, -1.35, "VW", fontsize=6.8, color=MID_GRAY, ha="left", va="top")

    ax.set_xscale("log")
    ax.set_xlim(8.0e-6, 5.5e-3)
    ax.set_ylim(-14.2, 3.2)
    ax.set_yticks([-12, -8, -4, 0, 2])
    ax.set_xlabel("Fault slip velocity, $V$ (mm/s)")
    ax.set_ylabel(r"Friction rate parameter, $(a-b)\times 10^3$")
    ax.legend(
        handles=[l1, l2, l3, l4, l5],
        loc="lower left", ncol=2, frameon=False, fontsize=6.3,
        handlelength=1.25, handletextpad=0.28, columnspacing=0.50, labelspacing=0.18,
    )

    # Panel (b): Observed vs blind-predicted cyclic stress trajectories
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    obs_specs = [
        ("Pc45_A0_v1e-4", DARK_GRAY,   "-",  1.15, "45 MPa, A=0"),
        ("Pc45_A4_v1e-4", BLUE,    "--", 1.15, "45 MPa, A=4"),
        ("Pc45_A8_v1e-4", CRIMSON, "-",  1.30, "45 MPa, A=8"),
        ("Pc30_A0_v1e-4", LIGHT_GRAY,  "-",  1.10, "30 MPa, A=0"),
        ("Pc30_A1_v1e-4", MID_GRAY,    ":",  1.15, "30 MPa, A=1"),
        ("Pc30_A4_v1e-4", AMBER,   "-.", 1.15, "30 MPa, A=4"),
        ("Pc30_A8_v1e-4", TEAL,    "-",  1.35, "30 MPa, A=8"),
    ]
    for nm, col, ls, lw, lbl in obs_specs:
        ax.plot(b1_npz[f"{nm}_u"], b1_npz[f"{nm}_s"], color=col, ls=ls, lw=lw, label=lbl, alpha=0.92)

    ax.set_xlim(0.0, 5.25)
    ax.set_ylim(-25.0, 340.0)
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlabel("Axial displacement, $u$ (mm)")
    ax.set_ylabel(r"Effective axial stress, $\sigma_1 - P_f$ (MPa)")
    ax.legend(
        loc="lower right", ncol=2, frameon=False, fontsize=6.1,
        handlelength=1.20, handletextpad=0.25, columnspacing=0.45, labelspacing=0.16,
    )

    # Placed in the open upper-left region above the observed Pc=45 curves
    ax_in = ax.inset_axes([0.15, 0.69, 0.42, 0.29])
    ax_in.set_facecolor("#FFFFFF")
    for sp_name in ("top", "right"):
        ax_in.spines[sp_name].set_visible(False)

    sim_specs = [
        ("Pc45_A0_v1e-4", DARK_GRAY,   "-",  0.95),
        ("Pc45_A8_v1e-4", CRIMSON, "-",  1.15),
        ("Pc30_A0_v1e-4", LIGHT_GRAY,  "-",  0.95),
        ("Pc30_A1_v1e-4", MID_GRAY,    ":",  0.95),
        ("Pc30_A4_v1e-4", AMBER,   "-.", 1.00),
        ("Pc30_A8_v1e-4", TEAL,    "-",  1.20),
    ]
    for nm, col, ls, lw in sim_specs:
        t_raw = b1_npz[f"Prop_Aging_LD005_DrainedFB_{nm}_t"]
        t_s = (t_raw - t_raw[0]) / 102.0
        ds_s = b1_npz[f"Prop_Aging_LD005_DrainedFB_{nm}_dsig"]
        ax_in.plot(t_s, ds_s, color=col, ls=ls, lw=lw)

    ax_in.set_xlim(0.0, 3.7)
    ax_in.set_ylim(30.0, 124.0)
    ax_in.set_xticks([0, 1, 2, 3])
    ax_in.set_yticks([40, 80, 120])
    ax_in.tick_params(labelsize=6.3, length=2.0, pad=1.2)
    ax_in.set_xlabel("Blind cycles (t/T)", fontsize=6.4, labelpad=1.0)
    ax_in.set_ylabel("Pred. (MPa)", fontsize=6.4, labelpad=1.0)

    # Panel (c): Stick-slip circular phase-locking distribution (T = 102 s)
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    t30 = b1_npz["obs_phase_Pc30_A8_v1e-4_t"]
    c30 = b1_npz["obs_phase_Pc30_A8_v1e-4_c"]
    p30 = c30 / np.sum(c30)

    t45 = b1_npz["obs_phase_Pc45_A8_v1e-4_t"]
    c45 = b1_npz["obs_phase_Pc45_A8_v1e-4_c"]
    p45 = c45 / np.sum(c45)

    ax.bar(t30, p30, width=1.15, color=PALE_GRAY, edgecolor=DARK_GRAY, lw=0.65,
           zorder=2, label="Obs. Pc=30, A=8 (n=79)")
    ax.bar(t45, p45, width=1.15, facecolor="none", edgecolor=BLUE, lw=0.95, ls="--",
           zorder=3, label="Obs. Pc=45, A=8 (n=23)")

    def _pc30_a8(mkey: str) -> dict:
        return next(p for p in b1_j["models"][mkey]["per_run"] if p["name"] == "Pc30_A8_v1e-4")

    m_slip = _pc30_a8("Proposed_Coupled_Slip_LD008_DrainedFB")["phase_mean_pred_s"]
    m_ag05 = _pc30_a8("Proposed_Coupled_Aging_LD005_DrainedFB")["phase_mean_pred_s"]
    m_obs = _pc30_a8("Proposed_Coupled_Aging_LD005_DrainedFB")["phase_mean_obs_s"]

    ax.axvline(m_obs,  color=INK,  ls="-",  lw=1.25, zorder=4, label=f"Obs. mean ({m_obs:.1f} s)")
    ax.axvline(m_slip, color=TEAL,  ls="--", lw=1.40, zorder=5, label=f"Prop. Slip 0.08 ({m_slip:.1f} s)")
    ax.axvline(m_ag05, color=AMBER, ls="-.", lw=1.40, zorder=5, label=f"Prop. Aging 0.05 ({m_ag05:.1f} s)")

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_color(MID_GRAY)
    ax_r.tick_params(axis="y", colors=MID_GRAY, labelsize=7.3)
    ax_r.set_ylabel(r"Pore pressure, $P_f(t)$ (MPa)", color=MID_GRAY)

    t_wave = np.linspace(0.0, 102.0, 200)
    pf_wave = 10.0 + 8.0 * np.sin(2.0 * np.pi * t_wave / 102.0)
    ax_r.plot(t_wave, pf_wave, color=LIGHT_GRAY, ls=":", lw=1.25, zorder=1)
    ax_r.set_ylim(0.0, 22.5)
    ax_r.set_yticks([2, 10, 18])

    ax.set_xlim(0.0, 102.0)
    ax.set_ylim(0.0, 0.43)
    ax.set_xticks([0, 25.5, 51, 76.5, 102])
    ax.set_xticklabels(["0", "25.5", "51", "76.5", "102"])
    ax.set_xlabel(r"Phase within oscillation cycle, $t_{\mathrm{cyc}}$ (s)")
    ax.set_ylabel("Event fraction per bin")
    ax.legend(
        loc="upper right", frameon=False, fontsize=6.4,
        handlelength=1.35, handletextpad=0.30, labelspacing=0.20,
    )

    # Panel (d): model comparison (AIC, smooth C^1 formulation)
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    mods = b1_j["models"]
    spec_m = [
        ("Ruina1983_SegallRice1995_0D_SS",           "Ruina–SR95"),
        ("Proposed_Coupled_Aging_LD008_DrainedFB",   r"Prop. Aging $\alpha_{\mathrm{LD}}=0.08$"),
        ("Zhang2024_0D_Aging_NoGamma_NoLD",          "Zhang 2024 0D"),
        ("Proposed_Coupled_Slip_LD008_DrainedFB",    r"Prop. Slip $\alpha_{\mathrm{LD}}=0.08$"),
        ("Proposed_Coupled_Aging_LD005_DrainedFB",   r"Prop. Aging $\alpha_{\mathrm{LD}}=0.05$"),
        ("MercuriRudnicki2026_TriaxialSlip_Fig6RSF", "MR26 V-dep. RSF"),
        ("MercuriRudnicki2026_dydtAC_ConstRSF",      "MR26 Const RSF"),
    ]
    # Sort dynamically by descending AIC (lowest/best AIC at top)
    order_m = sorted(
        [(k, f"{lbl} (k={mods[k]['k_params']})") for k, lbl in spec_m if k in mods],
        key=lambda item: mods[item[0]]["AIC"],
        reverse=True,
    )
    lbls = [x[1] for x in order_m]
    aics = [mods[k]["AIC"] for k, _ in order_m]
    ph_errs = [mods[k]["mean_phase_err_s"] for k, _ in order_m]
    rmses = [mods[k]["rmse_dSig_MPa"] for k, _ in order_m]

    primary_i = next(i for i, (k, _) in enumerate(order_m) if k == "Proposed_Coupled_Aging_LD005_DrainedFB")
    mr_i = next(i for i, (k, _) in enumerate(order_m) if k == "MercuriRudnicki2026_TriaxialSlip_Fig6RSF")
    sl_i = next(i for i, (k, _) in enumerate(order_m) if k == "Proposed_Coupled_Slip_LD008_DrainedFB")
    cols = bar_colors(
        n_bars=len(order_m), primary_idx=primary_i, secondary_idx=mr_i,
        primary_color=TEAL, base_color=LIGHT_GRAY, secondary_color="#475569",
    )
    cols[sl_i] = "#64748B"

    ym = np.arange(len(order_m))
    ax.barh(ym, aics, height=0.60, color=cols, edgecolor="none", zorder=3)

    for yi, (aic_v, ph_v, rms_v, (mk, _)) in enumerate(zip(aics, ph_errs, rmses, order_m)):
        if mk == "Proposed_Coupled_Aging_LD005_DrainedFB":
            txt = f"{aic_v:.2f} (RMSE {rms_v:.2f})"
            ax.text(aic_v + 1.2, yi, txt, va="center", ha="left", fontsize=6.3, color=TEAL, fontweight="bold")
        elif mk == "Proposed_Coupled_Slip_LD008_DrainedFB":
            txt = f"{aic_v:.2f} (Ph {ph_v:.2f} s)"
            ax.text(aic_v + 1.2, yi, txt, va="center", ha="left", fontsize=6.3, color=DARK_GRAY)
        elif mk == "Proposed_Coupled_Aging_LD008_DrainedFB":
            txt = f"{aic_v:.1f} (damped)"
            ax.text(aic_v + 1.2, yi, txt, va="center", ha="left", fontsize=6.2, color=MID_GRAY)
        elif mk in ("MercuriRudnicki2026_dydtAC_ConstRSF", "MercuriRudnicki2026_TriaxialSlip_Fig6RSF"):
            txt = f"{aic_v:.2f} (Ph {ph_v:.2f} s)"
            ax.text(aic_v + 1.2, yi, txt, va="center", ha="left", fontsize=6.3, color=DARK_GRAY)
        else:
            txt = f"{aic_v:.1f}"
            ax.text(aic_v + 1.2, yi, txt, va="center", ha="left", fontsize=6.3, color=INK)

    ax.set_yticks(ym)
    ax.set_yticklabels(lbls, fontsize=7.2)
    ax.set_xlim(0.0, max(86.0, max(aics) * 1.55))
    ax.set_ylim(-0.6, len(order_m) - 0.35)
    ax.set_xlabel("Model selection criterion, AIC (lower is better)")

    save_figure(fig, "fig5_b1_noel_cyclic")


if __name__ == "__main__":
    main()

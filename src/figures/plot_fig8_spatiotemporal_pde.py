#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot Figure 5: 1D BIEM-FVM space-time evolution across Regimes II, III, IV, and post-shut-in runaway."""
from __future__ import annotations

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from _common_style import (
    RESULTS_DIR,
    AMBER,
    apply_plot_style,
    figure_size_mm,
    add_panel_tag,
    save_figure,
)


def _resample_uniform_time(
    t: np.ndarray,
    arr: np.ndarray,
    n_t: int = 260,
    t_min: float | None = None,
    t_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate non-uniform ODE output snapshots onto a smooth uniform time grid."""
    lo = float(t[0]) if t_min is None else t_min
    hi = float(t[-1]) if t_max is None else t_max
    t_u = np.linspace(lo, hi, n_t)
    t_clean, uniq_idx = np.unique(t, return_index=True)
    arr_clean = arr[uniq_idx]
    out = np.empty((n_t, arr_clean.shape[1]), dtype=float)
    for j in range(arr_clean.shape[1]):
        out[:, j] = np.interp(t_u, t_clean, arr_clean[:, j])
    return t_u, out


def _box_text(ax, x, y, text, *, color="#0F172A", ha="left", va="top", fontsize=7.2, bg_alpha=0.90):
    ax.text(
        x, y, text,
        fontsize=fontsize, color=color, ha=ha, va=va,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="none", alpha=bg_alpha),
        zorder=8,
    )


def main() -> None:
    apply_plot_style()

    npz = np.load(RESULTS_DIR / "pde" / "flagship_spatiotemporal_fields.npz")
    v5_meta = {
        r["tag"]: r
        for r in json.loads((RESULTS_DIR / "pde" / "v5_stress_tests.json").read_text(encoding="utf-8"))["runs"]
    }

    V0 = 1.0e-6
    T_cyc = 2.0 * np.pi / (0.90 * 1.0e-6 / 1.0e-4)  # 698.1317 s

    fig, axes = plt.subplots(
        2, 2,
        figsize=figure_size_mm(178.0, 126.0),
        layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, wspace=0.07, hspace=0.10)

    cmap = "viridis"
    norm = Normalize(vmin=-4.0, vmax=4.8)

    # Panel (a): Regime II -- dilatancy-arrested cyclic cadence
    ax = axes[0, 0]
    add_panel_tag(ax, "a")

    t2 = npz["flagship_regime_II__t"]
    x2 = npz["flagship_regime_II__x"]
    V2 = npz["flagship_regime_II__V"]
    p2 = npz["flagship_regime_II__p"]
    p0_2 = float(p2[0, -1])

    m_x2 = np.abs(x2) <= 45.0
    x2s = x2[m_x2]
    tu2, V2u = _resample_uniform_time(t2 / T_cyc, V2[:, m_x2], n_t=280)
    _, dp2u = _resample_uniform_time(t2 / T_cyc, (p2[:, m_x2] - p0_2) / 1e6, n_t=280)
    lv2 = np.log10(np.maximum(V2u, 1e-16) / V0)

    pcm = ax.pcolormesh(tu2, x2s, lv2.T, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.contour(tu2, x2s, dp2u.T, levels=[1.0], colors=["#E0F2FE"], linewidths=0.85, linestyles="--", zorder=4)
    for xb in (-25.0, 25.0):
        ax.axhline(xb, color="#CBD5E1", ls=":", lw=0.75, alpha=0.85, zorder=3)

    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-45.0, 45.0)
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel(r"Injection cycles, $N = t / T_{\mathrm{cyc}}$")
    ax.set_ylabel(r"Along-fault position, $x$ (m)")
    ax.set_title("Regime II: dilatancy-arrested cyclic cadence", fontsize=7.6, pad=4)

    _box_text(
        ax, 9.72, 42.0,
        r"$R_k = 1$, $V_{\mathrm{pk}} = 1.54 \times 10^{-4}\ \mathrm{m/s}$" + "\nBounded across 10 cycles",
        ha="right", va="top",
    )
    _box_text(ax, 0.30, -41.5, r"--- $\Delta p = 1$ MPa front", color="#0369A1", ha="left", va="bottom")

    # Panel (b): Regime III -- immediate monotonic injection runaway
    ax = axes[0, 1]
    add_panel_tag(ax, "b")

    t3 = npz["flagship_regime_III__t"]
    x3 = npz["flagship_regime_III__x"]
    V3 = npz["flagship_regime_III__V"]
    k3 = npz["flagship_regime_III__k"]
    p3 = npz["flagship_regime_III__p"]
    k0_3 = float(k3[0, 0])
    p0_3 = float(p3[0, -1])
    t_nuc_3 = float(v5_meta["flagship_regime_III"]["t_nuc"])

    m_x3 = np.abs(x3) <= 55.0
    x3s = x3[m_x3]
    tu3, V3u = _resample_uniform_time(t3, V3[:, m_x3], n_t=300, t_min=100.0, t_max=350.0)
    _, k3u = _resample_uniform_time(t3, k3[:, m_x3] / k0_3, n_t=300, t_min=100.0, t_max=350.0)
    _, dp3u = _resample_uniform_time(t3, (p3[:, m_x3] - p0_3) / 1e6, n_t=300, t_min=100.0, t_max=350.0)
    lv3 = np.log10(np.maximum(V3u, 1e-16) / V0)

    ax.pcolormesh(tu3, x3s, lv3.T, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.contour(tu3, x3s, k3u.T, levels=[5.0, 15.0], colors=["#FDE68A", "#F59E0B"], linewidths=[0.95, 1.15], zorder=5)
    ax.contour(tu3, x3s, dp3u.T, levels=[2.0], colors=["#E0F2FE"], linewidths=0.85, linestyles="--", zorder=4)
    ax.axvline(t_nuc_3, color="#FFFFFF", ls=":", lw=1.0, zorder=6)

    ax.set_xlim(100.0, 350.0)
    ax.set_ylim(-55.0, 55.0)
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel(r"Injection time, $t$ (s)")
    ax.set_ylabel(r"Along-fault position, $x$ (m)")
    ax.set_title("Regime III: immediate monotonic runaway", fontsize=7.6, pad=4)

    # Left of t_nuc = 278.1 s vertical dotted line
    _box_text(
        ax, 105.0, 51.0,
        r"$t_{\mathrm{nuc}} = 278.1\ \mathrm{s}$, $V_{\mathrm{pk}} = 7.39 \times 10^{-2}\ \mathrm{m/s}$",
        ha="left", va="top",
    )
    _box_text(
        ax, 105.0, -50.5,
        r"$k/k_0 = 5, 15$; $\Delta p = 2$ MPa",
        color=AMBER, ha="left", va="bottom",
    )

    # Panel (c): Regime IV -- multi-cycle permeability-ratcheting runaway
    ax = axes[1, 0]
    add_panel_tag(ax, "c")

    t4 = npz["flagship_regime_IV__t"]
    x4 = npz["flagship_regime_IV__x"]
    V4 = npz["flagship_regime_IV__V"]
    k4 = npz["flagship_regime_IV__k"]
    p4 = npz["flagship_regime_IV__p"]
    k0_4 = float(k4[0, 0])
    p0_4 = float(p4[0, -1])
    N_crit_4 = float(v5_meta["flagship_regime_IV"]["t_nuc"]) / T_cyc

    m_x4 = np.abs(x4) <= 65.0
    x4s = x4[m_x4]
    tu4, V4u = _resample_uniform_time(t4 / T_cyc, V4[:, m_x4], n_t=300)
    _, k4u = _resample_uniform_time(t4 / T_cyc, k4[:, m_x4] / k0_4, n_t=300)
    _, dp4u = _resample_uniform_time(t4 / T_cyc, (p4[:, m_x4] - p0_4) / 1e6, n_t=300)
    lv4 = np.log10(np.maximum(V4u, 1e-16) / V0)

    ax.pcolormesh(tu4, x4s, lv4.T, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.contour(tu4, x4s, k4u.T, levels=[15.0, 20.0], colors=["#F59E0B", "#FCA5A5"], linewidths=[1.05, 1.15], zorder=5)
    ax.contour(tu4, x4s, dp4u.T, levels=[1.0], colors=["#E0F2FE"], linewidths=0.80, linestyles="--", zorder=4)
    ax.axvline(N_crit_4, color="#FFFFFF", ls=":", lw=1.0, zorder=6)

    ax.set_xlim(0.0, 5.35)
    ax.set_ylim(-65.0, 65.0)
    ax.set_yticks([-60, -30, 0, 30, 60])
    ax.set_xlabel(r"Injection cycles, $N = t / T_{\mathrm{cyc}}$")
    ax.set_ylabel(r"Along-fault position, $x$ (m)")
    ax.set_title("Regime IV: multi-cycle permeability ratcheting", fontsize=7.6, pad=4)

    # Positioned above Cycle 1-3 contour lobes (y >= 46)
    _box_text(
        ax, 0.45, 63.0,
        r"$R_k = 30$, $N_{\mathrm{crit}} = 5.22$, $k/k_0 \to 21.3\times$",
        ha="left", va="top",
    )
    _box_text(
        ax, 0.45, -61.5,
        r"$k/k_0 = 15, 20$ contours",
        color=AMBER, ha="left", va="bottom",
    )

    # Panel (d): Post-shut-in delayed runaway (+84.3 s after shut-in)
    ax = axes[1, 1]
    add_panel_tag(ax, "d")

    t5 = npz["v5c_shutin_postrunaway__t"]
    x5 = npz["v5c_shutin_postrunaway__x"]
    V5 = npz["v5c_shutin_postrunaway__V"]
    k5 = npz["v5c_shutin_postrunaway__k"]
    p5 = npz["v5c_shutin_postrunaway__p"]
    k0_5 = float(k5[0, 0])
    p0_5 = float(p5[0, -1])
    t_si = float(v5_meta["v5c_shutin_postrunaway"]["t_shutin"])
    t_nuc_5 = float(v5_meta["v5c_shutin_postrunaway"]["t_nuc"])

    tu5, V5u = _resample_uniform_time(t5, V5, n_t=300)
    _, k5u = _resample_uniform_time(t5, k5 / k0_5, n_t=300)
    _, dp5u = _resample_uniform_time(t5, (p5 - p0_5) / 1e6, n_t=300)
    lv5 = np.log10(np.maximum(V5u, 1e-16) / V0)

    ax.pcolormesh(tu5, x5, lv5.T, cmap=cmap, norm=norm, shading="auto", rasterized=True)
    ax.contour(tu5, x5, k5u.T, levels=[40.0], colors=["#F59E0B"], linewidths=[1.15], zorder=5)
    ax.contour(tu5, x5, dp5u.T, levels=[1.0], colors=["#E0F2FE"], linewidths=0.95, linestyles="--", zorder=4)
    ax.axvline(t_si, color="#FFFFFF", ls="--", lw=1.25, zorder=6)
    ax.axvline(t_nuc_5, color="#FCA5A5", ls=":", lw=1.0, zorder=6)

    ax.set_xlim(0.0, 108.0)
    ax.set_ylim(-42.5, 42.5)
    ax.set_yticks([-40, -20, 0, 20, 40])
    ax.set_xlabel(r"Elapsed time, $t$ (s)")
    ax.set_ylabel(r"Along-fault position, $x$ (m)")
    ax.set_title("Post-shut-in delayed runaway (+84.3 s)", fontsize=7.6, pad=4)

    # Placed inside contour-free regions:
    # (1) Inside quiescent shut-in core (t in [30, 96], |x| < 8)
    # (2) Above k/k0=40 contour in upper-center-left (t in [25, 76], y in [34, 41.5])
    _box_text(
        ax, 63.0, 0.0,
        r"Shut-in $t_{\mathrm{si}} = 21.5\ \mathrm{s}$ ($\Delta p_{\mathrm{well}}$ -85.5%)" + "\n" + r"Delayed $t_{\mathrm{nuc}} = 105.8\ \mathrm{s}$",
        ha="center", va="center",
    )
    _box_text(
        ax, 25.0, -39.0,
        r"$k/k_0 = 40\times$ (amber); $\Delta p = 1$ MPa",
        color=AMBER, ha="left", va="bottom",
    )

    cbar = fig.colorbar(
        pcm, ax=axes, location="right", shrink=0.88, aspect=30, pad=0.025,
    )
    cbar.set_label(r"Normalized slip rate, $\log_{10}(V / V_0)$", fontsize=7.6)
    cbar.ax.tick_params(labelsize=7.1)
    cbar.set_ticks([-4, -2, 0, 2, 4])

    save_figure(fig, "fig8_pde_spatiotemporal_regimes")


if __name__ == "__main__":
    main()

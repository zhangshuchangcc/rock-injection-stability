"""Render the 3D cutaway fault-zone pressure field for Figure 1 using PyVista."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = Path(os.environ.get("ROCK_RESULTS_DIR", str(PROJECT_ROOT / "results")))
OUTPUT_DIR = Path(os.environ.get("ROCK_FIGURE_DIR", str(PROJECT_ROOT / "figures")))
NPZ_PATH = INPUT_DIR / "pde" / "flagship_spatiotemporal_fields.npz"
OUT_PNG = OUTPUT_DIR / "fig1a_field.png"

def _circle_curve(radius: float, z_val: float, *, y_max: float = 0.0, x_max: float = 19.5, n_pts: int = 180) -> pv.PolyData:
    """Create a 3D circular/semi-circular contour ribbon lying on the exposed fault shelf."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts)
    xs = radius * np.cos(theta)
    ys = radius * np.sin(theta)
    # Keep only the exposed portion (y <= y_max and x <= x_max)
    mask = (ys <= y_max + 0.15) & (xs <= x_max + 0.15)
    idx = np.where(mask)[0]
    if len(idx) < 4:
        return pv.PolyData()
    # Find contiguous arc (handle wrap-around around 0/2pi by sorting angle in [-pi, pi])
    ang = np.arctan2(ys[mask], xs[mask])
    order = np.argsort(ang)
    pts = np.column_stack([xs[mask][order], ys[mask][order], np.full(len(order), z_val)])
    return pv.lines_from_points(pts, close=False)


def main() -> None:
    pv.OFF_SCREEN = True

    # 1. Load PDE spatial profiles from saved NPZ (v5c_shutin_postrunaway, i=60, t=19.15 s)
    #    This snapshot simultaneously exhibits:
    #      - Central overpressure plume dp(0) = +6.82 MPa
    #      - Slip-enhanced permeability corridor k/k0 up to 50.3x across |x| <= 19.5 m
    #      - Dilatant suction braking halo dp_min = -1.64 MPa at |x| ~ 14-19 m ahead of the pressurized core
    npz = np.load(NPZ_PATH)
    x_pde = npz["v5c_shutin_postrunaway__x"]
    p_pde = npz["v5c_shutin_postrunaway__p"]
    k_pde = npz["v5c_shutin_postrunaway__k"]
    phi_pde = npz["v5c_shutin_postrunaway__phi_pl"]
    p0 = float(p_pde[0, -1])
    k0 = float(k_pde[0, 0])

    i_snap = 60
    dp_1d_mpa = (p_pde[i_snap] - p0) / 1.0e6
    kr_1d = k_pde[i_snap] / k0
    phi_1d = phi_pde[i_snap]

    # Symmetrize radial profile r >= 0 from the 1D PDE profile
    pos = x_pde >= 0.0
    r_ref = x_pde[pos]
    dp_ref = dp_1d_mpa[pos]
    kr_ref = kr_1d[pos]
    phi_ref = phi_1d[pos]

    # Measure physical contour radii directly from the PDE profiles
    r_k_corridor = float(r_ref[np.where(kr_ref >= 25.0)[0][-1]])       # ~ 18.8 m
    r_suction_in = float(r_ref[np.where(dp_ref <= -0.50)[0][0]])      # ~ 10.7 m
    r_suction_out = float(r_ref[np.where(dp_ref <= -0.50)[0][-1]])    # ~ 20.4 m
    r_skin = float(r_ref[np.where(dp_ref >= 1.50)[0][-1]])            # ~ 6.6 m
    print(
        f"[PDE FIELD] t=19.15s: dp=[{dp_ref.min():.2f}, {dp_ref.max():.2f}] MPa, "
        f"k/k0_max={kr_ref.max():.1f}x, r_skin={r_skin:.1f}m, "
        f"r_suction=[{r_suction_in:.1f}, {r_suction_out:.1f}]m, r_k25={r_k_corridor:.1f}m"
    )

    # 2. Construct 3D layered host-rock block with crisp hexahedral grid & L-shaped quarter cutaway
    #    Domain: x in [-34, 34] m, y in [-26, 26] m, z in [-14, 16] m
    #    Planar fault zone sits horizontally at z = 0 (exposed across the L-cutaway shelf)
    x_blk = np.linspace(-34.0, 34.0, 27)
    y_blk = np.linspace(-26.0, 26.0, 21)
    z_blk = np.linspace(-14.0, 16.0, 17)
    Xb, Yb, Zb = np.meshgrid(x_blk, y_blk, z_blk, indexing="ij")
    rock_grid = pv.StructuredGrid(Xb, Yb, Zb)

    # Geological layering in muted rock-mechanics slate tones
    zc = rock_grid.cell_centers().points[:, 2]
    lith = np.zeros(rock_grid.n_cells, dtype=int)
    lith[zc > -6.5] = 1   # Footwall host rock (medium-light granite/sandstone)
    lith[zc > 0.0] = 2    # Hanging-wall reservoir caprock
    lith[zc > 8.5] = 3    # Upper overburden stratum
    rock_grid.cell_data["lithology"] = lith
    lith_cmap = ListedColormap(["#94A3B8", "#CBD5E1", "#DCE4EE", "#B6C4D4"])

    # L-shaped quarter cutaway removing front-left upper octant (x <= 18, y <= 0, z >= 0)
    # Exposes: (1) full planar fault shelf at z=0 (x in [-34, 18], y in [-26, 0]),
    #          (2) vertical hanging-wall section at y=0 (showing injection borehole entering fault at x=0),
    #          (3) right-side hanging-wall buttress (x in [18, 34]) preserving all 3D block depth
    cut_bounds = (-35.0, 18.0, -27.0, 0.0, 0.0, 17.0)
    rock_cut = rock_grid.clip_box(cut_bounds, invert=True, merge_points=False)

    # 3. High-resolution exposed fault-plane structured mesh mapped with PDE dp(r)
    #    Sits flush on the exposed horizontal cutaway shelf at z = 0.08 m (strictly opaque)
    xf = np.linspace(-33.8, 17.9, 160)
    yf = np.linspace(-25.8, -0.05, 110)
    Xf, Yf = np.meshgrid(xf, yf, indexing="ij")
    Zf = np.full_like(Xf, 0.10)
    Rf = np.sqrt(Xf**2 + (1.12 * Yf) ** 2)  # mild strike-dip anisotropy (1.12) preserving exact radial PDE profile
    dp_fault = np.interp(Rf, r_ref, dp_ref, right=0.0)
    kr_fault = np.interp(Rf, r_ref, kr_ref, right=1.0)
    phi_fault = np.interp(Rf, r_ref, phi_ref, right=0.0)

    fault_surf = pv.StructuredGrid(Xf, Yf, Zf)
    fault_surf["dp_MPa"] = dp_fault.ravel(order="F")
    fault_surf["k_ratio"] = kr_fault.ravel(order="F")
    fault_surf["phi_pl"] = phi_fault.ravel(order="F")

    # Quantile-safe clim (2% to 98.5%) ensuring crisp blue-teal gradient and clear negative suction trough
    vals_dp = fault_surf["dp_MPa"]
    clim_dp = (float(np.percentile(vals_dp, 2.0)), float(np.percentile(vals_dp, 98.5)))
    # Round slightly for clean colorbar labels
    clim_dp = (round(min(clim_dp[0], -1.6), 1), round(max(clim_dp[1], 6.4), 1))

    # Also build a thin opaque fault-core ribbon along the exposed y=0 cut face (z in [-0.75, 0.10])
    # so the finite fault-zone thickness h_f is visually unmistakable in cross-section
    xc_s = np.linspace(-33.8, 17.9, 140)
    zc_s = np.linspace(-0.75, 0.12, 4)
    Xc, Zc = np.meshgrid(xc_s, zc_s, indexing="ij")
    Yc = np.full_like(Xc, -0.02)
    dp_core = np.interp(np.abs(Xc), r_ref, dp_ref, right=0.0)
    core_strip = pv.StructuredGrid(Xc, Yc, Zc)
    core_strip["dp_MPa"] = dp_core.ravel(order="F")

    # 4. Injection borehole (vertical steel casing descending along y = 0, x = 0 into fault z = 0)
    borehole = pv.Cylinder(center=(0.0, 0.0, 10.0), direction=(0.0, 0.0, 1.0), radius=0.95, height=20.0, resolution=36)
    wellhead_collar = pv.Cylinder(center=(0.0, 0.0, 19.6), direction=(0.0, 0.0, 1.0), radius=1.95, height=1.8, resolution=36)
    well_tip = pv.Sphere(radius=1.35, center=(0.0, 0.0, 0.25))

    # 5. Real physical iso-contour ribbons on the exposed fault surface (tubes for crisp visibility at 600 DPI)
    c_skin = _circle_curve(r_skin, 0.22, y_max=-0.1, x_max=17.8)
    c_k_corr = _circle_curve(r_k_corridor, 0.24, y_max=-0.1, x_max=17.8)
    c_suction = _circle_curve(0.5 * (r_suction_in + r_suction_out), 0.23, y_max=-0.1, x_max=17.8)

    # Subtle tectonic shear-slip arrows on top of hanging wall and footwall front face
    arr_hw = pv.Arrow(start=(-14.0, 10.0, 16.6), direction=(1.0, 0.0, 0.0), tip_length=0.28, tip_radius=0.09, shaft_radius=0.032, scale=11.0)
    arr_fw = pv.Arrow(start=(8.0, -26.8, -7.0), direction=(-1.0, 0.0, 0.0), tip_length=0.28, tip_radius=0.09, shaft_radius=0.032, scale=11.0)
    arr_sig = pv.Arrow(start=(26.0, 10.0, 23.2), direction=(0.0, 0.0, -1.0), tip_length=0.30, tip_radius=0.10, shaft_radius=0.036, scale=6.8)

    # 6. Offscreen high-res PyVista render (strictly opacity=1.0, crisp lighting, unclipped 8 corners)
    pl = pv.Plotter(off_screen=True, window_size=(2400, 1800))
    pl.set_background("white")
    pl.enable_anti_aliasing("ssaa")

    # Host rock opaque cutaway with crisp hexahedral mesh lines
    pl.add_mesh(
        rock_cut,
        scalars="lithology",
        cmap=lith_cmap,
        clim=(-0.5, 3.5),
        opacity=1.0,
        show_edges=True,
        edge_color="#64748B",
        line_width=0.65,
        lighting=True,
        ambient=0.44,
        diffuse=0.56,
        specular=0.06,
        show_scalar_bar=False,
    )

    # Exposed fault plane mapped with PDE dp(x, y) in clean perceptual YlGnBu
    # (Vector colorbar with true serif italic math is rendered in build_fig1_svg.py so the 3D block fills Panel a)
    pl.add_mesh(
        fault_surf,
        scalars="dp_MPa",
        cmap="YlGnBu",
        clim=clim_dp,
        opacity=1.0,
        show_edges=False,
        lighting=True,
        smooth_shading=True,
        ambient=0.52,
        diffuse=0.48,
        specular=0.05,
        show_scalar_bar=False,
    )
    pl.add_mesh(
        core_strip,
        scalars="dp_MPa",
        cmap="YlGnBu",
        clim=clim_dp,
        opacity=1.0,
        show_edges=False,
        lighting=False,
        show_scalar_bar=False,
    )

    # Real PDE physical contour rings rendered as crisp 3D tubes
    if c_skin.n_points > 2:
        pl.add_mesh(c_skin.tube(radius=0.22), color="#FFFFFF", opacity=1.0, lighting=False)
    if c_suction.n_points > 2:
        pl.add_mesh(c_suction.tube(radius=0.24), color="#0F766E", opacity=1.0, lighting=False)
    if c_k_corr.n_points > 2:
        pl.add_mesh(c_k_corr.tube(radius=0.28), color="#B45309", opacity=1.0, lighting=False)

    # Dark feature edges on cutaway + full 8-corner outer bounding wireframe
    feat_edges = rock_cut.extract_feature_edges(
        boundary_edges=True, feature_edges=True, manifold_edges=False, feature_angle=35.0
    )
    pl.add_mesh(feat_edges, color="#0F172A", line_width=2.0)
    pl.add_mesh(rock_grid.outline(), color="#475569", line_width=1.4)

    # Borehole & collar
    pl.add_mesh(borehole, color="#334155", opacity=1.0, smooth_shading=True, specular=0.35)
    pl.add_mesh(wellhead_collar, color="#0F172A", opacity=1.0, smooth_shading=True, specular=0.40)
    pl.add_mesh(well_tip, color="#0F766E", opacity=1.0, smooth_shading=True)

    # Tectonic stress / shear arrows
    pl.add_mesh(arr_hw, color="#334155", opacity=1.0, smooth_shading=True)
    pl.add_mesh(arr_fw, color="#334155", opacity=1.0, smooth_shading=True)
    pl.add_mesh(arr_sig, color="#334155", opacity=1.0, smooth_shading=True)

    # Bottom-left XYZ orientation triad tucked near the block corner
    pl.add_axes(line_width=3.5, color="#0F172A", viewport=(0.04, 0.04, 0.22, 0.22))

    focal = np.array([1.5, -1.5, 1.0])
    azimuth, elevation = np.deg2rad([-124.0, 26.0])
    direction = np.array([np.cos(elevation) * np.cos(azimuth),
                          np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    pl.camera_position = [focal + direction * 200.0, focal, (0, 0, 1)]
    pl.reset_camera()
    pl.enable_parallel_projection()
    pl.camera.zoom(0.92)
    frame = pl.screenshot(return_img=True)
    pl.close()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(OUT_PNG, dpi=(600, 600))
    print(f"Saved {OUT_PNG}")

if __name__ == "__main__":
    main()

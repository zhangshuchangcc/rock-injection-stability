# Rock injection stability

Reproduction materials for *Nonlinear Dilatancy–Permeability Bifurcation Theory for Injection-Induced Fault Instability under Monotonic and Cyclic Pressurization*, by Shuchang Zhang and Shaoqi Kong. The code relates injection history, evolving permeability and friction to fault instability. The archive includes the constitutive model, symbolic and numerical stability calculations, a planar boundary-integral/finite-volume solver, an axisymmetric solver, laboratory comparisons, and plotting scripts.

## Installation and first calculation

Run the commands from the repository root using a Python virtual environment. Verification checks were run with Python 3.14, NumPy 2.5.1, SciPy 1.18.0, Numba 0.67.0, SymPy 1.14.0 and Matplotlib 3.11.1. No accelerator, private service or local data directory is required for the following check.

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/verify_reproduction.py
```

The check computes the dry rate-and-state critical stiffness for both state laws and solves the radial elastic-kernel verification. It then recalculates the monotonic stiffness discrepancy and the cyclic threshold counts from the saved individual cases, and checks the archived injection replay. Expected outputs are 0.875 for the dimensionless dry stiffness, approximately 0.469% elastic-kernel error, 1.5735% mean absolute discrepancy over 36 monotonic cases, and 0/12 Aging versus 7/12 Slip cases more than 10% below the linear periodic threshold. The four replay half-lengths are 63.9, 69.3, 75.1 and 81.7 mm.

## Results and independent inputs

| Location | Contents |
| --- | --- |
| `results/theory/` | Dispersion, Floquet and regime-map parameter sweeps, including arrays used in the plots. |
| `results/pde/` | Individual mesh, monotonic, cyclic, geometry and operating-control cases. The compressed 9.8 MB space–time fields provide the profiles used in the numerical-field figures. |
| `results/experiments/` | Derived statistics and model outputs for B1 cyclic sandstone tests, B2 permeability, B3 temperature/roughness tests, and B4 sub-meter fault injection. |
| `results/diagnostics/limit_check_results.json` | Additional physical limit, rate and operating duty-cycle calculations used in the figures. |
| [Laboratory data sources](DATA_SOURCES.md) | Original deposit authors, DOI links, terms, file names and the required local folder layout. |

The workbook time series and plotting arrays that contain measured traces are obtained from the original author deposits. To regenerate them, prepare the inputs described in the data guide and run the four benchmarks. The B4 reader converts the original three experiment sheets to arrays before the forward benchmark starts.

```sh
python src/experiments/benchmark_b1_noel.py
python src/experiments/benchmark_b2_scuderi.py
python src/experiments/benchmark_b3_wang.py
python scripts/prepare_b4.py
python src/experiments/benchmark_b4_ito.py
python src/experiments/scale_analysis.py
```

Regeneration writes into `results/`. Use a fresh copy if you want to preserve the distributed case records for comparison.

## Theory and numerical solvers

```sh
python src/theory/symbolic_derivation.py
python src/theory/monotonic_dispersion.py
python src/theory/cyclic_floquet.py
python src/theory/regime_phase_diagram.py
python -m src.pde.test_local_unit
```

The three theory scripts generate the dispersion sweeps, the periodic-orbit/Floquet results and the regime maps, respectively. The solver test exercises time integration as well as the elastic kernel and requires more time than the first check. The full numerical suites are CPU-intensive. Run them on a suitable multicore machine in this order. The first solves the original verification cases, the next updates the high-permeability V5b case and its summary, and the third performs the signed-error, startup-ramp and long-horizon cyclic tests.

```sh
python -m src.pde.run_verification
python -m src.pde.refine_v5b_rk1000
python -m src.pde.run_cyclic_subcritical
python -m src.diagnostics.limit_checks
```

## Figures

Figure 1 is supplied as an [editable SVG](figures/fig1_mechanism_3d_cutaway.svg) containing the illustrated geometry and the rendered field panel. To redraw its field panel from the archived simulation profile, install the optional libraries with `python -m pip install pyvista pillow` and run `python src/figures/render_fig1_field.py`. The 3D rock cutaway illustrates the simulated 1D profile. The remaining figure scripts write PDF and PNG files under `figures/`. The following order is the published figure numbering; some source file names retain the computational sequence.

| Figure | Plot command |
| --- | --- |
| 2. Monotonic stability | `python src/figures/plot_fig2_dispersion.py` |
| 3. Cyclic stability | `python src/figures/plot_fig3_floquet.py` |
| 4. Regime and solver comparisons | `python src/figures/plot_fig4_regime_pde.py` |
| 5. Space–time PDE fields | `python src/figures/plot_fig8_spatiotemporal_pde.py` |
| 6. B1 laboratory validation | `python src/figures/plot_fig5_b1_noel.py` |
| 7. B2/B3 laboratory validation | `python src/figures/plot_fig6_b2_b3.py` |
| 8. B4 laboratory validation | `python src/figures/plot_fig7_b4.py` |

Figures 2–5 use the distributed author results. Figures 6–8 also use arrays created by the corresponding benchmark scripts from the external measurements. Typography is rendered with Matplotlib's bundled fonts and may differ slightly from the manuscript. Set `ROCK_FIGURE_DIR` to choose an alternative plot destination, and `ROCK_RESULTS_DIR` to plot a different complete set of results.

## Interpreting the comparisons

- In the cyclic sandstone tests, six of the seven held-out runs were unstable. The tested high-sensitivity models detected all six but also triggered on the one stable run.
- The B4 cutoff times are a retrospective, pressure-truncated replay. Confirming the strain minima uses succeeding samples. The four cutoffs refer to one experiment and one observed 80 mm gauge-based half-length.
- The B4 comparisons share the authors' numerical solver. The constant-permeability rate-and-state, constant-friction continuum and lumped spring-slider variants use different physical assumptions. The original formulations of [Sáez and Lecampion](https://doi.org/10.1016/j.jmps.2023.105506) and [Garagash and Germanovich](https://doi.org/10.1029/2012JB009209) include slip weakening. [Dunham](https://doi.org/10.1098/rsta.2023.0255) treats permeability enhancement and dilatancy during fluid-driven aseismic slip.
- The seven-component B4 score assigns a penalty to a missed runaway time, an undefined patch length and the missed regime. Individual time, length and classification errors appear alongside the composite score in `results/experiments/b4_results.json`.

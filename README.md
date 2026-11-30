# Conjugate heat transfer in heterogeneous porous media using MoFA

Python implementation of the Method of Finite Averages (MoFA) for upscaling conjugate heat transfer in heterogeneous porous media. The model describes the evolution of intrinsic fluid and solid temperatures through geometry-dependent closure problems and reconstructs pore-scale temperature fields. Pore-scale direct numerical simulations (DNS) are included for comparison.

Associated manuscript: S. Farhat, D. Bolster and K. Pietrzyk, *Rigorous upscaling of conjugate heat transfer in heterogeneous porous media via the Method of Finite Averages*.

## Getting started

Install the dependencies and launch JupyterLab from the repository directory:

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open [MoFA_CHT.ipynb](MoFA_CHT.ipynb), edit the configuration in Section 1, and run the cells in order. The notebook solves one configurable case, displays the figures inline and saves the numerical results and PNG figures in the selected output directory. Set `RUN_DNS = False` to run MoFA alone.

The default settings correspond to the reference experiment of the manuscript: a 40 × 12 grain-diameter domain, porosity 0.45, averaging regions of side 2 grain diameters, 50 cells per grain diameter, grain-scale Péclet number 10, equal phase properties and perfect thermal contact. The default grid has 1.2 million cells and is intended for research-scale computation.

## Configuration

| Setting | Meaning |
| --- | --- |
| `Lx`, `Ly`, `target_porosity`, `random_seed` | Geometry and packing |
| `averaging_region_width`, `cells_per_grain` | Averaging partition and fine-grid resolution |
| `Pe_grain` | Grain-scale Péclet number, based on maximum pore speed |
| `solid_capacity_ratio`, `solid_conductivity_ratio` | Solid-to-fluid thermal property ratios |
| `contact_mode`, `Bi_Gamma_d0` | Perfect thermal contact or finite interface resistance |
| `fluid_inlet_scale`, `pulse_duration`, `flush_fraction`, `snapshot_fractions` | Inlet history and observation times |
| `RUN_DNS`, `CLOSURE_REGION`, `STATIONS`, `OUTPUT_DIR` | Validation, representative closure maps, observation positions and output directory |

Geometry and flow settings must resolve the pore space and tile the domain into the configured averaging regions. The notebook also exposes grain-size variability, minimum grain clearance, corridor shape, and numerical controls for the reduced ODE and DNS time step. Both methods use the same conservative spatial thermal operator and matched physical inputs. The inlet temperature is prescribed only in the fluid; the solid inlet is insulated. Both phases have zero conductive flux at the outlet, and the transverse boundaries are periodic.

## Repository contents

| File | Purpose |
| --- | --- |
| `MoFA_CHT.ipynb` | Configuration, execution and inline visualization |
| `FORMULATION.md` | Governing equations, scaling, closures and discretization |
| `mofa/geometry.py` | Grain packing and protected flow corridor |
| `mofa/flow.py` | Rasterization, Stokes solver and flow diagnostics |
| `mofa/thermal.py` | Shared thermal operator, scaling, state maps and reduced integration |
| `mofa/upscaling.py` | Offline closure solver, reduced equations and temperature reconstruction |
| `mofa/dns.py` | Full-grid pore-scale thermal simulation |
| `mofa/validation.py` | Matched-result audits, modeling errors and computational costs |
| `mofa/visualization.py` | Scientific figures |
| `mofa/paths.py`, `mofa/io.py` | Output paths and data consistency |

## Using the Python implementation

The numerical modules can also be imported directly without the notebook:

```python
from mofa import (RunPaths, GeometryConfig, FlowConfig, CHTCase,
                  MoFAConfig, DNSConfig, build_geometry, build_flow,
                  solve_closures, solve_mofa, solve_dns)

paths = RunPaths("outputs/reference")
case = CHTCase("reference", "Conjugate heat transfer", Pe_grain=10.0)
cfg = MoFAConfig()

build_geometry(GeometryConfig(), paths)
build_flow(FlowConfig(), paths)
closures = solve_closures(case, cfg, paths)
solution = solve_mofa(closures, cfg)
dns_result = solve_dns(paths, DNSConfig())
```

The offline `closures` object retains the reduced matrices and the constrained sparse solver in memory. It can be reused for another raised-cosine forcing history without repeating the closure problems, provided the geometry, flow, averaging partition, thermal properties and contact law are unchanged. For example:

```python
from dataclasses import replace
new_cfg = replace(cfg, fluid_inlet_scale=0.75)
solution = solve_mofa(closures, new_cfg)
```

The result in the selected directory is replaced by the new run; run the matching DNS again before evaluating errors. Use separate output directories to retain independent configurations. Applicability and numerical-conditioning checks remain active.

## Outputs

The selected output directory contains the geometry, flow, MoFA and optional DNS results as compressed NumPy archives. Static figures are saved in its `figures/` subdirectory. The notebook displays geometry and velocity, representative closure fields, inlet history, pore-scale and regional temperatures, phase-average profiles, and, when DNS is enabled, the matched comparison, LTNE and error histories.

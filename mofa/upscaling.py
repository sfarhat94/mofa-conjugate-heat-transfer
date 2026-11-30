from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, Optional, Tuple
import gc
import json
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from .thermal import (CHTCase, MoFAGrid, validate_case, make_mofa_grid, build_region_map, build_states,
    cell_material_vectors, assemble_cht_operator, operator_conservation_defect,
    inlet_channel_scales, raised_cosine_max_rate, inlet_functions_from_meta,
    integrate_reduced_model, phase_column_averages, capacity_weighted_columns,
    grid_metadata, staircase_interface_length, true_interface_length,
    solid_volume_to_surface, MODULE_VERSION)
from .io import _sha256
from .paths import RunPaths
@dataclass(frozen=True)
class MoFAConfig:
    """Inlet, integration and numerical settings.

    The inlet is a raised-cosine pulse in t/t_a; diffusion times are
    calculated using the saved mean flow and Pe_L.
    """

    fluid_inlet_scale: float = 1.0
    # Raised-cosine inlet pulse in t/t_a, followed by a zero-inlet flush
    # lasting post_inlet_fraction of the pulse duration.
    inlet_duration_crossings: float = 3.5
    post_inlet_fraction: float = 0.5
    observation_crossings: float = 5.25
    # Four matched snapshot times (t/t_a) shared with the DNS.
    snapshot_crossings: Tuple[float, ...] = (1.0, 2.0, 3.0, 5.25)

    # Reduced ODE: fixed-step BDF2 with fixed matrix factorizations (see
    # integrate_reduced_model). BDF2 is second order; use a fixed, conservative resolution per active inlet pulse.
    ode_steps_per_pulse: int = 6000

    # Exact constrained-closure linear algebra.
    discrete_identity_tol: float = 1e-8
    linear_residual_tol: float = 5e-9
    conservation_tol: float = 1e-10


    # Publication figures (the core solver is independent of these toggles).
    # Inlet histories,
    # representative [1]-[4] closure fields, downscaled snapshots, and
    # 1D spatially averaged profiles: capacity-weighted, fluid, and solid.
    make_diagnostic_plots: bool = True

    # Largest acceptable condition number of beta1 (Section 8).
    max_beta1_condition: float = 1e11
    warn_beta1_condition: float = 1e7
    fail_outside_nominal_forcing: bool = True
    block_size: int = 4
    sparse_permc_spec: str = "COLAMD"

    n_save: int = 2000
    figure_dpi: int = 400


    # Fixed temperature scale; closure fields are shown with separate zero-centred scales.
    # Temperature maps use the full 0-to-1 range (0 is blue, 0.5 white, 1 red);
    # signed closure maps are independently centred at zero (white).
    temperature_cmap: str = "cht_blue_white_red"



@dataclass(frozen=True)
class ClosureModel:
    """Reusable in-memory offline solution; includes the sparse factorization."""
    case: CHTCase
    cfg: MoFAConfig
    paths: RunPaths
    timings: dict
    geometry_file: Path
    d0: float
    A_red: np.ndarray
    B_f: np.ndarray
    B_fdot: np.ndarray
    Bi_Gamma_L: float
    Bi_gamma: float
    D_fast: float
    FLOW_FILE: Path
    Pe_B: float
    Pe_f: float
    Pe_grain_mean: float
    Pe_s: float
    alpha_order: float
    alpha_solid_over_fluid: float
    case_region_width_d0: float
    cell_phase: np.ndarray
    cell_storage: np.ndarray
    chi1_selected: dict
    chi2_selected: dict
    chi3: np.ndarray
    chi4: np.ndarray
    closure_checks: list
    closure_max: np.ndarray
    cond_beta1: float
    cond_schur: float
    conservation_defect: float
    contact_area_factor: float
    contact_ordering_ratio: float
    delta_G: float
    epsilon: float
    epsilon0: float
    flow_sha256: str
    geometry_sha256: str
    grid: MoFAGrid
    interface_length_stair: float
    interface_length_true: float
    max_real_eig: float
    mean_ux: float
    omega: float
    r_C: float
    r_K: float
    r_interface: float
    region: np.ndarray
    solve_constrained: Callable
    source_region: int
    st: dict
    state_index: np.ndarray
    state_volume: np.ndarray
    tag: str


def _validate_forcing(cfg):
    if cfg.inlet_duration_crossings <= 0 or cfg.observation_crossings <= 0 or cfg.post_inlet_fraction <= 0:
        raise ValueError("Pulse duration and flush interval must be positive.")
    if cfg.n_save < 2 or cfg.ode_steps_per_pulse < 2:
        raise ValueError("At least two time steps and output times are required.")
    if not np.isclose(cfg.observation_crossings, cfg.inlet_duration_crossings * (1 + cfg.post_inlet_fraction)):
        raise ValueError("Observation time must equal pulse duration times (1 + post_inlet_fraction).")
    times = cfg.snapshot_crossings
    if len(times) != 4 or any(t <= 0 or t > cfg.observation_crossings for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError("Provide four increasing positive snapshot times within the observation interval.")


def _forcing_preflight(case, cfg, width, Lx, d0, mean_ux):
    pe_L = Lx / d0 * case.Pe_grain
    epsilon = width * d0 / Lx
    duration_D = cfg.inlet_duration_crossings / (mean_ux * pe_L)
    amplitude = float(np.max(np.abs(inlet_channel_scales(case, cfg.fluid_inlet_scale))))
    Pi_B = epsilon**2 * case.C_B / case.k_B * raised_cosine_max_rate(duration_D) * amplitude
    print(f"Forcing preflight: Pi_B={Pi_B:.3g}")
    if Pi_B > 1 and cfg.fail_outside_nominal_forcing:
        raise RuntimeError("Pi_B exceeds 1. Increase the inlet duration or reduce the averaging-region width.")

def solve_closures(case: CHTCase, cfg: MoFAConfig, paths: RunPaths, closure_region_number=None) -> ClosureModel:
    """Compute the geometry-dependent offline closure solution and reduced matrices."""
    validate_case(case)
    if cfg.fluid_inlet_scale <= 0 or not np.isfinite(cfg.fluid_inlet_scale):
        raise ValueError("fluid_inlet_scale must be positive and finite.")
    _validate_forcing(cfg)
    FLOW_FILE = paths.flow
    if not FLOW_FILE.exists():
        raise FileNotFoundError(f"Run geometry/flow stage first; missing {FLOW_FILE}.")

    with np.load(FLOW_FILE, allow_pickle=False) as data:
        solid_mask = np.asarray(data["solid_mask"], dtype=bool)
        Ux = np.asarray(data["Ux"], dtype=float)
        u_face = np.asarray(data["u_face"], dtype=float)
        v_face = np.asarray(data["v_face"], dtype=float)
        flow_meta = json.loads(data["metadata_json"].item())

    if flow_meta.get("format_version") != 13:
        raise RuntimeError("Incompatible flow file: rerun geometry/flow stage before MoFA stage.")
    if flow_meta.get("stokes_wall_scheme") != "half_cell_odd_extension_no_slip_v2":
        raise RuntimeError("Stale Stokes flow: rerun geometry/flow stage before MoFA stage.")
    if str(flow_meta.get("boundary_conditions", {}).get("transverse", "")) != "periodic":
        raise RuntimeError("MoFA stage must use a periodic transverse flow boundary.")

    geometry_file = Path(flow_meta.get("geometry_file", "outputs/01_porous_geometry.npz"))
    flow_sha256 = _sha256(FLOW_FILE)
    geometry_sha256 = _sha256(geometry_file)
    if flow_meta.get("geometry_sha256") != geometry_sha256:
        raise RuntimeError("Geometry changed after the flow solve; rerun build_flow.")
    with np.load(geometry_file, allow_pickle=False) as data:
        grain_radii = np.asarray(data["grain_radii"], dtype=float)

    phase = np.where(solid_mask, 2, 1).astype(np.int8)
    fluid_mask = ~solid_mask
    flow_grid = flow_meta["grid"]
    if "averaging_region_width_d0" not in flow_meta:
        raise RuntimeError("geometry/flow stage flow metadata is missing averaging_region_width_d0. "
                           "Run geometry/flow stage before MoFA stage.")
    region_width_d0 = float(flow_meta["averaging_region_width_d0"])
    geometry_region_width_d0 = float(flow_meta["geometry_metadata"]["configuration"][
        "averaging_region_width_d0"])
    if not np.isclose(region_width_d0, geometry_region_width_d0, rtol=1e-12):
        raise RuntimeError("geometry/flow stage geometry/flow averaging widths disagree.")
    Lx, Ly = float(flow_grid["Lx"]), float(flow_grid["Ly"])
    d0 = float(flow_meta["geometry_metadata"]["configuration"].get("nominal_grain_diameter", 1.0))
    print(f"Averaging-region width: {region_width_d0:g} d0")
    n_grain_lengths_x = Lx / d0
    x_cells = (np.arange(int(flow_grid["Nx"])) + 0.5) * float(flow_grid["dx"])
    y_cells = (np.arange(int(flow_grid["Ny"])) + 0.5) * float(flow_grid["dy"])

    velocity_scale = float(flow_meta["flow_diagnostics"]["maxSpeed"])
    Ux = Ux / velocity_scale
    u_face, v_face = u_face / velocity_scale, v_face / velocity_scale
    mean_ux = float(np.mean(Ux[fluid_mask]))  # equals <u_x>/max|u| after normalization
    if not np.allclose(v_face[0, :], v_face[-1, :], atol=1e-13):
        raise RuntimeError("The saved transverse face velocity is not periodic.")

    # Interface geometry (the staircase/true ratio is the same for every case).
    interface_length_stair = staircase_interface_length(
        solid_mask, float(flow_grid["dx"]), float(flow_grid["dy"])
    )
    interface_length_true = true_interface_length(grain_radii)
    contact_area_factor = interface_length_stair / interface_length_true
    delta_G = solid_volume_to_surface(grain_radii)  # in units of d0


    _forcing_preflight(case, cfg, region_width_d0, Lx, d0, mean_ux)
    timings: Dict[str, float] = {}
    tag = case.tag

    # ------------------------------------------------------------------
    # Grid, regions and states.
    # ------------------------------------------------------------------
    case_region_width_d0 = region_width_d0  # grid from the flow solution
    grid = make_mofa_grid(flow_grid, case_region_width_d0 * d0)
    if solid_mask.shape != (grid.Ny, grid.Nx):
        raise RuntimeError("Flow geometry shape does not match the grid metadata.")
    region = build_region_map(grid)
    st = build_states(phase, region, grid.n_regions, grid.n_region_x,
                         grid.mofa_cell_volume)
    cell_phase, cell_state = st["cell_phase"], st["cell_state"]
    state_index, state_volume = st["state_index"], st["state_volume"]
    Pavg, n_states = st["Pavg"], int(st["n_states"])
    cell_storage, cell_conductivity = cell_material_vectors(cell_phase, case)

    # ------------------------------------------------------------------
    # Scaling.
    # ------------------------------------------------------------------
    epsilon = grid.epsilon
    Pe_B = n_grain_lengths_x * case.Pe_grain
    omega = min(1.0, 1.0 / (epsilon * Pe_B))
    epsilon0 = epsilon * omega
    Pe_s = epsilon0 * Pe_B
    Pe_f = epsilon * Pe_B
    alpha_order = float(np.log(omega) / np.log(epsilon0)) if omega < 1.0 else 0.0
    Pe_grain_mean = mean_ux * case.Pe_grain

    if case.contact_mode == "resistance":
        Bi_Gamma_L = float(case.Bi_Gamma_d0) * n_grain_lengths_x  # h L / K_B
        Bi_gamma = epsilon * Bi_Gamma_L
        contact_ordering_ratio = Bi_gamma / epsilon0
    else:
        Bi_Gamma_L = Bi_gamma = np.inf
        contact_ordering_ratio = np.inf

    channel_scales = inlet_channel_scales(case, cfg.fluid_inlet_scale)
    a1 = 0.5
    p_pow = 1.0

    # ------------------------------------------------------------------
    # Applicability audit.
    # ------------------------------------------------------------------

    # Manuscript Section 4: report margins relative to neighboring powers of
    # epsilon0 (the decade factor is merely a finite numerical screen).
    r_K = case.Lambda_K * case.k_G / case.k_B
    r_C = case.Lambda_C * case.C_G / case.C_B
    D_fast = omega * case.Lambda_K * case.k_G / (case.Lambda_C * case.C_G)
    alpha_solid_over_fluid = case.Lambda_K * case.k_G * case.C_B / (case.Lambda_C * case.C_G * case.k_B)
    r_interface = Bi_gamma / case.k_B if case.contact_mode == "resistance" else np.inf
    print(f"\n=== Case ({tag}): {case.description} ===")
    print(f"  epsilon={epsilon:g} ({grid.n_region_x}x{grid.n_region_y} regions: "
          f"{st['n_mixed_regions']} mixed, {st['n_fluid_only_regions']} fluid-only, "
          f"{st['n_solid_only_regions']} solid-only; {n_states} states; smallest phase fraction "
          f"{st['min_phase_fraction_present']:.3g})")
    print(f"  Pe_d0={case.Pe_grain:g} (mean-velocity {Pe_grain_mean:.3g}), "
          f"Pe_L={Pe_B:g}, Pe_f={Pe_f:g}")
    print(f"  omega={omega:.4g}, epsilon0={epsilon0:.3e}, Pe^(s)={Pe_s:.4g}, "
          f"alpha=ln(omega)/ln(epsilon0)={alpha_order:.3f}")
    print(f"  alpha_G/alpha_B={case.Lambda_K*case.k_G*case.C_B/(case.Lambda_C*case.C_G*case.k_B):.4g}, "
          f"contact={case.contact_mode}"
          + (f", Bi_Gamma={Bi_gamma:.4g}, Bi_Gamma/epsilon0={contact_ordering_ratio:.3g}, "
             f"area factor={contact_area_factor:.4f}" if case.contact_mode == "resistance" else ""))
    print(f"  Section 4 coefficients: r_C={r_C:.3g}, r_K={r_K:.3g}, "
          f"D_G={D_fast:.3g} (= {D_fast/epsilon0:.2g} epsilon0), "
          f"alpha_G/alpha_B={alpha_solid_over_fluid:.3g} "
          f"(= {alpha_solid_over_fluid/epsilon:.2g} epsilon)"
          + (f", Bi_Gamma/k_B={r_interface:.3g} "
             f"(= {r_interface/epsilon0:.2g} epsilon0)" if case.contact_mode == "resistance" else ", perfect contact")
          )


    # ------------------------------------------------------------------
    # Operator and exact constrained closure solver.
    # ------------------------------------------------------------------
    tic = perf_counter()
    A, rhs_bc = assemble_cht_operator(
        grid.Ny, grid.Nx, cell_phase, cell_storage, cell_conductivity, u_face, v_face,
        Pe_adv=Pe_s, omega=omega, theta_T=case.Theta_T,
        contact_mode=case.contact_mode, Bi_gamma=Bi_gamma,
        contact_area_factor=contact_area_factor,
        dx=grid.mofa_dx, dy=grid.mofa_dy, cell_volume=grid.mofa_cell_volume,
    )
    timings["operator_assembly"] = perf_counter() - tic
    conservation_defect = operator_conservation_defect(A, grid.Ny, grid.Nx)
    if conservation_defect > cfg.conservation_tol:
        raise RuntimeError(f"Operator is not conservative: defect {conservation_defect:.3e}.")
    if np.any(rhs_bc[:, 1] != 0.0):
        raise RuntimeError("The solid inlet column must vanish for a Neumann solid inlet.")

    Qres = sp.csr_matrix(
        (np.ones(grid.n_cells), (np.arange(grid.n_cells), cell_state)),
        shape=(grid.n_cells, n_states),
    )
    if np.linalg.norm((Pavg @ Qres).toarray() - np.eye(n_states)) > cfg.discrete_identity_tol:
        raise RuntimeError("Residual source map is not normalized: PQ != I.")
    constraint_scale = state_volume / grid.mofa_cell_volume
    Cres = (sp.diags(constraint_scale) @ Pavg).tocsr()  # equals Qres^T

    tic = perf_counter()
    A_fac = spla.splu(A.tocsc(), permc_spec=cfg.sparse_permc_spec)
    schur = np.zeros((n_states, n_states))
    n_blocks = int(np.ceil(n_states / cfg.block_size))
    print(f"  Building constrained phase-average solver: {n_states} average states "
          f"({n_blocks} numerical blocks)", flush=True)
    for j0 in range(0, n_states, cfg.block_size):
        j1 = min(j0 + cfg.block_size, n_states)
        if j0 == 0 or (j0 // cfg.block_size + 1) % max(1, n_blocks // 10) == 0 or j1 == n_states:
            print(f"    Constraint matrix: {100*j1/n_states:.0f}% complete", flush=True)
        schur[:, j0:j1] = np.asarray(Cres @ A_fac.solve(Qres[:, j0:j1].toarray()))
    schur_reference = schur.copy()
    schur_lu = la.lu_factor(schur, check_finite=False)
    cond_schur = float(np.linalg.cond(schur_reference))
    timings["factorization"] = perf_counter() - tic
    del A, schur
    gc.collect()

    def solve_constrained(forcing: Optional[np.ndarray], target: np.ndarray):
        G = np.atleast_2d(np.asarray(target, dtype=float).T).T
        if forcing is None:
            Y = None
            rhs_k = constraint_scale[:, None] * G
        else:
            Y = A_fac.solve(np.atleast_2d(np.asarray(forcing, dtype=float).T).T)
            rhs_k = constraint_scale[:, None] * G - np.asarray(Cres @ Y)
        kappa = la.lu_solve(schur_lu, rhs_k, check_finite=False)
        res = np.linalg.norm(schur_reference @ kappa - rhs_k) / max(np.linalg.norm(rhs_k), 1.0)
        if res > cfg.linear_residual_tol:
            raise RuntimeError(f"Schur solve residual too large: {res:.3e}.")
        chi = A_fac.solve(np.asarray(Qres @ kappa))
        return (chi if Y is None else Y + chi), kappa

    # ------------------------------------------------------------------
    # Four retained closure groups.
    # ------------------------------------------------------------------
    tic = perf_counter()
    # Representative *paired* source region: choose one containing both phases.
    # Full closure matrices are solved for every state; we retain the B- and G-
    # source columns of the same region for visualization.
    mixed_regions = np.flatnonzero((st["state_index"][0] >= 0) &
                                   (st["state_index"][1] >= 0))
    if not mixed_regions.size:
        raise RuntimeError("Representative closure plotting needs a region containing both phases.")
    rx, ry = mixed_regions % grid.n_region_x, mixed_regions // grid.n_region_x
    centre_dist = (rx + 0.5 - grid.n_region_x / 2)**2 + (ry + 0.5 - grid.n_region_y / 2)**2
    if closure_region_number is None:
        source_region = int(mixed_regions[np.argmin(centre_dist)])
    else:
        if isinstance(closure_region_number, bool) or not isinstance(closure_region_number, (int, np.integer)):
            raise ValueError("closure_region_number must be None or a 1-based integer.")
        source_region = int(closure_region_number) - 1
        if not 0 <= source_region < grid.n_regions:
            raise ValueError(f"Closure region must be 1 through {grid.n_regions}; got {closure_region_number}.")
        if source_region not in mixed_regions:
            raise ValueError(f"Closure region {closure_region_number} must contain both B and G phases.")
    print(f"  Representative closure source: averaging region {source_region + 1} "
          f"(row {source_region // grid.n_region_x + 1}, "
          f"column {source_region % grid.n_region_x + 1}).")
    source_state_B = int(st["state_index"][0, source_region])
    source_state_G = int(st["state_index"][1, source_region])
    selected_source_columns = {source_state_B: "B", source_state_G: "G"}
    chi1_selected, chi2_selected = {}, {}
    closure_max = np.zeros(4)  # max |chi| per closure group (scaling check)
    kappa1 = np.zeros((n_states, n_states))
    kappa2 = np.zeros((n_states, n_states))
    check1 = check2 = 0.0
    print(f"  Solving static and dynamic averaging closures: {n_states} sources", flush=True)
    for j0 in range(0, n_states, cfg.block_size):
        j1 = min(j0 + cfg.block_size, n_states)
        if j0 == 0 or (j0 // cfg.block_size + 1) % max(1, n_blocks // 10) == 0 or j1 == n_states:
            print(f"    Closures {j1}/{n_states} sources ({100*j1/n_states:.0f}%)", flush=True)
        target = np.zeros((n_states, j1 - j0))
        target[j0:j1, :] = np.eye(j1 - j0)
        chi1, kappa1[:, j0:j1] = solve_constrained(None, target)
        chi2, kappa2[:, j0:j1] = solve_constrained(-(cell_storage[:, None] * chi1), np.zeros_like(target))
        check1 = max(check1, float(np.max(np.abs(Pavg @ chi1 - target))))
        check2 = max(check2, float(np.max(np.abs(Pavg @ chi2))))
        closure_max[0] = max(closure_max[0], float(np.max(np.abs(chi1))))
        closure_max[1] = max(closure_max[1], float(np.max(np.abs(chi2))))
        for state, source_phase in selected_source_columns.items():
            if j0 <= state < j1:
                chi1_selected[source_phase] = chi1[:, state - j0].copy()
                chi2_selected[source_phase] = chi2[:, state - j0].copy()
        del chi1, chi2
    zero_bc = np.zeros((n_states, 2))
    print("  MoFA inlet closures [3],[4] ...", flush=True)
    chi3, kappa3 = solve_constrained(rhs_bc, zero_bc)
    chi4, kappa4 = solve_constrained(-(cell_storage[:, None] * chi3), zero_bc)
    active = np.abs(channel_scales) > 0.0
    closure_max[2] = float(np.max(np.abs(chi3[:, active])))
    closure_max[3] = float(np.max(np.abs(chi4[:, active])))
    print(f"  max|chi| per group [1], [2]{{1}}, [3], [4]{{1}}: "
          + ", ".join(f"{v:.3g}" for v in closure_max)
          + "  (diagnostic only; large magnitudes may indicate slow modes)")

    closure_checks = [check1, check2,
                      float(np.max(np.abs(Pavg @ chi3))), float(np.max(np.abs(Pavg @ chi4)))]
    if max(closure_checks) > 10.0 * cfg.discrete_identity_tol:
        raise RuntimeError(f"Closure average constraints violated: {closure_checks}.")
    timings["closure_solves"] = perf_counter() - tic

    # ------------------------------------------------------------------
    # Residual coefficients and reduced operator.
    # ------------------------------------------------------------------
    tic = perf_counter()
    beta1, beta2 = kappa2, kappa4
    beta3, beta4 = epsilon0**-2 * kappa1, epsilon0**-2 * kappa3
    beta1_lu = la.lu_factor(beta1, check_finite=False)
    A_red = -la.lu_solve(beta1_lu, beta3, check_finite=False)
    B_fdot = -la.lu_solve(beta1_lu, beta2, check_finite=False)
    B_f = -la.lu_solve(beta1_lu, beta4, check_finite=False)
    cond_beta1 = float(np.linalg.cond(beta1))
    eigs = la.eigvals(-beta3, beta1)
    eigs = eigs[np.isfinite(eigs)]
    max_real_eig = float(np.max(eigs.real))
    timings["beta_assembly"] = perf_counter() - tic
    print(f"  closures: cond(average-constraint matrix)={cond_schur:.3e}, cond(beta1)={cond_beta1:.3e}, "
          f"Re(lambda) in [{np.min(eigs.real):.3e}, {max_real_eig:.3e}], "
          f"conservation defect={conservation_defect:.1e}")
    if max_real_eig > 0.0:
        raise RuntimeError(f"Reduced operator has a growing mode: max Re(lambda)={max_real_eig:.3e}.")
    # beta1 maps state rates to storage. It becomes numerically singular when some
    # averaging regions hold almost no heat on the model time scale compared with
    # what flows through them (e.g. small fluid-only regions in a fast corridor).
    # The reduced model, and especially the downscaled field, are then unreliable.
    if cond_beta1 > cfg.warn_beta1_condition:
        print(f"  CONDITIONING WARNING: beta_1 cond={cond_beta1:.3e}; "
              f"smallest local phase fraction={st['min_phase_fraction_present']:.3g}. "
              "Check numerical conditioning and sensitivity.")
    if not np.isfinite(cond_beta1) or cond_beta1 > cfg.max_beta1_condition:
        raise RuntimeError(
            f"Case ({tag}) rejected before DNS: cond(beta1)={cond_beta1:.3e} "
            f"exceeds the numerical quality ceiling {cfg.max_beta1_condition:.1e}. "
            f"Smallest phase fraction={st['min_phase_fraction_present']:.3g}. "
            "This is a numerical conditioning safeguard, not a new theoretical "
            "applicability condition. Reconsider the averaging partition or geometry "
            "rather than plotting or clipping the unstable reduced solution.")

    return ClosureModel(case=case, cfg=cfg, paths=paths, timings=timings, geometry_file=geometry_file, d0=d0,
                        A_red=A_red,
                        B_f=B_f,
                        B_fdot=B_fdot,
                        Bi_Gamma_L=Bi_Gamma_L,
                        Bi_gamma=Bi_gamma,
                        D_fast=D_fast,
                        FLOW_FILE=FLOW_FILE,
                        Pe_B=Pe_B,
                        Pe_f=Pe_f,
                        Pe_grain_mean=Pe_grain_mean,
                        Pe_s=Pe_s,
                        alpha_order=alpha_order,
                        alpha_solid_over_fluid=alpha_solid_over_fluid,
                        case_region_width_d0=case_region_width_d0,
                        cell_phase=cell_phase,
                        cell_storage=cell_storage,
                        chi1_selected=chi1_selected,
                        chi2_selected=chi2_selected,
                        chi3=chi3,
                        chi4=chi4,
                        closure_checks=closure_checks,
                        closure_max=closure_max,
                        cond_beta1=cond_beta1,
                        cond_schur=cond_schur,
                        conservation_defect=conservation_defect,
                        contact_area_factor=contact_area_factor,
                        contact_ordering_ratio=contact_ordering_ratio,
                        delta_G=delta_G,
                        epsilon=epsilon,
                        epsilon0=epsilon0,
                        flow_sha256=flow_sha256,
                        geometry_sha256=geometry_sha256,
                        grid=grid,
                        interface_length_stair=interface_length_stair,
                        interface_length_true=interface_length_true,
                        max_real_eig=max_real_eig,
                        mean_ux=mean_ux,
                        omega=omega,
                        r_C=r_C,
                        r_K=r_K,
                        r_interface=r_interface,
                        region=region,
                        solve_constrained=solve_constrained,
                        source_region=source_region,
                        st=st,
                        state_index=state_index,
                        state_volume=state_volume,
                        tag=tag,
                        )

def solve_mofa(model, cfg=None):
    """Integrate and reconstruct using an existing offline closure solution.

    Only forcing and online output/integration settings may be changed here.
    Call solve_closures again for changed geometry, material or closure settings.
    """
    cfg = model.cfg if cfg is None else cfg
    allowed = {"fluid_inlet_scale", "inlet_duration_crossings", "post_inlet_fraction",
               "observation_crossings", "snapshot_crossings", "ode_steps_per_pulse",
               "n_save", "fail_outside_nominal_forcing", "make_diagnostic_plots",
               "figure_dpi", "temperature_cmap"}
    if any(v != getattr(model.cfg,k) for k,v in asdict(cfg).items() if k not in allowed):
        raise ValueError("Closure settings changed; recompute the offline solution.")
    case, paths = model.case, model.paths
    timings = model.timings.copy()
    A_red = model.A_red
    B_f = model.B_f
    B_fdot = model.B_fdot
    Bi_Gamma_L = model.Bi_Gamma_L
    Bi_gamma = model.Bi_gamma
    D_fast = model.D_fast
    FLOW_FILE = model.FLOW_FILE
    Pe_B = model.Pe_B
    Pe_f = model.Pe_f
    Pe_grain_mean = model.Pe_grain_mean
    Pe_s = model.Pe_s
    alpha_order = model.alpha_order
    alpha_solid_over_fluid = model.alpha_solid_over_fluid
    case_region_width_d0 = model.case_region_width_d0
    cell_phase = model.cell_phase
    cell_storage = model.cell_storage
    chi3 = model.chi3
    chi4 = model.chi4
    closure_checks = model.closure_checks
    closure_max = model.closure_max
    cond_beta1 = model.cond_beta1
    cond_schur = model.cond_schur
    conservation_defect = model.conservation_defect
    contact_area_factor = model.contact_area_factor
    contact_ordering_ratio = model.contact_ordering_ratio
    delta_G = model.delta_G
    epsilon = model.epsilon
    epsilon0 = model.epsilon0
    flow_sha256 = model.flow_sha256
    geometry_sha256 = model.geometry_sha256
    grid = model.grid
    interface_length_stair = model.interface_length_stair
    interface_length_true = model.interface_length_true
    max_real_eig = model.max_real_eig
    mean_ux = model.mean_ux
    omega = model.omega
    r_C = model.r_C
    r_K = model.r_K
    r_interface = model.r_interface
    region = model.region
    solve_constrained = model.solve_constrained
    source_region = model.source_region
    st = model.st
    state_index = model.state_index
    state_volume = model.state_volume
    tag = model.tag
    d0, geometry_file = model.d0, model.geometry_file
    _validate_forcing(cfg)
    if cfg.fluid_inlet_scale <= 0 or not np.isfinite(cfg.fluid_inlet_scale):
        raise ValueError("fluid_inlet_scale must be positive and finite.")
    if _sha256(paths.flow) != flow_sha256 or _sha256(Path(geometry_file)) != geometry_sha256:
        raise RuntimeError("Geometry or flow changed; recompute the closures.")
    _forcing_preflight(case, cfg, case_region_width_d0, grid.Lx, d0, mean_ux)
    channel_scales = inlet_channel_scales(case, cfg.fluid_inlet_scale)
    # Both the inlet and BDF2 resolution are defined by one pulse duration.
    advective_time = 1.0 / (mean_ux * Pe_B)
    inlet_duration_D = cfg.inlet_duration_crossings * advective_time
    t_final_D = cfg.observation_crossings * advective_time
    t_final = omega * t_final_D
    model_pulse_duration = omega * inlet_duration_D
    R_D = raised_cosine_max_rate(inlet_duration_D) * float(np.max(np.abs(channel_scales)))
    Pi_B = epsilon**2 * R_D * case.C_B / case.k_B
    chi_dyn_max = max(closure_max[1], closure_max[3])
    print(f"  inlet: single raised-cosine pulse; "
          f"duration={cfg.inlet_duration_crossings:g} t_a, "
          f"off at {cfg.inlet_duration_crossings:g} t_a, "
          f"flush until {cfg.observation_crossings:g} t_a; Pi_B={Pi_B:.3g}")
    if Pi_B > 1.0:
        print(f"  APPLICABILITY WARNING: Pi_B={Pi_B:.3g} > 1; rapid forcing "
              "may be outside the assumed forcing-rate ordering.")

    # Four fixed validation stages; selected independently of the solution.
    snapshot_times = np.asarray(cfg.snapshot_crossings, dtype=float) * (t_final / cfg.observation_crossings)
    t_save = np.unique(np.concatenate([np.linspace(0.0, t_final, cfg.n_save), snapshot_times]))
    selected_idx = np.searchsorted(t_save, snapshot_times)
    snapshot_times = t_save[selected_idx]
    snapshot_times_D = snapshot_times / omega
    snapshot_crossings = mean_ux * Pe_B * snapshot_times_D
    snapshot_stages = ["Inlet active" if t < cfg.inlet_duration_crossings else "Flushing"
                       for t in snapshot_crossings]
    snapshot_labels = [f"t_{j}" for j in range(len(selected_idx))]

    # Dynamic-correction ratio: size of the retained first temporal correction,
    # epsilon0^2 * chi^[2]{1} * dT/dt (or chi^[4]{1} * df/dt), relative to the O(1)
    # static response, with rates bounded by the inlet rate (R_D/omega on the
    # model clock). When it approaches 1, the dropped higher temporal closures
    # can become significant. Note epsilon0^2/omega = epsilon^2 * omega.
    eta_dyn = epsilon**2 * omega * R_D * chi_dyn_max
    print(f"  Forcing parameter Pi_B={Pi_B:.3g}; dynamic-closure diagnostic={eta_dyn:.3g}")
    # ------------------------------------------------------------------
    # Online reduced model.
    # ------------------------------------------------------------------
    inlet_meta = {
        "inlet_duration_D": inlet_duration_D,
        "omega": omega,
        "inlet_channel_scales": channel_scales.tolist(),
        "pulse_kind": "raised_cosine_pulse_flush",
    }
    f_model, fdot_model = inlet_functions_from_meta(inlet_meta, clock="model")

    tic = perf_counter()
    print("  MoFA reduced ODE: integrating...", flush=True)
    Tbar, dTbar = integrate_reduced_model(A_red, B_fdot, B_f, f_model, fdot_model, t_save,
                                      cfg.ode_steps_per_pulse, model_pulse_duration,
                                      progress_updates=10, progress_label=f"MoFA case ({tag})")
    timings["online_ode"] = perf_counter() - tic
    f_history, fdot_history = f_model(t_save), fdot_model(t_save)
    # Verify that the computed state history is numerically finite.
    if not np.isfinite(Tbar).all() or not np.isfinite(dTbar).all():
        raise FloatingPointError(f"Case ({tag}) reduced history contains nonfinite values.")

    # ------------------------------------------------------------------
    # Downscaling at matched snapshots (exact, by linearity).
    # ------------------------------------------------------------------
    tic = perf_counter()
    Tsel, fsel, fdotsel = Tbar[selected_idx], f_history[selected_idx], fdot_history[selected_idx]
    dTsel = dTbar[selected_idx]  # derivative from the integrator (see Section 6)
    X1, _ = solve_constrained(None, Tsel.T)
    V1, _ = solve_constrained(None, dTsel.T)
    V2, _ = solve_constrained(-(cell_storage[:, None] * V1), np.zeros_like(dTsel.T))
    raw_native = X1 + chi3 @ fsel.T + epsilon0**2 * (V2 + chi4 @ fdotsel.T)
    raw_common = raw_native.copy()
    raw_common[cell_phase == 2] *= case.Theta_T
    downscaled_fields = np.stack(
        [raw_common[:, m].reshape((grid.Ny, grid.Nx), order="F") for m in range(len(selected_idx))]
    ).astype(np.float64)
    timings["snapshot_downscaling"] = perf_counter() - tic
    raw_min, raw_max = float(np.min(raw_common)), float(np.max(raw_common))
    print(f"  raw downscaled range [{raw_min:.4g}, {raw_max:.4g}] (unclipped)")
    timings["offline_total"] = (timings["operator_assembly"] + timings["factorization"]
                                + timings["closure_solves"] + timings["beta_assembly"])
    timings["one_shot_total"] = (timings["offline_total"] + timings["online_ode"]
                                 + timings["snapshot_downscaling"])

    closure_fields = representative_closure_fields(model)

    # Streamwise phase-native profiles and the weighted averaging-region diagnostic
    # shown in the figures.
    fluid_cols, solid_cols = phase_column_averages(
        Tbar[selected_idx], state_volume, state_index, grid.n_region_x, grid.n_region_y)
    weighted_columns = capacity_weighted_columns(
        fluid_cols, solid_cols, state_volume, state_index, grid.n_region_x, grid.n_region_y, case)
    W_region = np.zeros((grid.n_regions, Tbar.shape[1]))
    for r in range(grid.n_regions):
        sB, sG = state_index[0, r], state_index[1, r]
        wB = case.C_B * state_volume[sB] if sB >= 0 else 0.0
        wG = case.Lambda_C * case.C_G * state_volume[sG] if sG >= 0 else 0.0
        if (wB + wG) <= 0.0:
            continue
        if sB >= 0:
            W_region[r, sB] = wB / (wB + wG)
        if sG >= 0:
            W_region[r, sG] = case.Theta_T * wG / (wB + wG)
    region_weighted_fields = (Tbar[selected_idx] @ W_region.T).reshape(
        len(selected_idx), grid.n_region_y, grid.n_region_x).astype(np.float64)
    x_columns = .5*(np.asarray(grid.region_x_edges[:-1])+np.asarray(grid.region_x_edges[1:]))

    # ------------------------------------------------------------------
    # Save the case contract.
    # ------------------------------------------------------------------
    case_file = paths.mofa
    metadata = {
        "format_version": 64,
        "module_version": MODULE_VERSION,
        "snapshot_stage_names": list(snapshot_stages),
        "snapshot_labels": list(snapshot_labels),
        "closure_source_region": int(source_region),
        "closure_source_region_number": int(source_region + 1),
        "closure_source_phases": ["B", "G"],
        "closure_field_order": ["chi1_Bsource", "chi1_Gsource",
                                "chi2_Bsource", "chi2_Gsource",
                                "chi3_fB", "chi4_fB"],
        "case_tag": tag,
        "averaging_region_width_d0": case_region_width_d0,
        "case": {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                 for k, v in asdict(case).items()},
        "configuration": asdict(cfg),
        "grid": grid_metadata(grid),
        "flow_sha256": flow_sha256,
        "geometry_sha256": geometry_sha256,
        "flow_file": str(FLOW_FILE),
        "Pe_grain": case.Pe_grain, "Pe_grain_mean_velocity": Pe_grain_mean,
        "mean_ux": mean_ux, "Pe_B": Pe_B, "Pe_f": Pe_f, "Pe_s": Pe_s,
        "epsilon": epsilon, "omega": omega, "epsilon0": epsilon0, "alpha_order": alpha_order,
        "C_B": case.C_B, "k_B": case.k_B, "C_G": case.C_G, "k_G": case.k_G,
        "Lambda_C": case.Lambda_C, "Lambda_K": case.Lambda_K, "Theta_T": case.Theta_T,
        "thermal_contact_mode": case.contact_mode,
        "Bi_Gamma_L": None if case.contact_mode == "perfect" else Bi_Gamma_L,
        "Bi_Gamma": None if case.contact_mode == "perfect" else Bi_gamma,
        "contact_ordering_ratio_Bi_over_epsilon0":
            None if case.contact_mode == "perfect" else contact_ordering_ratio,
        "contact_area_factor": contact_area_factor,
        "interface_length_staircase": interface_length_stair,
        "interface_length_true": interface_length_true,
        "delta_G": delta_G,
        "fluid_inlet_boundary": "dirichlet", "solid_inlet_boundary": "neumann",
        "inlet_channel_scales": channel_scales.tolist(),
        "pulse_kind": "raised_cosine_pulse_flush",
        "pulse_clock": "domain_advective",
        "inlet_duration_D": inlet_duration_D,
        "inlet_duration_crossings": cfg.inlet_duration_crossings,
        "flush_duration_crossings": cfg.inlet_duration_crossings * cfg.post_inlet_fraction,
        "observation_crossings": cfg.observation_crossings,
        "run_t_final": t_final, "run_t_final_D": t_final_D,
        "snapshot_times": snapshot_times.tolist(), "snapshot_times_D": snapshot_times_D.tolist(),
        "snapshot_crossings": snapshot_crossings.tolist(),
        "snapshot_t_over_tadv": snapshot_crossings.tolist(),
        "snapshot_stages": snapshot_stages,
        "advective_time": advective_time,
        "max_boundary_rate_D": R_D, "Pi_B": Pi_B,
        "fast_solid_diffusivity": D_fast, "solid_diffusivity_over_epsilon": alpha_solid_over_fluid / epsilon,
        "solid_capacity_ratio": r_C, "solid_conductivity_ratio": r_K,
        "interface_ratio": None if case.contact_mode == "perfect" else r_interface,
        "closure_max_abs": closure_max.tolist(),
        "dynamic_correction_ratio": eta_dyn,
        "n_mixed_regions": st["n_mixed_regions"], "n_fluid_only_regions": st["n_fluid_only_regions"],
        "n_solid_only_regions": st["n_solid_only_regions"],
        "smallest_phase_fraction": st["min_phase_fraction_present"],
        "closure_average_checks": closure_checks, "condition_schur": cond_schur,
        "condition_beta1": cond_beta1, "reduced_max_real_eig": max_real_eig,
        "operator_conservation_defect": conservation_defect,
        "raw_downscaled_min": raw_min, "raw_downscaled_max": raw_max,
        "timings_seconds": {k: float(v) for k, v in timings.items()},
    }
    tmp_case_file = case_file.with_name(case_file.stem + ".writing.npz")
    np.savez_compressed(
        tmp_case_file, t_save=t_save, Tbar=Tbar, f_history=f_history,
        selected_idx=selected_idx, region=region, state_volume=state_volume,
        state_index=state_index, state_phase=st["state_phase"],
        state_region=st["state_region"], downscaled_fields=downscaled_fields,
        region_weighted_fields=region_weighted_fields,
        weighted_columns=weighted_columns,
        fluid_columns=fluid_cols, solid_columns=solid_cols,
        closure_fields=closure_fields, metadata_json=np.array(json.dumps(metadata)),
    )
    tmp_case_file.replace(case_file)
    print(f"  timings [s]: offline {timings['offline_total']:.1f}, online {timings['online_ode']:.2f}, "
          f"downscaling {timings['snapshot_downscaling']:.1f}")
    print(f"  saved {case_file}")

    return {"meta": metadata, "case_file": str(case_file), "t_save": t_save,
            "f_history": f_history, "closure_fields": closure_fields,
            "Tbar": Tbar, "dTbar": dTbar, "t_D": t_save / omega,
            "state_phase": st["state_phase"], "state_region": st["state_region"],
            "state_volume": state_volume, "state_index": state_index,
            "selected_idx": selected_idx, "region": region,
            "downscaled_fields": downscaled_fields,
            "region_weighted_fields": region_weighted_fields,
            "weighted_columns": weighted_columns,
            "fluid_columns": fluid_cols, "solid_columns": solid_cols,
            "x_columns": x_columns}


def representative_closure_fields(model: ClosureModel) -> np.ndarray:
    """Return the 12 phase/source closure maps on the fine grid."""
    grid, cell_phase = model.grid, model.cell_phase
    chi1_selected, chi2_selected = model.chi1_selected, model.chi2_selected
    chi3, chi4 = model.chi3, model.chi4
    # Twelve representative maps of the *four retained closure groups*:
    # [1] source B, [1] source G, [2]{1} source B, [2]{1} source G,
    # [3] inlet f_B, [4]{1} inlet f_B, each evaluated in phases B and G.
    # The displayed boundary closures are those of the fluid inlet.
    # Store the phase-native dimensionless chi shown in the closure figures.
    closure_fields = []
    closure_columns = (
        chi1_selected["B"], chi1_selected["G"],
        chi2_selected["B"], chi2_selected["G"],
        chi3[:, 0], chi4[:, 0],
    )
    for vec in closure_columns:
        for ph in (1, 2):
            z = np.asarray(vec, dtype=np.float32).copy()
            z[cell_phase != ph] = np.nan
            closure_fields.append(z.reshape((grid.Ny, grid.Nx), order="F"))
    closure_fields = np.stack(closure_fields)
    if closure_fields.shape[0] != 12:
        raise AssertionError("Expected 12 representative phase/source closure fields.")

    return closure_fields

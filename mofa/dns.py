from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List
import hashlib
import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .thermal import (CHTCase, MODULE_VERSION, build_states, cell_material_vectors,
    assemble_cht_operator, inlet_functions_from_meta, raised_cosine_inlet,
    raised_cosine_inlet_rate, raised_cosine_max_rate, inlet_channel_scales)
from .io import _sha256, _mofa_input_sha256
@dataclass(frozen=True)
class DNSConfig:
    """Single-run DNS integration and output controls (diffusion-time clock)."""

    max_advective_cfl: float = 5.0
    min_steps_per_pulse: int = 800
    min_steps_per_quarter_pulse: int = 200
    max_steps: int = 2_000_000
    progress_updates: int = 10
    reuse_verified_dns: bool = False  # set True only to reuse a fully matching prior DNS run
    linear_residual_tol: float = 5e-9
    max_relative_energy_budget_error: float = 1e-3  # trapezoidal flux quadrature audit


def solve_streaming_bdf2(A, storage_diag, rhs_bc, epsilon, cell_volume, t_save, dt,
                         inlet_value, Pavg, selected_mask, phase, theta_T, progress_every):
    n_save = len(t_save)
    n_steps = int(round(t_save[-1] / dt))
    if not np.isclose(n_steps * dt, t_save[-1], rtol=1e-12, atol=1e-14):
        raise RuntimeError("DNS time step does not land on the final time.")

    Aeps = (epsilon**-2) * A.tocsc()
    Beps = (epsilon**-2) * rhs_bc
    M = sp.diags(storage_diag, format="csc")

    # Energy bookkeeping vectors: dE/dt = -(a.Y - b.f).
    a_vec = cell_volume * np.asarray(Aeps.sum(axis=0)).ravel()
    b_vec = cell_volume * Beps.sum(axis=0)
    e_vec = cell_volume * storage_diag

    tic = perf_counter()
    fac_be = spla.splu((M / dt + Aeps).tocsc())
    fac_bdf2 = spla.splu(((1.5 / dt) * M + Aeps).tocsc())
    factor_time = perf_counter() - tic

    Tbar = np.zeros((n_save, Pavg.shape[0]))
    energy = np.zeros(n_save)
    flux_integral = np.zeros(n_save)
    fields: List = [None] * n_save
    if selected_mask[0]:
        fields[0] = np.zeros(phase.shape, dtype=np.float64)

    Yprev = np.zeros(len(storage_diag))
    Yold = np.zeros(len(storage_diag))
    F_old = -(a_vec @ Yold - b_vec @ np.asarray(inlet_value(0.0)).ravel())
    cum_old = 0.0
    save_ptr = 1
    sampled_max_linear_residual = 0.0
    sampled_steps = {1, n_steps, max(1, n_steps // 4),
                     max(1, n_steps // 2), max(1, 3 * n_steps // 4)}
    tic = perf_counter()
    for step in range(1, n_steps + 1):
        t_left, t_right = (step - 1) * dt, step * dt
        f_right = np.asarray(inlet_value(t_right)).ravel()
        if step == 1:
            rhs = storage_diag * (Yold / dt) + Beps @ f_right
            Ynew = fac_be.solve(rhs)
        else:
            rhs = storage_diag * ((4.0 * Yold - Yprev) / (2.0 * dt)) + Beps @ f_right
            Ynew = fac_bdf2.solve(rhs)
        if not np.all(np.isfinite(Ynew)):
            raise FloatingPointError(f"DNS produced non-finite values at step {step}.")
        if step in sampled_steps:
            lhs = storage_diag * ((Ynew - Yold) / dt) if step == 1 else \
                  storage_diag * ((3.0 * Ynew - 4.0 * Yold + Yprev) / (2.0 * dt))
            discrete_residual = lhs + Aeps @ Ynew - Beps @ f_right
            denominator = max(np.linalg.norm(lhs), np.linalg.norm(Aeps @ Ynew),
                              np.linalg.norm(Beps @ f_right), 1.0)
            sampled_max_linear_residual = max(
                sampled_max_linear_residual,
                float(np.linalg.norm(discrete_residual) / denominator))

        F_new = -(a_vec @ Ynew - b_vec @ f_right)
        cum_new = cum_old + 0.5 * dt * (F_old + F_new)

        tol_t = 10.0 * np.finfo(float).eps * max(1.0, t_right)
        while save_ptr < n_save and t_save[save_ptr] <= t_right + tol_t:
            w = min(1.0, max(0.0, (t_save[save_ptr] - t_left) / dt))
            Ys = Yold + w * (Ynew - Yold)
            Tbar[save_ptr] = Pavg @ Ys
            energy[save_ptr] = e_vec @ Ys
            flux_integral[save_ptr] = cum_old + w * (cum_new - cum_old)
            if selected_mask[save_ptr]:
                field = Ys.reshape(phase.shape, order="F").copy()
                field[phase == 2] *= theta_T
                fields[save_ptr] = field.astype(np.float64)
            save_ptr += 1

        if progress_every and (step % progress_every == 0 or step == n_steps):
            print(f"  DNS step {step:,}/{n_steps:,} ({100.0*step/n_steps:.1f}%), t_D={t_right:.6g}")
        Yprev, Yold, F_old, cum_old = Yold, Ynew, F_new, cum_new

    if save_ptr != n_save:
        raise RuntimeError("DNS did not populate every requested save time.")
    residual = np.linalg.norm(((1.5 / dt) * M + Aeps) @ Yold - rhs) / max(np.linalg.norm(rhs), 1.0) \
        if n_steps > 1 else 0.0
    energy_imbalance = float(np.max(np.abs(energy - flux_integral)) / max(np.max(np.abs(energy)), 1e-300))
    march_time = perf_counter() - tic
    return Tbar, fields, energy, flux_integral, {
        "factor_time": factor_time, "march_time": march_time,
        "last_linear_residual": float(residual),
        "sampled_max_linear_residual": float(sampled_max_linear_residual),
        "sampled_steps": len(sampled_steps), "n_steps": n_steps, "dt": dt,
        "energy_imbalance": energy_imbalance,
    }


def solve_dns(paths, cfg: DNSConfig):
    """Solve the matched pore-scale problem using the saved MoFA inputs."""
    FLOW_FILE = paths.flow
    if not (cfg.max_advective_cfl > 0.0 and cfg.min_steps_per_pulse >= 1
            and cfg.min_steps_per_quarter_pulse >= 1 and cfg.max_steps >= 1):
        raise ValueError("Invalid DNS time-step settings.")


    print(f"DNS time-stepping: maximum advective CFL={cfg.max_advective_cfl:g}; "
          f"minimum {cfg.min_steps_per_pulse} steps per active inlet pulse")
    for required in (FLOW_FILE, paths.mofa):
        if not required.exists():
            raise FileNotFoundError(f"Missing {required}; run the previous stages first.")

    flow_sha256 = _sha256(FLOW_FILE)
    with np.load(FLOW_FILE, allow_pickle=False) as data:
        solid_mask = np.asarray(data["solid_mask"], dtype=bool)
        u_face_raw = np.asarray(data["u_face"], dtype=float)
        v_face_raw = np.asarray(data["v_face"], dtype=float)
        flow_meta = json.loads(data["metadata_json"].item())
    if flow_meta.get("format_version") != 13:
        raise RuntimeError("Incompatible flow file: rerun geometry/flow and MoFA stages first.")
    velocity_scale = float(flow_meta["flow_diagnostics"]["maxSpeed"])
    u_face, v_face = u_face_raw / velocity_scale, v_face_raw / velocity_scale
    phase = np.where(solid_mask, 2, 1).astype(np.int8)
    fluid_mask = ~solid_mask

    mofa_file = paths.mofa
    with np.load(mofa_file, allow_pickle=False) as data:
        t_mofa = np.asarray(data["t_save"], dtype=float)
        f_mofa = np.asarray(data["f_history"], dtype=float)
        selected_idx = np.asarray(data["selected_idx"], dtype=int)
        region = np.asarray(data["region"], dtype=np.int32)
        state_volume = np.asarray(data["state_volume"], dtype=float)
        mmeta = json.loads(data["metadata_json"].item())

    if mmeta.get('flow_sha256') != flow_sha256:
        raise RuntimeError(f"Flow file changed after case ({mmeta['case_tag']}) MoFA run. "
                           "Rerun MoFA stage using the current flow before DNS.")
    mofa_sha256 = _sha256(mofa_file)
    tag = mmeta["case_tag"]
    if mmeta.get("module_version") != MODULE_VERSION:
        raise RuntimeError(
            f"Case ({tag}) was saved with shared numerical definitions "
            f"{mmeta.get('module_version')!r}, but this DNS module uses "
            f"{MODULE_VERSION!r}. Recompute MoFA with the current numerical implementation."
        )
    if len(selected_idx) != 4:
        raise RuntimeError(f"Case ({tag}) must have exactly four matched snapshots.")
    case = CHTCase(**{k: (np.inf if v is None else v) for k, v in mmeta["case"].items()})
    grid = mmeta["grid"]
    if "averaging_region_width_d0" not in flow_meta:
        raise RuntimeError("geometry/flow stage needs to be rerun to save its shared averaging width.")
    expected_width_d0 = float(flow_meta['averaging_region_width_d0'])
    d0 = float(flow_meta["geometry_metadata"]["configuration"]["nominal_grain_diameter"])
    if not np.isclose(float(grid["region_width"]), expected_width_d0 * d0, rtol=1e-12):
        raise RuntimeError(f"Case ({tag}): MoFA averaging width disagrees with geometry/flow stage. "
                           "Rerun MoFA stage after changing the width.")
    if not np.isclose(float(mmeta["averaging_region_width_d0"]), expected_width_d0, rtol=1e-12):
        raise RuntimeError(f"Case ({tag}) contains an outdated averaging partition.")
    Ny, Nx = int(grid["Ny"]), int(grid["Nx"])
    if phase.shape != (Ny, Nx) or region.shape != (Ny, Nx):
        raise RuntimeError("MoFA grid does not match the saved flow geometry.")
    epsilon, omega = float(mmeta["epsilon"]), float(mmeta["omega"])
    Pe_f, Pe_s = float(mmeta["Pe_f"]), float(mmeta["Pe_s"])
    if not np.isclose(Pe_s, omega * Pe_f, rtol=2e-12):
        raise RuntimeError("MoFA and DNS operators do not satisfy Pe_s = omega*Pe_f.")

    st = build_states(phase, region, int(grid["n_regions"]), int(grid["n_region_x"]),
                         float(grid["mofa_cell_volume"]))
    if not np.allclose(st["state_volume"], state_volume, rtol=1e-12):
        raise RuntimeError("DNS state volumes do not match the MoFA case file.")
    cell_storage, cell_conductivity = cell_material_vectors(st["cell_phase"], case)
    inlet_value_D, _ = inlet_functions_from_meta(mmeta, clock="physical")
    t_D = t_mofa / omega
    if not np.allclose(inlet_value_D(t_D), f_mofa, rtol=1e-10, atol=1e-12):
        raise RuntimeError("MoFA and DNS inlet histories differ.")

    # Resume only a complete DNS result matching the current input files and settings.
    existing_dns_file = paths.dns
    if cfg.reuse_verified_dns and existing_dns_file.exists():
        with np.load(existing_dns_file, allow_pickle=False) as saved:
            old_meta = json.loads(saved["metadata_json"].item())
            old_times = np.asarray(saved["t_mofa"], dtype=float)
            old_sel = np.asarray(saved["selected_idx"], dtype=int)
            old_bar_shape = saved["Tbar_dns"].shape
            old_fields_shape = saved["selected_fields_common"].shape
        old_cfg = old_meta.get("numerical_configuration", {})
        relevant_cfg = ("max_advective_cfl", "min_steps_per_pulse",
                        "min_steps_per_quarter_pulse", "linear_residual_tol",
                        "max_relative_energy_budget_error")
        if not (old_meta.get("format_version") == 66
                and old_meta.get("module_version") == MODULE_VERSION
                and old_meta.get("case_tag") == tag
                and old_meta.get("flow_sha256") == flow_sha256
                and old_meta.get("mofa_sha256") == mofa_sha256
                and old_meta.get("pulse_kind") == mmeta["pulse_kind"]
                and all(old_cfg.get(x) == getattr(cfg, x) for x in relevant_cfg)
                and np.array_equal(old_times, t_mofa)
                and np.array_equal(old_sel, selected_idx)
                and old_bar_shape == (len(t_mofa), len(st["state_volume"]))
                and old_fields_shape == (len(selected_idx), Ny, Nx)):
            raise RuntimeError(
                f"Saved DNS case ({tag}) is incompatible with current settings: "
                f"{existing_dns_file}. Remove that file explicitly if you want to recompute it.")
        print(f"DNS case ({tag}): verified saved solution; skipping integration: "
              f"{existing_dns_file}", flush=True)
        return {"tag": tag, "case_file": str(existing_dns_file), "meta": old_meta}

    print(f"\nDNS ({tag}): "
          f"Pe_L={mmeta['Pe_B']:g}, epsilon={epsilon:g}", flush=True)
    tic = perf_counter()
    A_dns, rhs_bc = assemble_cht_operator(
        Ny, Nx, st["cell_phase"], cell_storage, cell_conductivity, u_face, v_face,
        Pe_adv=Pe_f, omega=1.0, theta_T=case.Theta_T,
        contact_mode=case.contact_mode,
        Bi_gamma=np.inf if mmeta["Bi_Gamma"] is None else float(mmeta["Bi_Gamma"]),
        contact_area_factor=float(mmeta["contact_area_factor"]),
        dx=float(grid["mofa_dx"]), dy=float(grid["mofa_dy"]),
        cell_volume=float(grid["mofa_cell_volume"]),
    )
    assembly_time = perf_counter() - tic

    # The physical transport rates appear in the diffusion-time DNS equation
    # after multiplying the conservative operator by epsilon**(-2).
    dx, dy = float(grid["mofa_dx"]), float(grid["mofa_dy"])
    crossing = (np.maximum(np.abs(u_face[:, :-1]), np.abs(u_face[:, 1:])) / dx
                + np.maximum(np.abs(v_face[:-1, :]), np.abs(v_face[1:, :])) / dy)
    advective_rate = epsilon**-2 * Pe_f * float(np.max(crossing[fluid_mask]))
    pulse_duration_D = float(mmeta['inlet_duration_D'])
    initial_dt = min(cfg.max_advective_cfl / max(advective_rate, 1e-30),
                     pulse_duration_D / cfg.min_steps_per_pulse,
                     (pulse_duration_D / 4.0) / cfg.min_steps_per_quarter_pulse)
    base_steps = max(2, int(np.ceil(t_D[-1] / initial_dt)))
    if base_steps > cfg.max_steps:
        raise RuntimeError(
            f"DNS case ({tag}) needs {base_steps:,} baseline steps, exceeding "
            f"max_steps={cfg.max_steps:,}. Increase the step budget or use more computing resources; "
            "For quick tests, consider a coarser compatible grid; for publication, increase the step budget.")

    # Spatial-resolution diagnostic: temporal step selection does not remove
    # first-order upwind diffusion at large local cell Peclet numbers.
    u_max = float(np.max(np.abs(u_face)))
    v_max = float(np.max(np.abs(v_face)))
    k_over_c = float(case.k_B / case.C_B)
    max_cell_pe = Pe_f * max(u_max * dx, v_max * dy) / k_over_c
    diffusivity = np.asarray(cell_conductivity / cell_storage, dtype=float)
    diffusion_rate = epsilon**-2 * float(np.max(diffusivity)) * (dx**-2 + dy**-2)
    if max_cell_pe > 1.0:
        print(f"  Note: maximum fluid cell Peclet number {max_cell_pe:.2f} exceeds 1.", flush=True)

    selected_mask = np.zeros(len(t_D), dtype=bool)
    selected_mask[selected_idx] = True
    dt = float(t_D[-1] / base_steps)
    actual_cfl = float(dt * advective_rate)
    actual_fourier = float(dt * diffusion_rate)
    pulse_steps = float(pulse_duration_D / dt)
    print(f"  Single DNS integration: {base_steps:,} steps, dt_D={dt:.5g}, "
          f"advective CFL={actual_cfl:.3g}, steps/pulse={pulse_steps:.1f}", flush=True)
    Tbar_dns, fields, energy, flux_integral, timing = solve_streaming_bdf2(
        A_dns, cell_storage, rhs_bc, epsilon, float(grid["mofa_cell_volume"]), t_D, dt,
        inlet_value_D, st["Pavg"], selected_mask, phase, case.Theta_T,
        max(1, base_steps // max(1, cfg.progress_updates)),
    )
    if (timing["last_linear_residual"] > cfg.linear_residual_tol or
            timing["sampled_max_linear_residual"] > cfg.linear_residual_tol):
        raise RuntimeError(f"DNS discrete linear residual exceeds {cfg.linear_residual_tol:.1e}: {timing}.")
    if timing["energy_imbalance"] > cfg.max_relative_energy_budget_error:
        raise RuntimeError(
            f"DNS case ({tag}) independent energy-budget defect "
            f"{timing['energy_imbalance']:.3e} exceeds "
            f"{cfg.max_relative_energy_budget_error:.1e}. "
            "Do not accept this DNS result without resolving the balance.")
    if actual_cfl > cfg.max_advective_cfl * (1.0 + 1e-12):
        raise RuntimeError('DNS advective CFL exceeds its configured limit.')
    # Preserve the full solver precision for near-1e-6 MoFA/DNS comparisons.
    selected_fields = np.stack([fields[i] for i in selected_idx]).astype(np.float64)
    if not (np.isfinite(Tbar_dns).all() and np.isfinite(selected_fields).all()
            and np.isfinite(energy).all() and np.isfinite(flux_integral).all()):
        raise FloatingPointError(f"DNS case ({tag}) contains non-finite saved data.")

    timing["assembly_time"] = float(assembly_time)
    timing["total_with_assembly"] = float(assembly_time + timing["factor_time"] + timing["march_time"])
    dns_file = paths.dns
    dns_meta = {
        "format_version": 66,
        "module_version": MODULE_VERSION,
        "case_tag": tag,
        "pulse_kind": mmeta["pulse_kind"],
        "pulse_clock": mmeta["pulse_clock"],
                        "inlet_duration_D": float(mmeta["inlet_duration_D"]),
        "inlet_duration_crossings": float(mmeta["inlet_duration_crossings"]),
        "observation_crossings": float(mmeta["observation_crossings"]),
        "flow_sha256": flow_sha256,
        "mofa_sha256": mofa_sha256,
        "mofa_input_sha256": _mofa_input_sha256(mofa_file),
        "mofa_case_file": str(mofa_file),
        "Pe_B": float(mmeta["Pe_B"]), "Pe_f": Pe_f, "epsilon": epsilon, "omega": omega,
        "time_mapping": "t_D = t_MoFA / omega",
        "integrator": "backward Euler first step, fixed-step BDF2 thereafter",
        "numerical_configuration": asdict(cfg),
        "achieved_advective_cfl": actual_cfl,
        "achieved_diffusive_fourier_sum": actual_fourier,
        "max_fluid_cell_peclet": float(max_cell_pe),
        "steps_per_pulse": pulse_steps,
        "time_step_selection": {
            "method": "single_run_advective_CFL_and_pulse_duration",
            "baseline_CFL": float(cfg.max_advective_cfl),
            "minimum_steps_per_pulse": int(cfg.min_steps_per_pulse),
            "minimum_steps_per_quarter_pulse": int(cfg.min_steps_per_quarter_pulse),
            "dt_D": dt,
            "n_steps": int(base_steps),
            "advective_rate_D": float(advective_rate),
            "pulse_duration_D": pulse_duration_D,
        },
        "energy_imbalance": float(timing["energy_imbalance"]),
        "timings_seconds": {k: float(v) for k, v in timing.items()},
    }
    tmp_dns_file = dns_file.with_name(dns_file.stem + ".writing.npz")
    np.savez_compressed(
        tmp_dns_file, t_D=t_D, t_mofa=t_mofa, Tbar_dns=Tbar_dns, selected_idx=selected_idx,
        selected_fields_common=selected_fields, energy=energy, flux_integral=flux_integral,
        metadata_json=np.array(json.dumps(dns_meta)),
    )
    tmp_dns_file.replace(dns_file)
    print(f"  DNS complete: dt_D={dt:.5g}, steps={base_steps:,}, "
          f"CFL={actual_cfl:.3g}; assembly/factorization/march = "
          f"{assembly_time:.2f}/{timing['factor_time']:.2f}/{timing['march_time']:.2f} s",flush=True)
    return {"tag": tag, "case_file": str(dns_file), "meta": dns_meta}

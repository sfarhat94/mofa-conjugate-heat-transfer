from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Tuple
import json
import math

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import scipy.optimize as spo
import scipy.spatial as sps
import scipy.stats as stats

@dataclass(frozen=True)
class GeometryConfig:
    """Parameters that control only the mesh-independent porous geometry."""

    # Domain dimensions in units of the nominal grain diameter.
    Lx: float = 40.0
    Ly: float = 12.0

    # Single source of truth for the MoFA/DNS averaging-region width (units: d0).
    averaging_region_width_d0: float = 2.0
    nominal_grain_diameter: float = 1.0
    target_porosity: float = 0.45

    radius_coefficient_of_variation: float = 0.30
    minimum_radius_ratio: float = 0.5
    maximum_radius_ratio: float = 1.5
    minimum_gap_fraction: float = 0.08

    random_seed: int = 1
    number_of_candidates: int = 4
    inflation_stages: int = 20
    monte_carlo_sweeps: int = 150
    void_probe_count: int = 50_000

    weight_void_99: float = 0.35
    weight_void_999: float = 0.20
    weight_hexatic_order: float = 0.35
    weight_low_k_structure: float = 0.10

    # Meandering grain-free central channel (hard geometric constraint).
    # Constant vertical opening of 2 * central_channel_half_width_d0 at every x;
    # smooth periodic centerline with two sinusoidal components.
    # Disks must remain outside this corridor, allowing for centerline curvature.
    central_channel_half_width_d0: float = 0.5
    channel_amplitude_1_d0: float = 0.50
    channel_wavenumber_1: int = 5
    channel_phase_1: float = 0.1
    channel_amplitude_2_d0: float = 0.4
    channel_wavenumber_2: int = 8
    channel_phase_2: float = 0.6
    central_channel_grain_margin_d0: float = 0.1
    fast_channel_min_speed_ratio: float = 1.25

    figure_dpi: int = 400


def periodic_pair_geometry(
    centers: np.ndarray,
    Lx: float,
    Ly: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return pair indices and periodic minimum-image displacements."""
    ii, jj = np.triu_indices(len(centers), 1)
    dx = centers[ii, 0] - centers[jj, 0]
    dy = centers[ii, 1] - centers[jj, 1]
    dx -= Lx * np.round(dx / Lx)
    dy -= Ly * np.round(dy / Ly)
    return ii, jj, dx, dy

def radius_multipliers(
    number_of_grains: int,
    target_cv: float,
    lower_ratio: float,
    upper_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Construct shuffled clipped-lognormal multipliers with the requested CV."""
    if target_cv == 0.0:
        return np.ones(number_of_grains)

    probabilities = (np.arange(number_of_grains) + 0.5) / number_of_grains
    normal_quantiles = stats.norm.ppf(probabilities)
    rng.shuffle(normal_quantiles)

    def coefficient_of_variation(log_standard_deviation: float) -> float:
        values = np.exp(log_standard_deviation * normal_quantiles)
        values = np.clip(values, lower_ratio, upper_ratio)
        return float(values.std() / values.mean())

    maximum_cv = coefficient_of_variation(3.0)
    if target_cv > maximum_cv:
        raise ValueError(
            f"The requested radius CV {target_cv:g} exceeds the maximum "
            f"attainable value {maximum_cv:g} for the selected clipping limits."
        )

    log_standard_deviation = spo.brentq(
        lambda value: coefficient_of_variation(value) - target_cv,
        1.0e-12,
        3.0,
    )
    values = np.exp(log_standard_deviation * normal_quantiles)
    values = np.clip(values, lower_ratio, upper_ratio)
    return values / values.mean()

def construct_radii(
    config: GeometryConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a polydisperse radius set with exact target solid area."""
    solid_fraction = 1.0 - config.target_porosity
    nominal_radius = 0.5 * config.nominal_grain_diameter

    number_of_grains = max(
        8,
        int(round(
            solid_fraction * config.Lx * config.Ly
            / (
                np.pi
                * nominal_radius**2
                * (1.0 + config.radius_coefficient_of_variation**2)
            )
        )),
    )

    multipliers = radius_multipliers(
        number_of_grains,
        config.radius_coefficient_of_variation,
        config.minimum_radius_ratio,
        config.maximum_radius_ratio,
        rng,
    )
    radius_scale = math.sqrt(
        solid_fraction * config.Lx * config.Ly
        / (np.pi * np.dot(multipliers, multipliers))
    )
    return radius_scale * multipliers

def overlap_energy_and_gradient(
    flattened_centers: np.ndarray,
    radii: np.ndarray,
    Lx: float,
    Ly: float,
    minimum_gap: float,
    growth_factor: float,
) -> Tuple[float, np.ndarray]:
    """Harmonic overlap energy and analytical gradient."""
    number_of_grains = len(radii)
    centers = flattened_centers.reshape(number_of_grains, 2)
    ii, jj, dx, dy = periodic_pair_geometry(centers, Lx, Ly)

    distance = np.sqrt(dx**2 + dy**2 + 1.0e-30)
    required_distance = growth_factor * (
        radii[ii] + radii[jj] + minimum_gap
    )
    overlap = np.maximum(required_distance - distance, 0.0)
    energy = 0.5 * float(overlap @ overlap)

    coefficient = np.zeros_like(distance)
    active = overlap > 0.0
    coefficient[active] = -overlap[active] / distance[active]

    gradient = np.zeros_like(centers)
    gradient_x = coefficient * dx
    gradient_y = coefficient * dy
    np.add.at(gradient[:, 0], ii, gradient_x)
    np.add.at(gradient[:, 0], jj, -gradient_x)
    np.add.at(gradient[:, 1], ii, gradient_y)
    np.add.at(gradient[:, 1], jj, -gradient_y)
    return energy, gradient.ravel()

def minimum_surface_gap(
    centers: np.ndarray,
    radii: np.ndarray,
    Lx: float,
    Ly: float,
) -> float:
    """Return the smallest periodic surface-to-surface grain gap."""
    ii, jj, dx, dy = periodic_pair_geometry(centers, Lx, Ly)
    gaps = np.hypot(dx, dy) - radii[ii] - radii[jj]
    return float(gaps.min())

def inflate_and_relax(
    radii: np.ndarray,
    config: GeometryConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one overlap-free candidate by staged stochastic inflation."""
    number_of_grains = len(radii)
    minimum_gap = (
        config.minimum_gap_fraction * config.nominal_grain_diameter
    )

    centers = rng.uniform(
        [0.0, 0.0],
        [config.Lx, config.Ly],
        size=(number_of_grains, 2),
    )
    flattened = centers.ravel()

    growth_factors = np.geomspace(0.18, 1.0, config.inflation_stages)
    for stage, growth_factor in enumerate(growth_factors):
        if stage > 0:
            perturbation_scale = (
                0.05
                * config.nominal_grain_diameter
                * (1.0 - growth_factor) ** 1.2
            )
            centers = flattened.reshape(number_of_grains, 2)
            centers += rng.normal(
                scale=perturbation_scale,
                size=centers.shape,
            )
            centers %= [config.Lx, config.Ly]
            flattened = centers.ravel()

        result = spo.minimize(
            overlap_energy_and_gradient,
            flattened,
            args=(
                radii,
                config.Lx,
                config.Ly,
                minimum_gap,
                growth_factor,
            ),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": 350,
                "ftol": 1.0e-14,
                "gtol": 1.0e-10,
                "maxls": 50,
            },
        )
        centers = result.x.reshape(number_of_grains, 2)
        centers %= [config.Lx, config.Ly]
        flattened = centers.ravel()

    actual_gap = minimum_surface_gap(
        centers,
        radii,
        config.Lx,
        config.Ly,
    )
    if actual_gap < minimum_gap - 1.0e-7:
        raise RuntimeError(
            f"Inflation failed: minimum gap {actual_gap:g}, "
            f"required {minimum_gap:g}."
        )
    return centers

def hard_disk_monte_carlo(
    centers: np.ndarray,
    radii: np.ndarray,
    config: GeometryConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mix an overlap-free packing using constraint-preserving random moves."""
    centers = centers.copy()
    number_of_grains = len(radii)
    minimum_gap = (
        config.minimum_gap_fraction * config.nominal_grain_diameter
    )
    step_size = 0.05 * config.nominal_grain_diameter
    accepted = 0
    attempted = 0

    for sweep in range(config.monte_carlo_sweeps):
        for grain in rng.permutation(number_of_grains):
            proposal = centers[grain] + rng.normal(scale=step_size, size=2)
            proposal %= [config.Lx, config.Ly]

            displacement = proposal - centers
            displacement[:, 0] -= config.Lx * np.round(
                displacement[:, 0] / config.Lx
            )
            displacement[:, 1] -= config.Ly * np.round(
                displacement[:, 1] / config.Ly
            )
            distance = np.hypot(
                displacement[:, 0],
                displacement[:, 1],
            )
            distance[grain] = np.inf

            required_distance = radii[grain] + radii + minimum_gap
            if np.all(distance >= required_distance - 1.0e-12):
                centers[grain] = proposal
                accepted += 1
            attempted += 1

        if (sweep + 1) % 25 == 0:
            acceptance_rate = accepted / max(attempted, 1)
            if acceptance_rate < 0.15:
                step_size *= 0.75
            elif acceptance_rate > 0.40:
                step_size *= 1.25
            accepted = 0
            attempted = 0

    return centers

def nearest_surface_clearance(
    points: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
    Lx: float,
    Ly: float,
    chunk_size: int = 4_000,
) -> np.ndarray:
    """Distance from each continuous point to the nearest grain surface."""
    clearances = []
    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        dx = chunk[:, None, 0] - centers[None, :, 0]
        dy = chunk[:, None, 1] - centers[None, :, 1]
        dx -= Lx * np.round(dx / Lx)
        dy -= Ly * np.round(dy / Ly)
        distance_to_surface = np.sqrt(dx**2 + dy**2) - radii[None, :]
        clearances.append(distance_to_surface.min(axis=1))
    return np.concatenate(clearances)

def mean_hexatic_order(
    centers: np.ndarray,
    Lx: float,
    Ly: float,
) -> float:
    """Mean magnitude of the local sixfold bond-order parameter."""
    tree = sps.cKDTree(centers, boxsize=[Lx, Ly])
    _, neighbor_indices = tree.query(centers, k=7)
    neighbors = centers[neighbor_indices[:, 1:]]

    displacement = neighbors - centers[:, None, :]
    displacement[..., 0] -= Lx * np.round(displacement[..., 0] / Lx)
    displacement[..., 1] -= Ly * np.round(displacement[..., 1] / Ly)
    angles = np.arctan2(displacement[..., 1], displacement[..., 0])
    local_order = np.abs(np.mean(np.exp(6.0j * angles), axis=1))
    return float(local_order.mean())

def low_wave_number_structure(
    centers: np.ndarray,
    Lx: float,
    Ly: float,
) -> float:
    """Mean structure factor over the smallest nonzero periodic modes."""
    values = []
    number_of_grains = len(centers)
    for mode_x in range(-2, 3):
        for mode_y in range(-2, 3):
            if mode_x == 0 and mode_y == 0:
                continue
            phase = 2.0 * np.pi * (
                mode_x * centers[:, 0] / Lx
                + mode_y * centers[:, 1] / Ly
            )
            density_mode = np.exp(1.0j * phase).sum()
            values.append(abs(density_mode) ** 2 / number_of_grains)
    return float(np.mean(values))

def evaluate_candidate(
    centers: np.ndarray,
    radii: np.ndarray,
    config: GeometryConfig,
    probe_points: np.ndarray,
) -> Dict[str, float]:
    """Evaluate void size, local order, and constraint satisfaction."""
    clearance = nearest_surface_clearance(
        probe_points,
        centers,
        radii,
        config.Lx,
        config.Ly,
    )
    pore_clearance = clearance[clearance > 0.0]

    return {
        "void_99": float(np.quantile(pore_clearance, 0.99)),
        "void_999": float(np.quantile(pore_clearance, 0.999)),
        "sampled_void_maximum": float(pore_clearance.max()),
        "hexatic_order": mean_hexatic_order(
            centers,
            config.Lx,
            config.Ly,
        ),
        "low_k_structure": low_wave_number_structure(
            centers,
            config.Lx,
            config.Ly,
        ),
        "minimum_gap": minimum_surface_gap(
            centers,
            radii,
            config.Lx,
            config.Ly,
        ),
    }

def assign_selection_scores(
    candidates: List[Dict[str, object]],
    config: GeometryConfig,
) -> int:
    """Normalize diagnostics across candidates and return the best index."""
    diagnostic_names = (
        "void_99",
        "void_999",
        "hexatic_order",
        "low_k_structure",
    )
    weights = np.array([
        config.weight_void_99,
        config.weight_void_999,
        config.weight_hexatic_order,
        config.weight_low_k_structure,
    ])
    weights /= weights.sum()

    values = np.array([
        [candidate["diagnostics"][name] for name in diagnostic_names]
        for candidate in candidates
    ])
    lower = values.min(axis=0)
    upper = values.max(axis=0)
    normalized = (values - lower) / (upper - lower + 1.0e-15)
    scores = normalized @ weights

    for candidate, score in zip(candidates, scores):
        candidate["score"] = float(score)
    return int(np.argmin(scores))

def generate_geometry(
    config: GeometryConfig,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]], int]:
    """Generate independent periodic packings and return the selected geometry."""
    master_rng = np.random.default_rng(config.random_seed)
    radii = construct_radii(config, master_rng)
    probe_points = master_rng.uniform(
        [0.0, 0.0],
        [config.Lx, config.Ly],
        size=(config.void_probe_count, 2),
    )

    candidates: List[Dict[str, object]] = []
    for _ in range(config.number_of_candidates):
        candidate_seed = int(master_rng.integers(0, 2**63 - 1))
        candidate_rng = np.random.default_rng(candidate_seed)

        centers = inflate_and_relax(radii, config, candidate_rng)
        centers = hard_disk_monte_carlo(
            centers,
            radii,
            config,
            candidate_rng,
        )
        candidates.append({
            "centers": centers,
            "diagnostics": evaluate_candidate(
                centers,
                radii,
                config,
                probe_points,
            ),
            "seed": candidate_seed,
        })

    selected_index = assign_selection_scores(candidates, config)
    selected_centers = candidates[selected_index]["centers"]
    return selected_centers, radii, candidates, selected_index

def central_channel_geometry(config: GeometryConfig):
    """More meandering, smoothly periodic central corridor, vertical width 1.0 d0."""
    D = config.nominal_grain_diameter
    h = config.central_channel_half_width_d0 * D
    margin = config.central_channel_grain_margin_d0 * D
    descriptor = {
        "base_y": 0.5 * config.Ly,
        "amplitude_1": config.channel_amplitude_1_d0 * D,
        "phase_1": config.channel_phase_1,
        "mode_1": config.channel_wavenumber_1,
        "amplitude_2": config.channel_amplitude_2_d0 * D,
        "phase_2": config.channel_phase_2,
        "mode_2": config.channel_wavenumber_2,
    }
    return [descriptor], h, margin


def protected_centerline(x: np.ndarray, config: GeometryConfig) -> np.ndarray:
    """Periodic channel centerline, equal at inlet and outlet."""
    D = config.nominal_grain_diameter
    return (0.5*config.Ly
            + config.channel_amplitude_1_d0*D*np.sin(2*np.pi*config.channel_wavenumber_1*np.asarray(x)/config.Lx+config.channel_phase_1)
            + config.channel_amplitude_2_d0*D*np.sin(2*np.pi*config.channel_wavenumber_2*np.asarray(x)/config.Lx+config.channel_phase_2))


def protected_centerline_slope(x: np.ndarray, config: GeometryConfig) -> np.ndarray:
    """Derivative dy_center/dx for the continuous clearance constraint."""
    D = config.nominal_grain_diameter
    return (config.channel_amplitude_1_d0*D*(2*np.pi*config.channel_wavenumber_1/config.Lx)*np.cos(2*np.pi*config.channel_wavenumber_1*np.asarray(x)/config.Lx+config.channel_phase_1)
          + config.channel_amplitude_2_d0*D*(2*np.pi*config.channel_wavenumber_2/config.Lx)*np.cos(2*np.pi*config.channel_wavenumber_2*np.asarray(x)/config.Lx+config.channel_phase_2))


def protected_centerline_lipschitz(config: GeometryConfig) -> float:
    """Rigorous global |dy_center/dx| bound from the two harmonic amplitudes."""
    D = config.nominal_grain_diameter
    return (abs(config.channel_amplitude_1_d0*D)*2*np.pi*config.channel_wavenumber_1/config.Lx
          + abs(config.channel_amplitude_2_d0*D)*2*np.pi*config.channel_wavenumber_2/config.Lx)


def central_channel_min_clearance(centers, radii, config):
    """Conservative signed grain-edge clearance to the full curved corridor.

    For every grain-center x_i, a circle spans |x-x_i|<=r_i. A global
    Lipschitz bound M guarantees |y_c(x)-y_c(x_i)| <= M r_i, even when a
    grain crosses x=0/Lx. Thus requiring |y_i-y_c(x_i)| >= h+(1+M)r_i
    + margin strictly protects EVERY point in the corridor, not just its
    rasterized centerline.
    """
    h = config.central_channel_half_width_d0*config.nominal_grain_diameter
    M = protected_centerline_lipschitz(config)
    return float(np.min(np.abs(centers[:,1]-protected_centerline(centers[:,0], config))
                        -(1.0+M)*radii-h))


def enforce_open_central_channel(centers, radii, config):
    """Constrained relaxation of grain centers outside the curved corridor.

    Keep the radii and target porosity unchanged, maintain the minimum
    periodic grain gap, and reject any packing that violates the continuous
    geometry clearance. The channel meanders but is always grain-free.
    """
    centers = np.asarray(centers,float).copy()
    N=len(radii)
    ii,jj=np.triu_indices(N,1)
    D=config.nominal_grain_diameter
    h=config.central_channel_half_width_d0*D
    margin=config.central_channel_grain_margin_d0*D
    M=protected_centerline_lipschitz(config)
    minimum_gap=config.minimum_gap_fraction*D
    required_pairs=radii[ii]+radii[jj]+minimum_gap
    required_side=(1.0+M)*radii+h+margin

    yc=protected_centerline(centers[:,0],config)
    delta=centers[:,1]-yc
    signs=np.where(delta>=0.0,1.0,-1.0)
    centers[:,1]+=signs*np.maximum(required_side-np.abs(delta),0.0)
    centers%=np.array([config.Lx,config.Ly])

    def energy_gradient(flattened):
        c=flattened.reshape(N,2)
        dx=c[ii,0]-c[jj,0]
        dy=c[ii,1]-c[jj,1]
        dx-=config.Lx*np.round(dx/config.Lx)
        dy-=config.Ly*np.round(dy/config.Ly)
        distance=np.sqrt(dx*dx+dy*dy+1e-30)
        pair_overlap=np.maximum(required_pairs-distance,0.0)
        energy=0.5*float(pair_overlap@pair_overlap)
        coeff=-pair_overlap/distance
        g=np.zeros_like(c)
        np.add.at(g[:,0],ii,coeff*dx)
        np.add.at(g[:,0],jj,-coeff*dx)
        np.add.at(g[:,1],ii,coeff*dy)
        np.add.at(g[:,1],jj,-coeff*dy)

        ddy=c[:,1]-protected_centerline(c[:,0],config)
        direction=np.where(ddy>=0.0,1.0,-1.0)
        side_overlap=np.minimum(np.abs(ddy)-required_side,0.0)
        wall_weight=15.0
        energy+=0.5*wall_weight*float(side_overlap@side_overlap)
        derivative=wall_weight*side_overlap*direction
        g[:,1]+=derivative
        g[:,0]-=derivative*protected_centerline_slope(c[:,0],config)
        return energy,g.ravel()

    for attempt in range(5):
        solution=spo.minimize(energy_gradient,centers.ravel(),jac=True,method='L-BFGS-B',
               options={'maxiter':6000,'ftol':1e-16,'gtol':1e-11,'maxls':60})
        centers=solution.x.reshape(N,2)
        centers%=np.array([config.Lx,config.Ly])
        gap=minimum_surface_gap(centers,radii,config.Lx,config.Ly)
        clearance=central_channel_min_clearance(centers,radii,config)
        if gap>=minimum_gap-1e-7 and clearance>=margin-1e-7:
            return centers
    raise RuntimeError('Could not preserve full meandering corridor and grain gaps. '
                       f'Minimum grain gap={gap:.6g}; channel margin={clearance:.6g}; '
                       f'required={minimum_gap:.6g}, {margin:.6g}.')


def periodic_center_displacement(
    original: np.ndarray,
    updated: np.ndarray,
    Lx: float,
    Ly: float,
) -> np.ndarray:
    displacement = np.asarray(updated) - np.asarray(original)
    displacement[:, 0] -= Lx * np.round(displacement[:, 0] / Lx)
    displacement[:, 1] -= Ly * np.round(displacement[:, 1] / Ly)
    return np.linalg.norm(displacement, axis=1)


def build_geometry(geometry_cfg: GeometryConfig, paths):
    """Generate, audit and save the continuous geometry."""
    OUTPUT_FILE = paths.geometry
    FIGURE_DIR = paths.figures

    if not (geometry_cfg.Lx > 0.0 and geometry_cfg.Ly > 0.0 and geometry_cfg.nominal_grain_diameter > 0.0):
        raise ValueError("Domain dimensions and nominal_grain_diameter must be positive.")
    if not (0.0 < geometry_cfg.target_porosity < 1.0):
        raise ValueError("target_porosity must lie strictly between 0 and 1.")
    # Check the requested square regions before generating the grain packing.
    if not (np.isfinite(geometry_cfg.averaging_region_width_d0) and geometry_cfg.averaging_region_width_d0 > 0):
        raise ValueError("averaging_region_width_d0 must be finite and positive.")
    for length, axis in ((geometry_cfg.Lx, "Lx"), (geometry_cfg.Ly, "Ly")):
        quotient = length / geometry_cfg.averaging_region_width_d0
        if not np.isclose(quotient, round(quotient), atol=1e-10, rtol=1e-10):
            raise ValueError(f"The averaging width must divide {axis} exactly; got {quotient:g} regions.")
    print(f"Shared averaging regions: width={geometry_cfg.averaging_region_width_d0:g} d0; "
          f"{int(round(geometry_cfg.Lx/geometry_cfg.averaging_region_width_d0))} x "
          f"{int(round(geometry_cfg.Ly/geometry_cfg.averaging_region_width_d0))} squares")

    if (geometry_cfg.central_channel_half_width_d0 <= 0.0 or
            geometry_cfg.central_channel_grain_margin_d0 < 0.0 or
            2.0*(geometry_cfg.central_channel_half_width_d0 + geometry_cfg.central_channel_grain_margin_d0) >= geometry_cfg.Ly):
        raise ValueError("The central channel and clearance margin must fit inside Ly.")
    if not (isinstance(geometry_cfg.channel_wavenumber_1, int) and geometry_cfg.channel_wavenumber_1 >= 1 and
            isinstance(geometry_cfg.channel_wavenumber_2, int) and geometry_cfg.channel_wavenumber_2 >= 1):
        raise ValueError("Channel wavenumbers must be positive integers for periodicity.")
    if sum((abs(geometry_cfg.channel_amplitude_1_d0), abs(geometry_cfg.channel_amplitude_2_d0))) + geometry_cfg.central_channel_half_width_d0 + geometry_cfg.central_channel_grain_margin_d0 >= 0.5 * geometry_cfg.Ly:
        raise ValueError("The meandering channel is too close to the periodic y boundary.")
    if geometry_cfg.minimum_gap_fraction < 0.0:
        raise ValueError("minimum_gap_fraction cannot be negative.")
    if geometry_cfg.number_of_candidates < 1 or geometry_cfg.inflation_stages < 2 or geometry_cfg.void_probe_count < 1:
        raise ValueError("Geometry-search counts must be positive and inflation_stages must be at least 2.")
    t0 = perf_counter()
    base_centers, radii, candidates, selected_index = generate_geometry(geometry_cfg)
    selected = candidates[selected_index]

    channels, corridor_half_width, corridor_margin = central_channel_geometry(geometry_cfg)
    centers = enforce_open_central_channel(base_centers, radii, geometry_cfg)
    generation_time = perf_counter() - t0

    # Re-evaluate geometry diagnostics after channelization.  The probe set is
    # deterministic but independent of the candidate-selection probe set.
    probe_rng = np.random.default_rng(geometry_cfg.random_seed + 1)
    probe_points = probe_rng.uniform(
        [0.0, 0.0], [geometry_cfg.Lx, geometry_cfg.Ly], size=(geometry_cfg.void_probe_count, 2)
    )
    diagnostics = evaluate_candidate(centers, radii, geometry_cfg, probe_points)

    continuous_porosity = 1.0 - np.pi * np.dot(radii, radii) / (geometry_cfg.Lx * geometry_cfg.Ly)
    requested_gap = geometry_cfg.minimum_gap_fraction * geometry_cfg.nominal_grain_diameter
    realized_gap = minimum_surface_gap(centers, radii, geometry_cfg.Lx, geometry_cfg.Ly)
    corridor_clearance = central_channel_min_clearance(centers, radii, geometry_cfg)
    if corridor_clearance < corridor_margin - 1e-7:
        raise RuntimeError("A grain crosses into the protected mid-height channel.")
    center_shift = periodic_center_displacement(
        base_centers, centers, geometry_cfg.Lx, geometry_cfg.Ly
    )

    if not np.isclose(continuous_porosity, geometry_cfg.target_porosity, rtol=0.0, atol=1e-12):
        raise RuntimeError("The continuous porosity does not match the target.")
    if realized_gap < requested_gap - 1e-7:
        raise RuntimeError("The channelized geometry violates the minimum-gap constraint.")
    if not np.allclose(
        np.sort(radii),
        np.sort(construct_radii(geometry_cfg, np.random.default_rng(geometry_cfg.random_seed))),
        rtol=0.0,
        atol=1e-12,
    ):
        raise RuntimeError("Channel imprinting unexpectedly changed the grain-radius set.")

    print("Selected porous geometry with a protected narrower, more meandering central channel")
    print(f"  domain / d_0                      : {geometry_cfg.Lx:.3g} x {geometry_cfg.Ly:.3g}")
    print(f"  grains                          : {len(radii):d}")
    print(f"  continuous porosity             : {continuous_porosity:.6f}")
    print(f"  minimum surface gap / d_0         : {realized_gap / geometry_cfg.nominal_grain_diameter:.6f}")
    print(f"  radius mean and CV / d_0          : {np.mean(radii) / geometry_cfg.nominal_grain_diameter:.6f}, {np.std(radii) / np.mean(radii):.6f}")
    print(f"  selected base-candidate score   : {float(selected['score']):.6f}")
    print(f"  central channel width / d0        : {2*corridor_half_width/geometry_cfg.nominal_grain_diameter:.3f}")
    print(f"  centerline excursion / d0        : {np.ptp(protected_centerline(np.linspace(0,geometry_cfg.Lx,2049),geometry_cfg))/geometry_cfg.nominal_grain_diameter:.3f}")
    print(f"  global centerline slope bound    : {protected_centerline_lipschitz(geometry_cfg):.4f}")
    print(f"  minimum grain-edge margin / d0 : {corridor_clearance/geometry_cfg.nominal_grain_diameter:.6f}")
    print(f"  grain centers adjusted / d0    : mean={np.mean(center_shift):.4f}, "
          f"max={np.max(center_shift):.4f}")
    print(f"  generation time                 : {generation_time:.3f} s")
    metadata = {
        "format_version": 10,
        "configuration": asdict(geometry_cfg),
        "selected_candidate_index": int(selected_index),
        "selected_candidate_seed": int(selected["seed"]),
        "selected_score": float(selected["score"]),
        "base_candidate_diagnostics": {
            key: float(value) for key, value in selected["diagnostics"].items()
        },
        "diagnostics": {key: float(value) for key, value in diagnostics.items()},
        "continuous_porosity": float(continuous_porosity),
        "mean_grain_radius": float(np.mean(radii)),
        "mean_grain_diameter": float(2.0 * np.mean(radii)),
        "channelization": {
            "method": "hard grain-exclusion from a meandering periodic centerline with conservative curvature-aware clearance",
            "n_channels": 1,
            "channels": channels,
            "central_y": float(0.5*geometry_cfg.Ly),
            "protected_half_width": float(corridor_half_width),
            "grain_edge_clearance_margin": float(corridor_margin),
            "verified_minimum_clearance": float(corridor_clearance),
            "mean_center_displacement": float(np.mean(center_shift)),
            "max_center_displacement": float(np.max(center_shift)),
            "radii_changed": False,
            "porosity_changed": False,
            "diagnostic_half_width": float(corridor_half_width),
            "channel_width_d0": float(2*corridor_half_width/geometry_cfg.nominal_grain_diameter),
            "channel_centerline_lipschitz": float(protected_centerline_lipschitz(geometry_cfg)),
            "minimum_required_speed_ratio": float(geometry_cfg.fast_channel_min_speed_ratio),
        },
        "generation_time_seconds": float(generation_time),
        "figure_export": {
            "directory": str(FIGURE_DIR),
            "png_dpi": int(geometry_cfg.figure_dpi),
            "formats": ["png"],
        },
    }

    np.savez_compressed(
        OUTPUT_FILE,
        grain_centers=centers,
        grain_radii=radii,
        metadata_json=np.array(json.dumps(metadata)),
    )
    print(f"Saved geometry: {OUTPUT_FILE}")
    return OUTPUT_FILE

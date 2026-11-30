from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, Tuple
import json

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from matplotlib.patches import Circle
from .io import _sha256
@dataclass(frozen=True)
class FlowConfig:
    """Parameters that belong only to rasterization and the flow solve."""

    cells_per_grain: int = 50
    velocity_scale: float = 1.0
    figure_dpi: int = 400



@dataclass
class FlowGrid:
    Lx: float
    Ly: float
    Nx: int
    Ny: int
    dx: float
    dy: float
    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    cell_area: float
    n_cells: int
    directions: Tuple[Tuple[int, int], ...]


def _nearest_positive_int(value: float, name: str) -> int:
    rounded = int(round(float(value)))
    if rounded < 1 or not np.isclose(value, rounded, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{name} must be a positive integer; got {value:.12g}.")
    return rounded


def make_grid_from_geometry(Lx: float, Ly: float, grain_diameter: float, flow_cfg: FlowConfig) -> FlowGrid:
    grains_x = _nearest_positive_int(Lx / grain_diameter, "Lx / grain_diameter")
    grains_y = _nearest_positive_int(Ly / grain_diameter, "Ly / grain_diameter")
    Nx = grains_x * int(flow_cfg.cells_per_grain)
    Ny = grains_y * int(flow_cfg.cells_per_grain)
    dx, dy = Lx / Nx, Ly / Ny
    x = (np.arange(Nx) + 0.5) * dx
    y = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y)
    return FlowGrid(
        Lx=float(Lx), Ly=float(Ly), Nx=Nx, Ny=Ny, dx=dx, dy=dy,
        x=x, y=y, X=X, Y=Y, cell_area=dx * dy, n_cells=Nx * Ny,
        directions=((1, 0), (-1, 0), (0, 1), (0, -1)),
    )


def grid_metadata(grid: FlowGrid) -> Dict[str, float | int]:
    return {
        "Lx": grid.Lx, "Ly": grid.Ly, "Nx": grid.Nx, "Ny": grid.Ny,
        "dx": grid.dx, "dy": grid.dy, "cell_area": grid.cell_area,
        "n_cells": grid.n_cells,
    }
def _periodic_y_neighbors(iy: int, ix: int, Ny: int, Nx: int):
    """Four-connected neighbors with periodic wrapping only in y."""
    if ix + 1 < Nx:
        yield iy, ix + 1
    if ix - 1 >= 0:
        yield iy, ix - 1
    yield (iy + 1) % Ny, ix
    yield (iy - 1) % Ny, ix


def _fluid_component_summary(fluid_mask: np.ndarray) -> Dict[str, object]:
    """Return fluid-component sizes and x-boundary contacts with periodic y."""
    Ny, Nx = fluid_mask.shape
    visited = np.zeros_like(fluid_mask, dtype=bool)
    components = []
    for iy0 in range(Ny):
        for ix0 in range(Nx):
            if (not fluid_mask[iy0, ix0]) or visited[iy0, ix0]:
                continue
            q = deque([(iy0, ix0)])
            visited[iy0, ix0] = True
            size = 0
            touches_left = False
            touches_right = False
            while q:
                iy, ix = q.popleft()
                size += 1
                touches_left |= (ix == 0)
                touches_right |= (ix == Nx - 1)
                for jy, jx in _periodic_y_neighbors(iy, ix, Ny, Nx):
                    if fluid_mask[jy, jx] and not visited[jy, jx]:
                        visited[jy, jx] = True
                        q.append((jy, jx))
            components.append({
                "size": int(size),
                "touches_left": bool(touches_left),
                "touches_right": bool(touches_right),
            })
    components.sort(key=lambda item: item["size"], reverse=True)
    return {"count": len(components), "components": components}


def _percolating_fluid_mask(fluid_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return fluid components connecting x=0 to x=Lx, with periodic y."""
    Ny, Nx = fluid_mask.shape
    visited = np.zeros_like(fluid_mask, dtype=bool)
    active = np.zeros_like(fluid_mask, dtype=bool)
    n_percolating = 0
    for iy0 in range(Ny):
        for ix0 in range(Nx):
            if (not fluid_mask[iy0, ix0]) or visited[iy0, ix0]:
                continue
            q = deque([(iy0, ix0)])
            visited[iy0, ix0] = True
            cells = []
            touches_left = False
            touches_right = False
            while q:
                iy, ix = q.popleft()
                cells.append((iy, ix))
                touches_left |= (ix == 0)
                touches_right |= (ix == Nx - 1)
                for jy, jx in _periodic_y_neighbors(iy, ix, Ny, Nx):
                    if fluid_mask[jy, jx] and not visited[jy, jx]:
                        visited[jy, jx] = True
                        q.append((jy, jx))
            if touches_left and touches_right:
                n_percolating += 1
                for iy, ix in cells:
                    active[iy, ix] = True
    return active, n_percolating


def staggered_flux_diagnostics(
    fluid_mask: np.ndarray,
    u_face: np.ndarray,
    v_face: np.ndarray,
    dx: float,
    dy: float,
) -> Dict[str, float]:
    """Measure conservation of the exact transport fluxes and periodic seam."""
    div = (
        (u_face[:, 1:] - u_face[:, :-1]) / dx
        + (v_face[1:, :] - v_face[:-1, :]) / dy
    )
    div_fluid = div[fluid_mask]
    q_in = float(np.sum(u_face[:, 0]) * dy)
    q_out = float(np.sum(u_face[:, -1]) * dy)
    scale = max(abs(q_in), abs(q_out), np.finfo(float).eps)
    return {
        "divMaxAbs": float(np.max(np.abs(div_fluid))) if div_fluid.size else 0.0,
        "divRMS": float(np.sqrt(np.mean(div_fluid ** 2))) if div_fluid.size else 0.0,
        "inletFlux": q_in,
        "outletFlux": q_out,
        "boundaryFluxRelativeImbalance": float(abs(q_out - q_in) / scale),
        "periodicVSeamMaxAbs": float(np.max(np.abs(v_face[0, :] - v_face[-1, :]))),
    }


def solve_shared_creeping_flow(
    fluid_mask: np.ndarray,
    dx: float,
    dy: float,
    U0: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Solve pressure-driven creeping flow with periodic transverse boundaries.

    Pressure is prescribed at x=0 and x=Lx, with a homogeneous outside
    velocity-gradient approximation at the open pressure planes. Tangential
    grain-wall velocities use odd ghost reflection at half-cell interfaces;
    normal grain-wall velocities are zero at the suppressed staggered face.
    All y-couplings are periodic. The resulting velocity is normalized to U0.
    """
    Ny, Nx = fluid_mask.shape
    component_info = _fluid_component_summary(fluid_mask)
    active_flow_mask, n_percolating_components = _percolating_fluid_mask(fluid_mask)
    if n_percolating_components < 1:
        raise RuntimeError("No fluid component connects the inlet and outlet pressure boundaries.")

    # Closed or one-sided components have zero steady through-flow and are
    # excluded from the pressure solve. Their velocities remain exactly zero.
    p_map = -np.ones((Ny, Nx), dtype=int)
    p_cells = np.flatnonzero(active_flow_mask.ravel(order="F"))
    for a, p in enumerate(p_cells):
        iy = p % Ny
        ix = p // Ny
        p_map[iy, ix] = a
    n_p = len(p_cells)

    # Vertical faces, including inlet and outlet faces.
    u_map = -np.ones((Ny, Nx + 1), dtype=int)
    n_u = 0
    for iy in range(Ny):
        for ix_face in range(Nx + 1):
            if ix_face == 0:
                keep = active_flow_mask[iy, 0]
            elif ix_face == Nx:
                keep = active_flow_mask[iy, Nx - 1]
            else:
                keep = active_flow_mask[iy, ix_face - 1] and active_flow_mask[iy, ix_face]
            if keep:
                u_map[iy, ix_face] = n_u
                n_u += 1

    # Unique horizontal faces. Face iy_face lies between cells iy_face-1 and
    # iy_face modulo Ny; iy_face=0 is the periodic seam.
    v_map = -np.ones((Ny, Nx), dtype=int)
    n_v = 0
    for iy_face in range(Ny):
        iy_b = (iy_face - 1) % Ny
        iy_t = iy_face
        for ix in range(Nx):
            if active_flow_mask[iy_b, ix] and active_flow_mask[iy_t, ix]:
                v_map[iy_face, ix] = n_v
                n_v += 1

    n_vel = n_u + n_v
    n_unknown = n_vel + n_p
    rows, cols, vals = [], [], []
    rhs = np.zeros(n_unknown)

    mu = 1.0
    p_left, p_right = 1.0, 0.0
    cx, cy = 1.0 / dx ** 2, 1.0 / dy ** 2

    def add(row: int, col: int, value: float) -> None:
        rows.append(row); cols.append(col); vals.append(value)

    # x-velocity momentum equations. The two transverse neighbors wrap in y.
    for iy in range(Ny):
        for ix_face in range(Nx + 1):
            row = u_map[iy, ix_face]
            if row < 0:
                continue
            diag = 0.0
            if ix_face > 0:
                diag += mu * cx
                col = u_map[iy, ix_face - 1]
                if col >= 0:
                    add(row, col, -mu * cx)
            if ix_face < Nx:
                diag += mu * cx
                col = u_map[iy, ix_face + 1]
                if col >= 0:
                    add(row, col, -mu * cx)
            for jy in ((iy - 1) % Ny, (iy + 1) % Ny):
                diag += mu * cy
                col = u_map[jy, ix_face]
                if col >= 0:
                    add(row, col, -mu * cy)
                else:
                    # Tangential no-slip at a horizontal grain face. The wall
                    # is half a grid spacing from this u-center: u_ghost = -u.
                    # The normal wall-face value itself remains exactly zero.
                    diag += mu * cy
            add(row, row, diag)

            if ix_face == 0:
                p_r = p_map[iy, 0]
                dist = 0.5 * dx
                add(row, n_vel + p_r, 1.0 / dist)
                rhs[row] -= p_left / dist
            elif ix_face == Nx:
                p_l = p_map[iy, Nx - 1]
                dist = 0.5 * dx
                add(row, n_vel + p_l, -1.0 / dist)
                rhs[row] += p_right / dist
            else:
                p_l = p_map[iy, ix_face - 1]
                p_r = p_map[iy, ix_face]
                add(row, n_vel + p_l, -1.0 / dx)
                add(row, n_vel + p_r, 1.0 / dx)

    # y-velocity momentum equations. Both the face index and pressure gradient
    # wrap across the transverse seam.
    for iy_face in range(Ny):
        for ix in range(Nx):
            vid = v_map[iy_face, ix]
            if vid < 0:
                continue
            row = n_u + vid
            diag = 0.0
            if ix > 0:
                diag += mu * cx
                cid = v_map[iy_face, ix - 1]
                if cid >= 0:
                    add(row, n_u + cid, -mu * cx)
                else:
                    # Vertical grain face halfway between v-centers:
                    # tangential v_ghost = -v enforces half-cell no-slip.
                    diag += mu * cx
            # At x=0, v is tangential to the *open pressure boundary*.
            # Use the natural zero-normal-gradient approximation, not
            # a fictitious no-slip ghost outside the domain.
            if ix < Nx - 1:
                diag += mu * cx
                cid = v_map[iy_face, ix + 1]
                if cid >= 0:
                    add(row, n_u + cid, -mu * cx)
                else:
                    # Tangential no-slip at a vertical grain face.
                    diag += mu * cx
            # At x=Lx, use the same open-boundary treatment as at x=0.
            for jy_face in ((iy_face - 1) % Ny, (iy_face + 1) % Ny):
                diag += mu * cy
                cid = v_map[jy_face, ix]
                if cid >= 0:
                    add(row, n_u + cid, -mu * cy)
            add(row, row, diag)

            p_b = p_map[(iy_face - 1) % Ny, ix]
            p_t = p_map[iy_face, ix]
            add(row, n_vel + p_b, -1.0 / dy)
            add(row, n_vel + p_t, 1.0 / dy)

    # Cellwise incompressibility using the same periodic face at y=0 and y=Ly.
    for a, p in enumerate(p_cells):
        iy = p % Ny
        ix = p // Ny
        row = n_vel + a
        uid = u_map[iy, ix + 1]
        if uid >= 0:
            add(row, uid, 1.0 / dx)
        uid = u_map[iy, ix]
        if uid >= 0:
            add(row, uid, -1.0 / dx)
        vid = v_map[(iy + 1) % Ny, ix]
        if vid >= 0:
            add(row, n_u + vid, 1.0 / dy)
        vid = v_map[iy, ix]
        if vid >= 0:
            add(row, n_u + vid, -1.0 / dy)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(n_unknown, n_unknown))
    sol = spla.spsolve(A, rhs)
    if not np.all(np.isfinite(sol)):
        raise RuntimeError("The unregularized Stokes solve returned non-finite values.")
    u_active = sol[:n_u]
    v_active = sol[n_u:n_u + n_v]

    u_face = np.zeros((Ny, Nx + 1))
    active_u = u_map >= 0
    u_face[active_u] = u_active[u_map[active_u]]

    v_unique = np.zeros((Ny, Nx))
    active_v = v_map >= 0
    v_unique[active_v] = v_active[v_map[active_v]]
    v_face = np.zeros((Ny + 1, Nx))
    v_face[:Ny, :] = v_unique
    v_face[Ny, :] = v_unique[0, :]

    def faces_to_cells(uf, vf):
        Uxc = 0.5 * (uf[:, :-1] + uf[:, 1:])
        Uyc = 0.5 * (vf[:-1, :] + vf[1:, :])
        Uxc[~active_flow_mask] = 0.0
        Uyc[~active_flow_mask] = 0.0
        return Uxc, Uyc

    Ux, Uy = faces_to_cells(u_face, v_face)
    mean_ux_raw = float(np.mean(Ux[fluid_mask]))
    if mean_ux_raw < 0.0:
        u_face = -u_face
        v_face = -v_face
        Ux = -Ux
        Uy = -Uy
        mean_ux_raw = -mean_ux_raw

    speed = np.sqrt(Ux ** 2 + Uy ** 2)
    max_speed_raw = float(np.max(speed[fluid_mask]))
    if max_speed_raw < 1e-14 or mean_ux_raw < 1e-14:
        raise RuntimeError("Flow normalization failed: velocity magnitude or mean Ux is nearly zero.")

    # Stokes flow is linear: rescale so the maximum pore speed equals U0.
    # This maximum speed is the velocity scale of every Peclet number downstream.
    scale = U0 / max_speed_raw
    mode = "max_speed"
    norm_label = "max |u| = U0"
    peclet_velocity_scale = "maximum pore-speed magnitude"

    u_face *= scale
    v_face *= scale
    Ux *= scale
    Uy *= scale
    conservation = staggered_flux_diagnostics(fluid_mask, u_face, v_face, dx, dy)
    div_tol = 1e-8 * max(1.0, abs(U0)) / max(min(dx, dy), np.finfo(float).eps)
    flux_tol = 1e-10
    seam_tol = 10.0 * np.finfo(float).eps * max(1.0, abs(U0))
    if (
        conservation["divMaxAbs"] > div_tol
        or conservation["boundaryFluxRelativeImbalance"] > flux_tol
        or conservation["periodicVSeamMaxAbs"] > seam_tol
    ):
        raise RuntimeError(
            "The periodic flow solve did not preserve the discrete constraints: "
            f"max|div u|={conservation['divMaxAbs']:.3e}, "
            f"relative flux imbalance={conservation['boundaryFluxRelativeImbalance']:.3e}, "
            f"periodic seam mismatch={conservation['periodicVSeamMaxAbs']:.3e}."
        )

    info: Dict[str, object] = {
        "nUnknown": n_unknown,
        "nPressure": n_p,
        "nU": n_u,
        "nV": n_v,
        "meanUxRaw": float(mean_ux_raw),
        "maxSpeedRaw": float(max_speed_raw),
        "meanToMaxSpeedRatio": float(mean_ux_raw / max_speed_raw),
        "meanUx": float(np.mean(Ux[fluid_mask])),
        "maxSpeed": float(np.max(np.sqrt(Ux[fluid_mask] ** 2 + Uy[fluid_mask] ** 2))),
        "normalizationMode": mode,
        "normalizationLabel": norm_label,
        "pecletVelocityScale": peclet_velocity_scale,
        "transverseBoundary": "periodic",
        "pressurePenalty": 0.0,
        "pressureGauge": "inlet/outlet Dirichlet pressure",
        "fluidComponents": int(component_info["count"]),
        "percolatingFluidComponents": int(n_percolating_components),
        "activeFlowCells": int(np.count_nonzero(active_flow_mask)),
        "u_face": u_face,
        "v_face": v_face,
        **conservation,
    }
    return Ux, Uy, info


def _channel_centerline_from_metadata(
    x: np.ndarray,
    channel: Dict[str, float],
    Lx: float,
    Ly: float,
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = (
        float(channel["base_y"])
        + float(channel["amplitude_1"]) * np.sin(2.0 * np.pi * float(channel.get("mode_1",1)) * x / Lx + float(channel["phase_1"]))
        + float(channel["amplitude_2"]) * np.sin(2.0 * np.pi * float(channel.get("mode_2",2)) * x / Lx + float(channel["phase_2"]))
    )
    return np.mod(y, Ly)


def fast_channel_speed_diagnostics(
    Ux: np.ndarray,
    fluid_mask: np.ndarray,
    grid: FlowGrid,
    geometry_meta: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray]:
    """Measure mean streamwise speed in bands following the designed corridors."""
    channelization = geometry_meta.get("channelization", {})
    channels = channelization.get("channels", [])
    if not channels:
        return np.empty(0), np.empty((0, grid.Nx))

    half_width = float(
        channelization.get(
            "diagnostic_half_width",
            0.40 * geometry_meta["configuration"]["nominal_grain_diameter"],
        )
    )
    mean_ux = float(np.mean(Ux[fluid_mask]))
    if mean_ux <= 0.0:
        raise RuntimeError("Cannot diagnose fast channels because mean Ux is nonpositive.")

    ratios = []
    centerlines = []
    for channel in channels:
        yc_1d = _channel_centerline_from_metadata(
            grid.x, channel, grid.Lx, grid.Ly
        )
        yc = np.broadcast_to(yc_1d[None, :], grid.X.shape)
        dy = grid.Y - yc
        dy -= grid.Ly * np.round(dy / grid.Ly)
        protected = np.abs(dy) <= half_width
        if np.any(protected & (~fluid_mask)):
            raise RuntimeError("Rasterized solid grains obstruct the protected central channel.")
        band = protected & fluid_mask
        if not np.any(band):
            raise RuntimeError("A fast-channel diagnostic band contains no fluid cells.")
        ratios.append(float(np.mean(Ux[band]) / mean_ux))
        centerlines.append(yc_1d)

    return np.asarray(ratios, dtype=float), np.asarray(centerlines, dtype=float)

def rasterize_periodic_grains(grid: FlowGrid, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    solid = np.zeros((grid.Ny, grid.Nx), dtype=bool)
    for (cx, cy), radius in zip(centers, radii):
        dxp = grid.X - cx
        dyp = grid.Y - cy
        dxp -= grid.Lx * np.round(dxp / grid.Lx)
        dyp -= grid.Ly * np.round(dyp / grid.Ly)
        solid |= dxp**2 + dyp**2 <= radius**2
    return solid



def build_flow(flow_cfg: FlowConfig, paths):
    """Rasterize, solve and audit the common steady Stokes flow."""
    GEOMETRY_FILE, FLOW_FILE = paths.geometry, paths.flow

    if flow_cfg.cells_per_grain < 8:
        raise ValueError("cells_per_grain must be at least 8 for a resolved pore geometry.")
    if not (np.isfinite(flow_cfg.velocity_scale) and flow_cfg.velocity_scale > 0.0):
        raise ValueError("velocity_scale must be finite and positive.")
    if not GEOMETRY_FILE.exists():
        raise FileNotFoundError(f"Run geometry/flow stage first; missing {GEOMETRY_FILE}.")

    with np.load(GEOMETRY_FILE, allow_pickle=False) as data:
        centers = np.asarray(data["grain_centers"], dtype=float)
        radii = np.asarray(data["grain_radii"], dtype=float)
        geometry_meta = json.loads(data["metadata_json"].item())

    gcfg = geometry_meta["configuration"]
    Lx = float(gcfg["Lx"])
    Ly = float(gcfg["Ly"])
    grain_diameter = float(gcfg["nominal_grain_diameter"])
    grid = make_grid_from_geometry(Lx, Ly, grain_diameter, flow_cfg)
    region_width_d0 = float(gcfg["averaging_region_width_d0"])
    region_width = region_width_d0 * grain_diameter
    n_region_x = int(round(Lx / region_width))
    n_region_y = int(round(Ly / region_width))
    if (not np.isclose(n_region_x * region_width, Lx, rtol=1e-12) or
            not np.isclose(n_region_y * region_width, Ly, rtol=1e-12) or
            grid.Nx % n_region_x or grid.Ny % n_region_y):
        raise ValueError("Averaging regions must divide the domain and fine grid exactly. "
                         "Change averaging_region_width_d0 in geometry/flow stage or cells_per_grain.")
    print(f"Shared averaging partition: {n_region_x} x {n_region_y} square regions "
          f"({region_width_d0:g} d0 per side; "
          f"{grid.Nx//n_region_x} x {grid.Ny//n_region_y} cells per region).")




    solid_mask = rasterize_periodic_grains(grid, centers, radii)
    fluid_mask = ~solid_mask
    # HARD continuous-to-raster audit: every protected mid-height cell is fluid.
    channel = geometry_meta["channelization"]
    channel_half_width = float(channel["protected_half_width"])
    channel_descriptor = channel["channels"][0]
    channel_y_1d = _channel_centerline_from_metadata(grid.x,channel_descriptor,grid.Lx,grid.Ly)
    channel_y_2d = channel_y_1d[None,:]
    channel_band = np.abs(grid.Y-channel_y_2d) <= channel_half_width
    if np.any(solid_mask & channel_band):
        raise RuntimeError("The new geometry has solid fine cells inside the protected channel.")
    if not np.all(np.any(channel_band, axis=0)):
        raise RuntimeError("The central channel does not cover all streamwise columns.")
    print(f"Central channel clearance checked across all {grid.Nx} fine-grid columns.")
    raster_porosity = float(np.mean(fluid_mask))
    if not (0.0 < raster_porosity < 1.0):
        raise RuntimeError("Rasterization produced an invalid porosity.")
    t0 = perf_counter()
    Ux, Uy, flow_info = solve_shared_creeping_flow(
        fluid_mask,
        grid.dx,
        grid.dy,
        flow_cfg.velocity_scale,
    )
    flow_time = perf_counter() - t0
    u_face = np.asarray(flow_info["u_face"], dtype=float)
    v_face = np.asarray(flow_info["v_face"], dtype=float)

    for name, arr in (("Ux", Ux), ("Uy", Uy), ("u_face", u_face), ("v_face", v_face)):
        if not np.all(np.isfinite(arr)):
            raise FloatingPointError(f"{name} contains NaN or infinite values.")

    channel_speed_ratios, channel_centerlines = fast_channel_speed_diagnostics(
        Ux, fluid_mask, grid, geometry_meta
    )
    channelization = geometry_meta.get("channelization", {})
    minimum_channel_speed_ratio = float(channelization.get("minimum_required_speed_ratio", 0.0))
    if channel_speed_ratios.size and np.min(channel_speed_ratios) < minimum_channel_speed_ratio:
        raise RuntimeError(
            "The intended preferential-flow corridors are not sufficiently fast: "
            f"ratios={channel_speed_ratios.tolist()}, required>={minimum_channel_speed_ratio:.3g}."
        )

    if flow_info["transverseBoundary"] != "periodic":
        raise RuntimeError("The production flow solver must preserve the periodic transverse boundary.")
    if flow_info["normalizationMode"] != "max_speed":
        raise RuntimeError("Unexpected flow normalization mode.")
    if not np.isclose(float(flow_info["maxSpeed"]), flow_cfg.velocity_scale, rtol=1e-10, atol=1e-12):
        raise RuntimeError("Velocity normalization failed to produce max |u| = velocity_scale.")

    # Numerical conservation gates.
    # Normalize divergence by the local velocity-gradient scale U/dx so that
    # the audit is independent of grid resolution and velocity normalization.
    velocity_scale = max(
        float(flow_info["maxSpeed"]),
        np.finfo(float).eps,
    )

    gradient_scale = velocity_scale / max(
        min(grid.dx, grid.dy),
        np.finfo(float).eps,
    )

    relative_divergence = (
        float(flow_info["divMaxAbs"]) / gradient_scale
    )

    if relative_divergence > 1e-9:
        raise RuntimeError(
            "Flow divergence audit failed: "
            f"normalized max |div u|={relative_divergence:.3e}, "
            f"raw max |div u|={flow_info['divMaxAbs']:.3e}."
        )

    if float(flow_info["boundaryFluxRelativeImbalance"]) > 1e-9:
        raise RuntimeError(
            "Flow boundary-flux audit failed: relative imbalance="
            f"{flow_info['boundaryFluxRelativeImbalance']:.3e}."
        )

    print("Flow diagnostics")
    print(f"  fine grid                      : {grid.Nx:d} x {grid.Ny:d} ({grid.n_cells:,d} cells)")
    print(f"  raster porosity               : {raster_porosity:.6f}")
    print(f"  fluid components/percolating : {int(flow_info['fluidComponents'])}/{int(flow_info['percolatingFluidComponents'])}")
    print(f"  mean Ux and max |u|           : {float(flow_info['meanUx']):.6e}, {float(flow_info['maxSpeed']):.6e}")
    print(f"  periodic v-seam mismatch      : {float(flow_info['periodicVSeamMaxAbs']):.3e}")
    print(f"  max divergence                : {float(flow_info['divMaxAbs']):.3e}")
    print(f"  inlet-outlet flux imbalance   : {float(flow_info['boundaryFluxRelativeImbalance']):.3e}")
    if channel_speed_ratios.size:
        print("  fast-channel <Ux>/domain <Ux> : " + ", ".join(f"{v:.3f}" for v in channel_speed_ratios))
    print(f"  flow solve time               : {flow_time:.3f} s")
    flow_meta = {
        "format_version": 13,
        "stokes_wall_scheme": "half_cell_odd_extension_no_slip_v2",
        "cells_per_grain": int(flow_cfg.cells_per_grain),
        "model": "prescribed steady pressure-driven incompressible creeping flow on a staggered finite-volume grid",
        "geometry_file": str(GEOMETRY_FILE),
        "geometry_sha256": _sha256(GEOMETRY_FILE),
        "geometry_metadata": geometry_meta,
        "configuration": asdict(flow_cfg),
        "grid": grid_metadata(grid),
        "averaging_region_width_d0": region_width_d0,
        "averaging_regions": {"n_region_x": n_region_x, "n_region_y": n_region_y,
                              "region_width": region_width,
                              "fine_cells_per_region_x": grid.Nx // n_region_x,
                              "fine_cells_per_region_y": grid.Ny // n_region_y},
        "raster_porosity": raster_porosity,
        "mean_grain_diameter": float(2.0 * np.mean(radii)),
        "velocity_scale_definition": "maximum fluid-cell speed magnitude",
        "boundary_conditions": {
            "streamwise": "prescribed inlet/outlet pressure",
            "transverse": "periodic",
            "solid": "normal velocity zero at masked face; tangential no-slip via half-cell odd ghost reflection",
            "streamwise_velocity": "natural zero outside normal-gradient approximation at pressure ports",
        },
        "flow_time_seconds": float(flow_time),
        "fast_channel_diagnostics": {
            "speed_ratio_definition": "mean Ux in centerline-following fluid band divided by domain mean fluid Ux",
            "speed_ratios": channel_speed_ratios.tolist(),
            "minimum_required_speed_ratio": minimum_channel_speed_ratio,
        },
        "flow_diagnostics": {
            key: float(flow_info[key]) if np.isscalar(flow_info[key]) and not isinstance(flow_info[key], str) else flow_info[key]
            for key in (
                "nUnknown", "nPressure", "nU", "nV", "meanUxRaw", "maxSpeedRaw",
                "meanToMaxSpeedRatio", "meanUx", "maxSpeed", "normalizationMode",
                "normalizationLabel", "pecletVelocityScale", "transverseBoundary",
                "fluidComponents", "percolatingFluidComponents", "activeFlowCells",
                "divMaxAbs", "divRMS", "inletFlux", "outletFlux",
                "boundaryFluxRelativeImbalance", "periodicVSeamMaxAbs",
            )
        },
    }

    np.savez_compressed(
        FLOW_FILE,
        solid_mask=solid_mask,
        Ux=Ux,
        Uy=Uy,
        u_face=u_face,
        v_face=v_face,
        metadata_json=np.array(json.dumps(flow_meta)),
    )
    print(f"Saved flow solution: {FLOW_FILE}")
    return FLOW_FILE


def plot_geometry_flow(paths):
    """Show analytic grains, averaging regions and normalized pore velocity."""
    with np.load(paths.geometry, allow_pickle=False) as z:
        centers, radii = z["grain_centers"], z["grain_radii"]
    with np.load(paths.flow, allow_pickle=False) as z:
        Ux, Uy, solid_mask = z["Ux"], z["Uy"], z["solid_mask"]
        meta = json.loads(z["metadata_json"].item())
    flow_cfg = FlowConfig(**meta["configuration"])
    g = meta["grid"]
    d0 = meta["geometry_metadata"]["configuration"]["nominal_grain_diameter"]
    grid = make_grid_from_geometry(g["Lx"], g["Ly"], d0, flow_cfg)
    region_width = meta["averaging_regions"]["region_width"]
    n_region_x = meta["averaging_regions"]["n_region_x"]
    n_region_y = meta["averaging_regions"]["n_region_y"]
    from matplotlib.patches import Rectangle

    # Continuous grains and steady pore-speed field.
    # The partition is taken from the saved flow solution.
    ell_plot = region_width
    speed = np.sqrt(Ux**2 + Uy**2)
    speed_plot = np.ma.masked_where(solid_mask, speed)

    # A shared plotting column keeps the two long panels perfectly aligned.
    # The colorbar is an inset just outside panel (b); it never reserves a
    # separate full-height grid column or shifts one panel horizontally.
    fig, (ax_geom, ax_vel) = plt.subplots(2, 1, figsize=(13.6, 6.6),
                                          constrained_layout=True)

    FLUID_FACE = '#D6ECFA'
    SOLID_FACE = '#ebc78f'
    SOLID_EDGE = '#222222'
    REGION_GREEN = '#0aa34f'
    REGION_GREEN_FILL = '#dff5e6'


    def draw_continuous_grains(ax, facecolor, edgecolor, width):
        """Draw analytic periodic circles, not raster cell boundaries."""
        for (cx, cy), radius in zip(centers, radii):
            for sx in (-grid.Lx, 0, grid.Lx):
                for sy in (-grid.Ly, 0, grid.Ly):
                    xp, yp = cx + sx, cy + sy
                    if (-radius <= xp <= grid.Lx + radius and
                        -radius <= yp <= grid.Ly + radius):
                        ax.add_patch(Circle((xp / ell_plot, yp / ell_plot), radius / ell_plot,
                                            facecolor=facecolor, edgecolor=edgecolor,
                                            linewidth=width, zorder=3))


    def shade_averaging_regions(ax, nx, ny):
        for ix in range(nx):
            for iy in range(ny):
                ax.add_patch(plt.Rectangle((ix, iy), 1.0, 1.0,
                                           facecolor=REGION_GREEN_FILL, edgecolor='none',
                                           alpha=0.15, zorder=1))
        for xedge in range(nx + 1):
            ax.axvline(xedge, color=REGION_GREEN, lw=1.05, alpha=0.95, zorder=4)
        for yedge in range(ny + 1):
            ax.axhline(yedge, color=REGION_GREEN, lw=1.05, alpha=0.95, zorder=4)


    ax_geom.set_facecolor(FLUID_FACE)
    shade_averaging_regions(ax_geom, n_region_x, n_region_y)
    draw_continuous_grains(ax_geom, facecolor=SOLID_FACE, edgecolor=SOLID_EDGE, width=0.42)
    ax_geom.set_title('(a) Grain geometry and averaging regions', loc='left',
                      fontsize=16.5, fontweight='normal', pad=8)

    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#f2f2f2')
    im = ax_vel.imshow(speed_plot, origin='lower',
                       extent=[0, grid.Lx / ell_plot, 0, grid.Ly / ell_plot],
                       cmap=cmap, vmin=0, vmax=flow_cfg.velocity_scale,
                       interpolation='nearest', aspect='equal')
    draw_continuous_grains(ax_vel, facecolor='#f2f2f2', edgecolor='#484848', width=0.23)
    ax_vel.set_title('(b) Normalized pore-speed magnitude', loc='left',
                     fontsize=16.0, fontweight='normal', pad=8)

    for ax in (ax_geom, ax_vel):
        ax.set(xlim=(0, grid.Lx / ell_plot), ylim=(0, grid.Ly / ell_plot),
               xlabel=r'$\hat{x}/\hat{\ell}$', ylabel=r'$\hat{y}/\hat{\ell}$')
        ax.set_aspect('equal', adjustable='box')
        ax.tick_params(axis='both', labelsize=12.5)
        ax.xaxis.label.set_size(14.5)
        ax.yaxis.label.set_size(14.5)

    # A narrow bar, 1.5% of the panel width away from the image.
    # Its height matches the velocity panel only.
    cax = ax_vel.inset_axes([1.015, 0.0, 0.018, 1.0])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label(r'$|\mathbf{u}|$', fontsize=13.5)

    fig.savefig(paths.figures / '01_geometry_averaging_regions_and_velocity.png', dpi=flow_cfg.figure_dpi, bbox_inches='tight', facecolor='white')
    return fig

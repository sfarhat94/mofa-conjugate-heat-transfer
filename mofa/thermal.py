from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import scipy.linalg as la

import numpy as np
import scipy.sparse as sp

MODULE_VERSION = "cht-fluid-inlet-12.0"

@dataclass(frozen=True)
class CHTCase:
    """Fluid/solid properties, contact law, and inlet parameters for a case.

    Lengths use the nominal grain diameter d0. Pe_grain uses the maximum
    pore velocity. The averaging-region side is read from the saved flow solution.
    """

    tag: str
    description: str
    Pe_grain: float
    C_B: float = 1.0
    k_B: float = 1.0
    C_G: float = 1.0
    k_G: float = 1.0
    Lambda_C: float = 1.0
    Lambda_K: float = 1.0
    Theta_T: float = 1.0
    contact_mode: str = "perfect"
    Bi_Gamma_d0: float = np.inf
    fluid_inlet_multiplier: float = 1.0

def validate_case(case: CHTCase) -> None:
    for name in ("C_B", "k_B", "C_G", "k_G", "Lambda_C", "Lambda_K", "Theta_T",
                 "fluid_inlet_multiplier", "Pe_grain"):
        x = float(getattr(case, name))
        if not (np.isfinite(x) and x > 0):
            raise ValueError(f"Case ({case.tag}): {name} must be positive and finite.")
    if case.contact_mode not in ("perfect", "resistance"):
        raise ValueError("contact_mode must be perfect or resistance.")
    if case.contact_mode == "resistance" and not (
            np.isfinite(case.Bi_Gamma_d0) and case.Bi_Gamma_d0 > 0):
        raise ValueError("Finite contact requires positive finite Bi_Gamma_d0.")

def raised_cosine_inlet_and_rate(t, duration):
    """Raised-cosine inlet and analytic time derivative on the supplied clock.

    A single pulse occupies 0 < t < duration; the imposed signal and its
    first derivative are zero at both endpoints and during subsequent flushing.
    """
    t = np.asarray(t, dtype=float)
    duration = float(duration)
    if not (np.isfinite(duration) and duration > 0.0):
        raise ValueError("Inlet pulse duration must be positive and finite")
    value = np.zeros_like(t, dtype=float)
    rate = np.zeros_like(t, dtype=float)
    active = (t > 0.0) & (t < duration)
    phase = 2.0 * np.pi * t[active] / duration
    value[active] = 0.5 * (1.0 - np.cos(phase))
    rate[active] = (np.pi / duration) * np.sin(phase)
    return value, rate


def raised_cosine_inlet(t, duration):
    return raised_cosine_inlet_and_rate(t, duration)[0]


def raised_cosine_inlet_rate(t, duration):
    return raised_cosine_inlet_and_rate(t, duration)[1]


def raised_cosine_max_rate(duration):
    """Exact maximum absolute slope of the raised-cosine pulse."""
    duration = float(duration)
    if not (np.isfinite(duration) and duration > 0.0):
        raise ValueError("Inlet pulse duration must be positive and finite")
    return np.pi / duration

def inlet_channel_scales(case: CHTCase, fluid_scale: float = 1.0) -> np.ndarray:
    """Fluid forcing amplitude and a zero solid entry for the retained array layout."""
    return np.array([float(fluid_scale) * case.fluid_inlet_multiplier, 0.0])

def inlet_functions_from_meta(meta: Dict[str, object], clock: str):
    """Reproduce the same physical raised-cosine pulse on either time clock."""
    if meta.get('pulse_kind') != 'raised_cosine_pulse_flush':
        raise ValueError('Inlet pulse version mismatch: rerun MoFA.')
    omega = float(meta['omega'])
    factor = 1.0 if clock == 'physical' else (omega if clock == 'model' else None)
    if factor is None:
        raise ValueError('clock must be physical or model')
    duration = float(meta['inlet_duration_D']) * factor
    scales = np.asarray(meta['inlet_channel_scales'], dtype=float)
    def value(t):
        return raised_cosine_inlet(t, duration)[..., None] * scales
    def derivative(t):
        return raised_cosine_inlet_rate(t, duration)[..., None] * scales
    return value, derivative

@dataclass
class MoFAGrid:
    n_region_x: int
    n_region_y: int
    n_regions: int
    Lx: float
    Ly: float
    Nx: int
    Ny: int
    dx: float
    dy: float
    ell_AR: float
    epsilon: float
    mofa_dx: float
    mofa_dy: float
    mofa_cell_volume: float
    n_cells: int
    region_x_edges: Tuple[float, ...]

def _nearest_positive_int(value: float, name: str) -> int:
    rounded = int(round(float(value)))
    if rounded < 1 or not np.isclose(value, rounded, rtol=1e-10, atol=1e-10):
        raise ValueError(f"{name} must be a positive integer; got {value:.12g}.")
    return rounded

def make_mofa_grid(flow_grid: Dict[str, float], region_width: float) -> MoFAGrid:
    """Square averaging regions using the configured averaging-region width from the flow solution.

    Every region consists of complete fine-grid cells. The grid builder also supports
    a terminal partial strip if other domain dimensions are used.
    """
    Lx, Ly = float(flow_grid['Lx']),float(flow_grid['Ly'])
    Nx, Ny = int(flow_grid['Nx']),int(flow_grid['Ny'])
    dx,dy = float(flow_grid['dx']),float(flow_grid['dy'])
    ell=float(region_width)
    ny=_nearest_positive_int(Ly/ell, 'Ly / averaging width')
    cells_x=_nearest_positive_int(ell/dx, 'averaging width / dx')
    cells_y=_nearest_positive_int(ell/dy, 'averaging width / dy')
    if Ny != ny*cells_y:
        raise ValueError('The transverse grid must tile exactly into averaging regions.')
    nx=int(np.ceil((Nx-1e-10)/cells_x))
    cuts=np.minimum(np.arange(nx+1)*cells_x,Nx)
    cuts[-1]=Nx
    last=int(cuts[-1]-cuts[-2])
    if last < int(np.ceil(cells_x/2)):
        raise ValueError('Terminal outlet AR is smaller than half nominal width; change geometry.')
    x_edges=tuple(float(v*dx) for v in cuts)
    if not np.isclose(x_edges[-1],Lx,rtol=1e-12,atol=1e-12):
        raise RuntimeError('The averaging map must cover the entire physical domain.')
    return MoFAGrid(n_region_x=nx,n_region_y=ny,n_regions=nx*ny,
                    Lx=Lx,Ly=Ly,Nx=Nx,Ny=Ny,dx=dx,dy=dy,ell_AR=ell,
                    epsilon=ell/Lx,mofa_dx=dx/ell,mofa_dy=dy/ell,
                    mofa_cell_volume=(dx/ell)*(dy/ell),n_cells=Nx*Ny,
                    region_x_edges=x_edges)

def grid_metadata(grid: MoFAGrid) -> Dict[str, float]:
    keys=('n_region_x','n_region_y','n_regions','Lx','Ly','Nx','Ny','dx','dy',
          'ell_AR','epsilon','mofa_dx','mofa_dy','mofa_cell_volume','n_cells')
    d={k:(int(getattr(grid,k)) if isinstance(getattr(grid,k),(int,np.integer))
          else float(getattr(grid,k))) for k in keys}
    d['region_width']=grid.ell_AR
    d['region_x_edges']=list(grid.region_x_edges)
    d['terminal_region_width']=grid.region_x_edges[-1]-grid.region_x_edges[-2]
    return d

def build_region_map(grid: MoFAGrid) -> np.ndarray:
    x=(np.arange(grid.Nx)+.5)*grid.dx
    col=np.searchsorted(np.asarray(grid.region_x_edges), x, side='right')-1
    col=np.clip(col,0,grid.n_region_x-1)
    row=np.arange(grid.Ny)//_nearest_positive_int(grid.ell_AR/grid.dy,'region height in fine cells')
    result=(row[:,None]*grid.n_region_x + col[None,:]).astype(np.int32)
    if result.min()!=0 or result.max()!=grid.n_regions-1:
        raise RuntimeError('Incomplete region map.')
    return result

def build_states(phase: np.ndarray, region: np.ndarray, n_regions: int,
                 n_region_x: int, cell_volume: float):
    """One intrinsic average for each nonempty phase-region intersection."""
    cell_phase = np.asarray(phase).ravel(order="F").astype(int)
    cell_region = np.asarray(region).ravel(order="F").astype(int)
    region_cells = np.bincount(cell_region, minlength=n_regions).astype(float)
    counts = np.vstack([
        np.bincount(cell_region[cell_phase == p], minlength=n_regions)
        for p in (1, 2)
    ]).astype(float)
    fraction = counts / region_cells[None, :]
    present = counts > 0
    state_index = -np.ones((2, n_regions), dtype=int)
    state_phase, state_region = [], []
    for p in (0, 1):
        for r in np.flatnonzero(present[p]):
            state_index[p, r] = len(state_phase)
            state_phase.append(p + 1)
            state_region.append(int(r))
    cell_state = state_index[cell_phase - 1, cell_region]
    if np.any(cell_state < 0):
        raise RuntimeError("Every cell must belong to a phase-region state.")
    n_states = len(state_phase)
    state_volume = np.bincount(cell_state, minlength=n_states) * cell_volume
    Pavg = sp.csr_matrix(
        (cell_volume / state_volume[cell_state], (cell_state, np.arange(cell_state.size))),
        shape=(n_states, cell_state.size),
    )
    return dict(
        cell_phase=cell_phase, cell_region=cell_region, cell_state=cell_state,
        state_phase=np.asarray(state_phase, dtype=int),
        state_region=np.asarray(state_region, dtype=int),
        state_index=state_index, state_volume=state_volume, Pavg=Pavg,
        n_states=n_states, n_mixed_regions=int(np.sum(present[0] & present[1])),
        n_fluid_only_regions=int(np.sum(present[0] & ~present[1])),
        n_solid_only_regions=int(np.sum(present[1] & ~present[0])),
        min_phase_fraction_present=float(np.min(fraction[present])),
    )

def cell_material_vectors(cell_phase: np.ndarray, case: CHTCase):
    """Phase-native storage and conductivity coefficients of Eqs. (25a)-(25b)."""
    storage = np.full(cell_phase.size, float(case.C_B))
    conductivity = np.full(cell_phase.size, float(case.k_B))
    solid = cell_phase == 2
    storage[solid] = case.Lambda_C * case.Theta_T * case.C_G
    conductivity[solid] = case.Lambda_K * case.Theta_T * case.k_G
    return storage, conductivity

def assemble_cht_operator(
    Ny: int, Nx: int,
    cell_phase: np.ndarray,
    cell_storage: np.ndarray,
    cell_conductivity: np.ndarray,
    u_face: np.ndarray, v_face: np.ndarray,
    Pe_adv: float, omega: float, theta_T: float,
    contact_mode: str, Bi_gamma: float, contact_area_factor: float,
    dx: float, dy: float, cell_volume: float,
) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Assemble div(J) for the conjugate problem, plus inlet boundary columns.

    Interior faces: harmonic-mean conduction and first-order upwind advection
    (fluid only). Fluid-solid faces: the interface temperature is eliminated,
    H = 1/(R_B + R_G + R_Gamma) on the common DeltaT_B scale, with
    R_B = h/(omega k_B), R_G = theta_T h/(omega Lambda_K theta_T k_G) and
    R_Gamma = contact_area_factor/(omega Bi_gamma) (zero for perfect contact).
    contact_area_factor = staircase length / true interface length corrects
    the rasterized contact area so the total contact conductance is physical.
    The transverse direction is periodic. At the inlet, the fluid is Dirichlet
    (boundary channel 0) and the solid is insulated. The second boundary
    column is identically zero and retained for the existing array layout.
    The outlet has zero conductive flux in both
    phases and advective outflow in the fluid.
    """
    contact_mode = str(contact_mode).lower().strip()
    R_gamma = 0.0 if contact_mode == "perfect" else contact_area_factor / (omega * Bi_gamma)

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    rhs_bc = np.zeros((Ny * Nx, 2), dtype=float)

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(float(v))

    def normal_velocity(sx, sy, iy, ix):
        if sx == 1:
            return float(u_face[iy, ix + 1])
        if sx == -1:
            return float(-u_face[iy, ix])
        if sy == 1:
            return float(v_face[iy + 1, ix])
        return float(-v_face[iy, ix])

    for iy in range(Ny):
        for ix in range(Nx):
            p = iy + ix * Ny
            for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                jx = ix + sx
                jy = (iy + sy) % Ny if sy != 0 else iy
                distance = dx if sx != 0 else dy
                fov = (dy if sx != 0 else dx) / cell_volume

                if 0 <= jx < Nx:
                    q = jy + jx * Ny
                    if cell_phase[p] != cell_phase[q]:
                        pf, pg = (p, q) if cell_phase[p] == 1 else (q, p)
                        h = 0.5 * distance
                        RB = h / (omega * cell_conductivity[pf])
                        RG = theta_T * h / (omega * cell_conductivity[pg])
                        H = fov / (RB + RG + R_gamma)
                        if cell_phase[p] == 1:
                            add(p, p, H)
                            add(p, q, -H * theta_T)
                        else:
                            add(p, p, H * theta_T)
                            add(p, q, -H)
                    else:
                        kp, kq = cell_conductivity[p], cell_conductivity[q]
                        g = fov * omega * (2.0 * kp * kq / (kp + kq)) / distance
                        add(p, p, g)
                        add(p, q, -g)
                        if cell_phase[p] == 1:
                            un = normal_velocity(sx, sy, iy, ix)
                            a = fov * Pe_adv * cell_storage[p] * un
                            add(p, p if un >= 0.0 else q, a)
                elif ix == 0 and sx == -1:
                    if cell_phase[p] == 1:
                        g = fov * omega * cell_conductivity[p] / (0.5 * dx)
                        add(p, p, g)
                        rhs_bc[p, 0] += g
                        un = normal_velocity(-1, 0, iy, ix)
                        a = fov * Pe_adv * cell_storage[p] * un
                        if un >= 0.0:
                            add(p, p, a)
                        else:
                            rhs_bc[p, 0] -= a
                elif ix == Nx - 1 and sx == 1 and cell_phase[p] == 1:
                    un = normal_velocity(1, 0, iy, ix)
                    if un >= 0.0:
                        add(p, p, fov * Pe_adv * cell_storage[p] * un)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(Ny * Nx, Ny * Nx))
    A.sum_duplicates()
    return A, rhs_bc

def operator_conservation_defect(A: sp.csr_matrix, Ny: int, Nx: int) -> float:
    """Relative column-sum defect of A away from the inlet/outlet columns.

    A conservative operator has zero column sums for every cell that does not
    touch an external boundary, so energy can only enter or leave there.
    """
    colsum = np.asarray(A.sum(axis=0)).ravel().reshape((Ny, Nx), order="F")
    interior = colsum[:, 1:-1]
    return float(np.max(np.abs(interior)) / max(np.max(np.abs(A.data)), np.finfo(float).tiny))

def staircase_interface_length(solid_mask: np.ndarray, dx: float, dy: float) -> float:
    """Total fluid-solid face length on the raster (y periodic, x not)."""
    sx = np.count_nonzero(solid_mask[:, 1:] != solid_mask[:, :-1]) * dy
    sy = np.count_nonzero(solid_mask != np.roll(solid_mask, -1, axis=0)) * dx
    return float(sx + sy)

def true_interface_length(grain_radii: np.ndarray) -> float:
    """Exact perimeter of the doubly periodic disc packing (2*pi*sum r)."""
    return float(2.0 * np.pi * np.sum(np.asarray(grain_radii, dtype=float)))

def solid_volume_to_surface(grain_radii: np.ndarray) -> float:
    """Lumped-capacitance length delta_G = |G| / |Gamma^(1)| of the solid."""
    r = np.asarray(grain_radii, dtype=float)
    return float(np.sum(np.pi * r**2) / np.sum(2.0 * np.pi * r))

def phase_column_averages(Tbar, state_volume, state_index, n_region_x, n_region_y):
    """Volume-weighted fluid and solid averages of each region column (phase native).

    Regions without their own state for a phase are skipped. A column with no
    state of a phase gets NaN for that phase.
    """
    nt = Tbar.shape[0]
    fluid = np.full((nt, n_region_x), np.nan)
    solid = np.full((nt, n_region_x), np.nan)
    for c in range(n_region_x):
        regs = np.arange(c, n_region_x * n_region_y, n_region_x)
        for out, row in ((fluid, 0), (solid, 1)):
            s_ = state_index[row, regs]
            s_ = s_[s_ >= 0]
            if s_.size:
                w = state_volume[s_] / np.sum(state_volume[s_])
                out[:, c] = Tbar[:, s_] @ w
    return fluid, solid

def capacity_weighted_columns(fluid_col, solid_col, state_volume, state_index,
                            n_region_x, n_region_y, case: CHTCase):
    """Heat-capacity/volume-weighted column temperature on the common DeltaT_B scale."""
    out = np.empty_like(fluid_col)
    for c in range(n_region_x):
        regs = np.arange(c, n_region_x * n_region_y, n_region_x)
        sB = state_index[0, regs]
        sG = state_index[1, regs]
        WB = case.C_B * np.sum(state_volume[sB[sB >= 0]])
        WG = case.Lambda_C * case.C_G * np.sum(state_volume[sG[sG >= 0]])
        fb = np.nan_to_num(fluid_col[:, c]) if WB > 0 else 0.0
        fg = np.nan_to_num(solid_col[:, c]) if WG > 0 else 0.0
        out[:, c] = (WB * fb + WG * case.Theta_T * fg) / (WB + WG)
    return out

def integrate_reduced_model(A_red, B_fdot, B_f, f_fun, fdot_fun, t_out, steps_per_pulse, pulse_duration,
                            progress_updates=0, progress_label="MoFA"):

    """Integrate dT/dt = A_red T + B_fdot fdot(t) + B_f f(t), T(0) = 0.

    The reduced model is linear with constant coefficients, so a fixed-step
    BDF2 scheme (backward-Euler first step) needs only two dense LU
    factorizations for the whole run; every step is then a pair of triangular
    solves. This is the same scheme as the DNS of DNS and is far cheaper
    than adaptive integration when there are many states and smooth forcing.
    Returns (T, dT/dt) at t_out by linear interpolation between steps. The
    derivative is taken from the scheme itself at every step (A_red T + g at the
    step), not re-evaluated from interpolated states: in stiff cases A_red has
    eigenvalues of order 1e7, and re-evaluating A_red T at an interpolated state
    would amplify the tiny interpolation error into a large spurious derivative.
    """
    import scipy.linalg as la
    t_out = np.asarray(t_out, dtype=float)
    t_end = float(t_out[-1])
    n = A_red.shape[0]
    n_steps = max(2, int(np.ceil(steps_per_pulse * t_end / pulse_duration)))
    dt = t_end / n_steps
    t_grid = np.linspace(0.0, t_end, n_steps + 1)
    G = fdot_fun(t_grid) @ B_fdot.T + f_fun(t_grid) @ B_f.T
    I = np.eye(n)
    lu_be = la.lu_factor(I - dt * A_red, check_finite=False)
    lu_bdf2 = la.lu_factor(1.5 * I - dt * A_red, check_finite=False)
    Y = np.zeros((n_steps + 1, n))
    Y[1] = la.lu_solve(lu_be, Y[0] + dt * G[1], check_finite=False)
    report_every = max(1, n_steps // max(1, int(progress_updates))) if progress_updates else 0
    for k in range(1, n_steps):
        if report_every and ((k + 1) % report_every == 0 or k == n_steps - 1):
            print(f"    {progress_label} time steps {k+1:,}/{n_steps:,} ({100*(k+1)/n_steps:.0f}%)", flush=True)
        Y[k + 1] = la.lu_solve(lu_bdf2, 2.0 * Y[k] - 0.5 * Y[k - 1] + dt * G[k + 1],
                               check_finite=False)
    dY = Y @ A_red.T + G
    idx = np.clip(np.searchsorted(t_grid, t_out, side="right") - 1, 0, n_steps - 1)
    w = ((t_out - t_grid[idx]) / dt)[:, None]
    return (1.0 - w) * Y[idx] + w * Y[idx + 1], (1.0 - w) * dY[idx] + w * dY[idx + 1]

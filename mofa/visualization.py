from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as _mpl
from matplotlib.colors import LinearSegmentedColormap
from dataclasses import asdict
from .upscaling import MoFAConfig, ClosureModel, representative_closure_fields
from .thermal import grid_metadata

CHT_COLOR_STOPS = ("#123F98", "#4399D2", "#FAFAFA", "#EB684B", "#A60D2D")
if "cht_blue_white_red" not in _mpl.colormaps:
    _mpl.colormaps.register(LinearSegmentedColormap.from_list("cht_blue_white_red", CHT_COLOR_STOPS, N=256))


def show_figure(fig, paths, stem, dpi=300):
    """Save the PNG and display the figure inline when called in Jupyter."""
    fig.savefig(paths.figures / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

TIME_COLORS = ["#6A1B9A", "#1767B2", "#008F81", "#7EA51A", "#E45A27"]
TIME_MARKERS = ["o", "s", "D", "^", "v"]
TEMP_CMAP = LinearSegmentedColormap.from_list(
    "cht_bwr", ("#123F98", "#4399D2", "#FAFAFA", "#EB684B", "#A60D2D"), N=256)
ERR_CMAP = plt.get_cmap("magma_r")
GRAIN_GREY = "#d9d9d9"

plt.rcParams.update({
    "font.size": 10.5, "axes.labelsize": 13.0, "axes.titlesize": 13.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11.0,
    "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False,
})


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_pair(mofa_file, dns_file, flow_file=None):
    """Load one MoFA/DNS pair and derive every quantity the figures need."""
    with np.load(mofa_file, allow_pickle=False) as z:
        m = {k: z[k] for k in z.files if k != "metadata_json"}
        meta = json.loads(z["metadata_json"].item())
    with np.load(dns_file, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != "metadata_json"}
        dmeta = json.loads(z["metadata_json"].item())
    if not np.array_equal(m["selected_idx"], d["selected_idx"]):
        raise RuntimeError("MoFA and DNS snapshot indices differ.")
    flow_file = Path(flow_file or meta["flow_file"])
    with np.load(flow_file, allow_pickle=False) as z:
        solid = np.asarray(z["solid_mask"], bool)

    g = meta["grid"]
    nrx, nry = int(g["n_region_x"]), int(g["n_region_y"])
    case = meta["case"]
    theta = float(meta["Theta_T"])
    sp = np.asarray(m["state_phase"], int)
    sr = np.asarray(m["state_region"], int)
    vol = np.asarray(m["state_volume"], float)
    cap = np.where(sp == 1, float(case["C_B"]),
                   float(case["Lambda_C"]) * float(case["C_G"]))

    def common(T):
        T = np.asarray(T, float).copy()
        T[:, sp == 2] *= theta
        return T

    Tm, Td = common(m["Tbar"]), common(d["Tbar_dns"])

    def region_mean(T, weights):
        out = np.full((T.shape[0], nrx * nry), np.nan)
        for r in range(nrx * nry):
            k = sr == r
            if k.any():
                out[:, r] = T[:, k] @ weights[k] / weights[k].sum()
        return out.reshape(-1, nry, nrx)

    def column_phase(T, phase):
        """Volume-weighted intrinsic phase average over each region column."""
        out = np.full((T.shape[0], nrx), np.nan)
        col = sr % nrx
        for c in range(nrx):
            k = (col == c) & (sp == phase)
            if k.any():
                out[:, c] = T[:, k] @ vol[k] / vol[k].sum()
        return out

    w = cap * vol
    reg_m, reg_d = region_mean(Tm, w), region_mean(Td, w)
    # Column (capacity-weighted, both phases) and per-phase column averages.
    col_w = np.zeros((nrx,)); colTm = np.zeros((Tm.shape[0], nrx)); colTd = np.zeros_like(colTm)
    col = sr % nrx
    for c in range(nrx):
        k = col == c
        colTm[:, c] = Tm[:, k] @ w[k] / w[k].sum()
        colTd[:, c] = Td[:, k] @ w[k] / w[k].sum()

    # E_Y^(n) compares the combined, heat-capacity-weighted
    # regional temperatures, not the largest intrinsic phase error.
    weighted_regional_error = np.abs(reg_m - reg_d)
    state_err = np.abs(Tm - Td)                       # every phase-region state
    reg_err = np.full((Tm.shape[0], nry, nrx), 0.0)   # max over phases, diagnostic only
    for s in range(len(sp)):
        r = sr[s]
        reg_err[:, r // nrx, r % nrx] = np.maximum(reg_err[:, r // nrx, r % nrx], state_err[:, s])

    t_D = np.asarray(d["t_D"], float)
    t_ta = t_D * float(meta["Pe_B"]) * float(meta["mean_ux"])
    ell = float(g["region_width"])
    return dict(
        tag=meta["case_tag"], meta=meta, dmeta=dmeta, solid=solid, nrx=nrx, nry=nry,
        Lx=float(g["Lx"]), Ly=float(g["Ly"]), ell=ell,
        x_col=(np.asarray(g['region_x_edges'][:-1])+np.asarray(g['region_x_edges'][1:]))/
                (2*float(g['Lx'])),  # exact centers, including terminal AR
        t_D=t_D, t_ta=t_ta, pick=np.asarray(m["selected_idx"], int),
        f=np.asarray(m["f_history"], float)[:, 0],
        Tm=Tm, Td=Td, state_phase=sp, state_region=sr, state_volume=vol,
        reg_m=reg_m, reg_d=reg_d, col_m=colTm, col_d=colTd,
        colB_m=column_phase(Tm, 1), colB_d=column_phase(Td, 1),
        colG_m=column_phase(Tm, 2), colG_d=column_phase(Td, 2),
        state_err=state_err, reg_err=reg_err,
        weighted_regional_error=weighted_regional_error,
        Emax=float(state_err.max()), E_t=state_err.max(axis=1),
        field_m=np.asarray(m["downscaled_fields"], float),
        field_d=np.asarray(d["selected_fields_common"], float),
    )


def summary_row(r):
    mm = r["meta"]
    return dict(
        case=r["tag"], L_over_d0=r["Lx"], ell_over_d0=r["ell"], N_x=r["nrx"],
        epsilon=mm["epsilon"], Pe_d0=mm["Pe_grain"], Pe_L=mm["Pe_B"], Pe_ell=mm["Pe_f"],
        Pe_ell_mean=mm["Pe_f"] * mm["mean_ux"], omega=mm["omega"], epsilon0=mm["epsilon0"],
        pulse_duration_over_ta=mm["inlet_duration_crossings"], Pi_B=mm["Pi_B"],
        Psi=mm["epsilon"] ** 2 * mm["Pe_B"] * mm["mean_ux"],
        Emax=r["Emax"], Emax_over_eps0=r["Emax"] / mm["epsilon0"],
        Emax_fluid=float(r["state_err"][:, r["state_phase"] == 1].max()),
        Emax_solid=float(r["state_err"][:, r["state_phase"] == 2].max()),
        max_LTNE_DNS=float(np.nanmax(np.abs(r["colB_d"] - r["colG_d"]))),
        pulse_kind=mm["pulse_kind"],
        dyn_diag=mm.get("dynamic_correction_ratio", np.nan),
    )


# --------------------------------------------------------------------------
# Validation figure, snapshots stacked vertically
# --------------------------------------------------------------------------
def fig_validation(r, title=None, field_times=None, outline_grains=True):
    """Validation figure for one case.

    (a) heat-capacity-weighted regional temperatures, aggregated over each
        transverse column (DNS lines, MoFA symbols)
    (b) maximum E_Y^(n) over the transverse column, with epsilon_0 as an
        asymptotic reference scale
    (c) DNS pore-scale temperature and (d) MoFA downscaled temperature at the
        same physical times, drawn at the true aspect ratio and stacked in time.
    """
    mm, pick = r["meta"], r["pick"]
    vmax = max(mm["inlet_channel_scales"][0], mm["Theta_T"] * mm["inlet_channel_scales"][1])
    field_times = list(range(len(pick))) if field_times is None else list(field_times)
    n_rows = len(field_times)
    aspect = r["Ly"] / r["Lx"]
    width = 7.2
    strip_w = 2.9
    strip_h = strip_w * aspect
    gap = 0.05
    H = 0.6 + 2.15 + 0.55 + 0.25 + n_rows * (strip_h + gap) + 0.45
    fig = plt.figure(figsize=(width, H))
    fy = lambda inches_from_top: 1 - inches_from_top / H        # helper
    ax_p = fig.add_axes([0.08, fy(0.6 + 2.15), 0.40, 2.15 / H])
    ax_e = fig.add_axes([0.585, fy(0.6 + 2.15), 0.40, 2.15 / H])
    every = max(1, r["nrx"] // 20)
    labels = mm.get("snapshot_labels", [f"t_{k}" for k in range(len(pick))])
    for j, (i, c, mk) in enumerate(zip(pick, TIME_COLORS, TIME_MARKERS)):
        ax_p.plot(r["x_col"], r["col_d"][i], "-", color=c, lw=1.3, zorder=2)
        ax_p.plot(r["x_col"], r["col_m"][i], ls="none", marker=mk, ms=3.8, mfc="white",
                  mec=c, mew=1.0, markevery=(j % every, every), zorder=3,
                  label=rf"${labels[j]}={r['t_ta'][i]:.2f}\,t_a$")
        ax_e.semilogy(r["x_col"], np.maximum(r["weighted_regional_error"][i].max(axis=0), 1e-12), ls="none",
                      marker=mk, ms=3.2, color=c, mfc="white", mew=0.9)
    ax_p.set(xlim=(0, 1), ylim=(-0.03*vmax, 1.03*vmax), xlabel=r"$\hat x/\hat L$",
             ylabel=r"$\overline{T}_Y^{(n)}$")
    eps0 = float(mm["epsilon0"])
    eps_line = ax_e.axhline(eps0, color="#d62728", ls=":", lw=1.2, label=rf"$\epsilon_0={eps0:.2g}$")
    handles, labels = ax_p.get_legend_handles_labels()
    # Show the observation-time legend directly in panel (a) as well as (b).
    # The line/marker convention is shared by both panels.
    ax_p.legend(handles, labels, loc="upper right", ncol=2,
                frameon=False, fontsize=7, handlelength=1.2, columnspacing=0.8,
                title="Lines: DNS, Symbols: MoFA", title_fontsize=7)
    ax_e.legend(handles + [eps_line], labels + [eps_line.get_label()], loc="upper right", ncol=2,
                frameon=False, fontsize=7, handlelength=1.2, columnspacing=0.8)
    ax_e.set(xlim=(0, 1), ylim=(1e-7, 1.0), xlabel=r"$\hat x/\hat L$",
             ylabel=r"$\max_y E_Y^{(n)}$")
    ax_p.set_title("(a) Regional temperature", loc="left")
    ax_e.set_title("(b) Maximum regional error", loc="left")
    for ax in (ax_p, ax_e):
        ax.grid(alpha=0.15, which="major")

    extent = (0, 1, 0, aspect)
    strips_top = 0.6 + 2.15 + 0.55 + 0.25
    row_h, gapf = strip_h / H, gap / H
    xs = np.linspace(0, 1, r["solid"].shape[1])
    ys = np.linspace(0, aspect, r["solid"].shape[0])
    im = None
    for jj, j in enumerate(field_times):
        y0 = fy(strips_top + (jj + 1) * strip_h + jj * gap)
        for k, (F, head) in enumerate(((r["field_d"][j], "(c) DNS pore scale"),
                                      (r["field_m"][j], "(d) MoFA downscaled"))):
            ax = fig.add_axes([0.08 + k * (strip_w + 0.12) / width, y0, strip_w / width, row_h])
            im = ax.imshow(F, origin="lower", extent=extent, cmap=TEMP_CMAP,
                           norm=Normalize(0, vmax), interpolation="nearest", aspect="equal")
            if outline_grains:
                ax.contour(xs, ys, r["solid"].astype(float), levels=[0.5], colors="k",
                           linewidths=0.12, alpha=0.35)
            ax.set_yticks([])
            if jj == n_rows - 1:
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
                ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
                ax.set_xlabel(r"$\hat x/\hat L$")
            else:
                ax.set_xticks([])
            if jj == 0:
                ax.set_title(head, loc="left", fontsize=8.5)
            if k == 0:
                ax.set_ylabel(rf"$t_{j}$", rotation=0, ha="right", va="center", fontsize=8)
    x_cb = 0.08 + (2 * strip_w + 0.12 + 0.08) / width
    cax = fig.add_axes([x_cb, fy(strips_top + n_rows * (strip_h + gap)), 0.012,
                        n_rows * (row_h + gapf) - gapf])
    fig.colorbar(im, cax=cax, ticks=[0, 0.5*vmax, vmax], label="$T$")
    fig.suptitle(title or _case_title(r), y=1 - 0.08 / H, va="top", fontsize=10)
    return fig



def _case_title(r):
    mm = r["meta"]
    return (rf"Case ({r['tag']}): $\mathrm{{Pe}}_L={mm['Pe_B']:.0f}$, "
            rf"$\mathrm{{Pe}}_\ell={mm['Pe_f']:.0f}$ "
            rf"$\epsilon={mm['epsilon']:.3g}$, $\omega={mm['omega']:.2g}$, "
            rf"$\epsilon_0={mm['epsilon0']:.2g}$")




def plot_closures(result, paths):
    """Display representative closure fields directly from the offline solution."""
    if isinstance(result, ClosureModel):
        result = {"meta": {"configuration": asdict(result.cfg),
                           "grid": grid_metadata(result.grid),
                           "closure_source_region": result.source_region,
                           "case_tag": result.tag},
                  "closure_fields": representative_closure_fields(result)}
    cfg = MoFAConfig(**result["meta"]["configuration"])
    with np.load(paths.flow, allow_pickle=False) as z:
        solid_mask = z["solid_mask"]
        g = json.loads(z["metadata_json"].item())["grid"]
    Lx, Ly = g["Lx"], g["Ly"]
    x_cells = (np.arange(g["Nx"]) + 0.5) * g["dx"]
    y_cells = (np.arange(g["Ny"]) + 0.5) * g["dy"]
    case_results = [result]
    def export_figure(fig, stem):
        fig.savefig(paths.figures / f"{stem}.png", dpi=cfg.figure_dpi, bbox_inches="tight", facecolor="white")
    if cfg.make_diagnostic_plots:
        from matplotlib.colors import TwoSlopeNorm
        from matplotlib.patches import Rectangle
        from matplotlib.ticker import FormatStrFormatter
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

        closure_cmap = _mpl.colormaps[cfg.temperature_cmap]

        def _shared_ticks(n_rx, n_ry):
            return (np.arange(0, n_rx + 1, max(1, n_rx // 5)),
                    np.arange(0, n_ry + 1, max(1, n_ry // 3)))

        def plot_average_source_closures(result, row_ids, figure_name, heading):
            """Complete closure fields with a true zoom inset for the average-source groups."""
            m = result["meta"]
            source_k = int(m["closure_source_region"])
            gr = m["grid"]
            n_rx = int(gr["n_region_x"])
            n_ry = int(gr["n_region_y"])
            ell = float(gr["region_width"])
            x0, y0 = source_k % n_rx, source_k // n_rx
            nrows = len(row_ids)

            fig = plt.figure(figsize=(18.0, 2.75 * nrows + 1.85))
            gs = fig.add_gridspec(nrows, 2, left=.045, right=.96, bottom=.065, top=.88,
                                  hspace=.26, wspace=.34)

            text_labels = (
                (r"$\chi_{BB,0}^{(n)[1](k^\star)}$", r"$\chi_{GB,0}^{(n)[1](k^\star)}$"),
                (r"$\chi_{BG,0}^{(n)[1](k^\star)}$", r"$\chi_{GG,0}^{(n)[1](k^\star)}$"),
                (r"$\chi_{BB,0}^{(n)[2]\{1\}(k^\star)}$", r"$\chi_{GB,0}^{(n)[2]\{1\}(k^\star)}$"),
                (r"$\chi_{BG,0}^{(n)[2]\{1\}(k^\star)}$", r"$\chi_{GG,0}^{(n)[2]\{1\}(k^\star)}$"),
            )
            xticks, yticks = _shared_ticks(n_rx, n_ry)
            xleft, xright = max(0, x0 - 1), min(n_rx, x0 + 2)
            ybot, ytop = max(0, y0 - 1), min(n_ry, y0 + 1.5)

            for out_row, src_row in enumerate(row_ids):
                two = np.asarray(result["closure_fields"][2 * src_row:2 * src_row + 2], float)
                for resp_phase in range(2):
                    field = two[resp_phase]
                    finite = np.abs(field[np.isfinite(field)])
                    vmax = max(float(np.max(finite)) if finite.size else 0.0, 1e-12)
                    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
                    ax = fig.add_subplot(gs[out_row, resp_phase])
                    im = ax.imshow(field, origin="lower",
                                   extent=[0, Lx / ell, 0, Ly / ell], cmap=closure_cmap,
                                   norm=norm, interpolation="nearest", aspect="equal")
                    ax.contour(x_cells / ell, y_cells / ell, solid_mask.astype(float), levels=[.5],
                               colors="#474747", linewidths=.18, alpha=.24)
                    ax.add_patch(Rectangle((x0, y0), 1, 1, fill=False,
                                           edgecolor="#00CCBE", linewidth=2.0, zorder=7))

                    detail = inset_axes(ax, width="48%", height="74%", loc="upper right", borderpad=0.4)
                    detail.imshow(field, origin="lower", extent=[0, Lx / ell, 0, Ly / ell],
                                  cmap=closure_cmap, norm=norm, interpolation="nearest", aspect="equal")
                    detail.contour(x_cells / ell, y_cells / ell, solid_mask.astype(float), levels=[.5],
                                   colors="#474747", linewidths=.18, alpha=.24)
                    detail.add_patch(Rectangle((x0, y0), 1, 1, fill=False,
                                               edgecolor="#00CCBE", linewidth=1.4, zorder=8))
                    detail.set(xlim=(xleft, xright), ylim=(ybot, ytop))
                    detail.set_aspect('equal', adjustable='box')
                    detail.set_xticks([])
                    detail.set_yticks([])
                    for spine in detail.spines.values():
                        spine.set_linewidth(0.85)
                        spine.set_edgecolor("#555555")
                    pp, cp1, cp2 = mark_inset(ax, detail, loc1=2, loc2=4,
                                              fc="none", ec="#666666", ls='--', lw=0.85)
                    pp.set_linestyle('--'); pp.set_linewidth(0.85); pp.set_edgecolor('#666666')
                    for conn in (cp1, cp2):
                        conn.set_linestyle('--'); conn.set_linewidth(0.85); conn.set_color('#666666')

                    ax.set(xlim=(0, Lx / ell), ylim=(0, Ly / ell))
                    ax.set_title(text_labels[src_row][resp_phase], fontsize=17.0, pad=5)
                    ax.set_xticks(xticks); ax.set_yticks(yticks)
                    ax.tick_params(axis="both", labelsize=13.0, length=3.8, pad=1.8)
                    if resp_phase == 1:
                        ax.tick_params(axis="y", left=False, labelleft=False)
                    else:
                        ax.set_ylabel(r"$\hat{y}/\hat{\ell}$", fontsize=16, labelpad=1)
                    if out_row != nrows - 1:
                        ax.set_xticklabels([])
                    else:
                        ax.set_xlabel(r"$\hat{x}/\hat{\ell}$", fontsize=16)

                    # Align each colorbar with the corresponding field, separated by a
                    # 1.5% gap from the plot. The inter-column gap is reserved for
                    # numerical ticks and a complete, correctly indexed field label.
                    cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0])
                    cb = fig.colorbar(im, cax=cax)
                    cb.set_ticks([-vmax, 0, vmax])
                    cb.formatter = FormatStrFormatter("%.2g")
                    cb.update_ticks()
                    cb.ax.tick_params(labelsize=12.8, length=3.4, pad=1.8)
                    cb.set_label(text_labels[src_row][resp_phase], rotation=270,
                                 fontsize=14.2, labelpad=17)


            fig.suptitle(f"Case ({m['case_tag']}) — {heading}", fontsize=20, y=.989,
                         fontweight="normal")
            fig.text(.5, .944,
                     rf"Fluid fields $B$ (left), solid fields $G$ (right); "
                     rf"phase-average sources and their rates in region $k^\star={source_k+1}$",
                     ha="center", va="center", fontsize=15)
            export_figure(fig, f"{figure_name}_case_{m['case_tag']}")
            plt.show(); plt.close(fig)

        def plot_boundary_closures(result, row_ids, figure_name, heading):
            """Boundary-condition closures shown as full fields only."""
            m = result["meta"]
            gr = m["grid"]
            n_rx = int(gr["n_region_x"])
            n_ry = int(gr["n_region_y"])
            ell = float(gr["region_width"])
            nrows = len(row_ids)

            fig = plt.figure(figsize=(18.0, 2.8 * nrows + 1.55))
            gs = fig.add_gridspec(nrows, 2, left=.045, right=.96, bottom=.08, top=.845,
                                  hspace=.26, wspace=.34)

            text_labels = (
                (r"$\chi_{Bf_B,0}^{(n)[3]}$", r"$\chi_{Gf_B,0}^{(n)[3]}$"),
                (r"$\chi_{Bf_B,0}^{(n)[4]\{1\}}$", r"$\chi_{Gf_B,0}^{(n)[4]\{1\}}$"),
            )
            xticks, yticks = _shared_ticks(n_rx, n_ry)

            for out_row, src_row in enumerate(row_ids):
                two = np.asarray(result["closure_fields"][2 * src_row:2 * src_row + 2], float)
                for resp_phase in range(2):
                    field = two[resp_phase]
                    finite = np.abs(field[np.isfinite(field)])
                    vmax = max(float(np.max(finite)) if finite.size else 0.0, 1e-12)
                    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
                    ax = fig.add_subplot(gs[out_row, resp_phase])
                    im = ax.imshow(field, origin="lower",
                                   extent=[0, Lx / ell, 0, Ly / ell], cmap=closure_cmap,
                                   norm=norm, interpolation="nearest", aspect="equal")
                    ax.contour(x_cells / ell, y_cells / ell, solid_mask.astype(float), levels=[.5],
                               colors="#474747", linewidths=.18, alpha=.24)
                    ax.axvline(0, color="#00CCBE", lw=2.0, clip_on=False)
                    ax.set(xlim=(0, Lx / ell), ylim=(0, Ly / ell))
                    ax.set_title(text_labels[out_row][resp_phase], fontsize=17.0, pad=5)
                    ax.set_xticks(xticks); ax.set_yticks(yticks)
                    ax.tick_params(axis="both", labelsize=13.0, length=3.8, pad=1.8)
                    if resp_phase == 1:
                        ax.tick_params(axis="y", left=False, labelleft=False)
                    else:
                        ax.set_ylabel(r"$\hat{y}/\hat{\ell}$", fontsize=16, labelpad=1)
                    if out_row != nrows - 1:
                        ax.set_xticklabels([])
                    else:
                        ax.set_xlabel(r"$\hat{x}/\hat{\ell}$", fontsize=16)

                    cax = ax.inset_axes([1.02, 0.0, 0.03, 1.0])
                    cb = fig.colorbar(im, cax=cax)
                    cb.set_ticks([-vmax, 0, vmax])
                    cb.formatter = FormatStrFormatter("%.2g")
                    cb.update_ticks()
                    cb.ax.tick_params(labelsize=12.8, length=3.4, pad=1.8)
                    # Boundary rows in closure_fields are 4 and 5, but this
                    # two-row figure's labels are indexed locally by out_row.
                    cb.set_label(text_labels[out_row][resp_phase], rotation=270,
                                 fontsize=14.2, labelpad=17)


            fig.suptitle(f"Case ({m['case_tag']}) — {heading}", fontsize=20, y=.987,
                         fontweight="normal")
            fig.text(.5, .928,
                     r"Fluid fields $B$ (left), solid fields $G$ (right); "
                     r"fluid-inlet forcing $f_B$ and its time derivative",
                     ha="center", va="center", fontsize=15)
            export_figure(fig, f"{figure_name}_case_{m['case_tag']}")
            plt.show(); plt.close(fig)

        for result in case_results:
            plot_average_source_closures(result, [0, 1, 2, 3],
                                         "02_cht_average_closures", "Average-source closure fields")
            plot_boundary_closures(result, [4, 5],
                                   "02_cht_boundary_closures", "Fluid-inlet closure fields")


def plot_temperature_fields(result, paths):
    cfg = MoFAConfig(**result["meta"]["configuration"])
    with np.load(paths.flow, allow_pickle=False) as z:
        solid_mask = z["solid_mask"]
        g = json.loads(z["metadata_json"].item())["grid"]
    Lx, Ly = g["Lx"], g["Ly"]
    x_cells = (np.arange(g["Nx"]) + 0.5) * g["dx"]
    y_cells = (np.arange(g["Ny"]) + 0.5) * g["dy"]
    case_results = [result]
    def export_figure(fig, stem):
        fig.savefig(paths.figures / f"{stem}.png", dpi=cfg.figure_dpi, bbox_inches="tight", facecolor="white")
    if cfg.make_diagnostic_plots:
        for r in case_results:
            m = r["meta"]
            fields = r["downscaled_fields"]
            region_fields = r["region_weighted_fields"]
            temperature_vmax = max(m["inlet_channel_scales"][0], m["Theta_T"] * m["inlet_channel_scales"][1])
            n = len(fields)
            ell = float(m["grid"]["region_width"])

            fig, axes = plt.subplots(1, n, figsize=(3.35 * n, 2.55), constrained_layout=True)
            for j, ax in enumerate(np.atleast_1d(axes)):
                im = ax.imshow(fields[j], origin="lower", extent=[0, Lx / ell, 0, Ly / ell], cmap=cfg.temperature_cmap,
                               vmin=0.0, vmax=temperature_vmax,
                               interpolation="nearest")
                ax.contour(x_cells / ell, y_cells / ell, solid_mask.astype(float), levels=[.5],
                           colors="#393939", linewidths=.28, alpha=.28)
                stage = m.get("snapshot_stages", [""] * n)[j]
                label = m.get("snapshot_labels", [f"t_{k}" for k in range(n)])[j]
                ax.set_title(rf"${label}$ — {stage}" + "\n" + rf"$t/t_a={m['snapshot_crossings'][j]:.2f}$", fontsize=8.8)
                ax.set_xlabel(r"$\hat{x}/\hat{\ell}$", fontsize=9.5)
                ax.tick_params(labelsize=8)
            np.atleast_1d(axes)[0].set_ylabel(r"$\hat{y}/\hat{\ell}$", fontsize=9.5)
            cbar = fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), label=r"Dimensionless temperature")
            cbar.ax.tick_params(labelsize=8)
            fig.suptitle(f"Case ({m['case_tag']}): downscaled temperature", fontsize=12.5, fontweight='bold')
            export_figure(fig, f"02_cht_downscaled_case_{m['case_tag']}")
            plt.show(); plt.close(fig)

            fig, axes = plt.subplots(1, n, figsize=(3.35 * n, 2.55), constrained_layout=True)
            for j, ax in enumerate(np.atleast_1d(axes)):
                im = ax.imshow(region_fields[j], origin="lower", extent=[0, Lx / ell, 0, Ly / ell], cmap=cfg.temperature_cmap,
                               vmin=0.0, vmax=temperature_vmax, interpolation="nearest", aspect="equal")
                ax.vlines(np.arange(region_fields.shape[2] + 1), 0, Ly / ell, colors="white", linewidths=0.45, alpha=0.45)
                ax.hlines(np.arange(region_fields.shape[1] + 1), 0, Lx / ell, colors="white", linewidths=0.45, alpha=0.45)
                stage = m.get("snapshot_stages", [""] * n)[j]
                label = m.get("snapshot_labels", [f"t_{k}" for k in range(n)])[j]
                ax.set_title(rf"${label}$ — {stage}" + "\n" + rf"$t/t_a={m['snapshot_crossings'][j]:.2f}$", fontsize=8.8)
                ax.set_xlabel(r"$\hat{x}/\hat{\ell}$", fontsize=9.5)
                ax.tick_params(labelsize=8)
            np.atleast_1d(axes)[0].set_ylabel(r"$\hat{y}/\hat{\ell}$", fontsize=9.5)
            cbar = fig.colorbar(im, ax=np.atleast_1d(axes).tolist(), label=r"Dimensionless temperature")
            cbar.ax.tick_params(labelsize=8)
            fig.suptitle(f"Case ({m['case_tag']}): averaging-region temperature", fontsize=12.5, fontweight='bold')
            export_figure(fig, f"02_cht_region_weighted_case_{m['case_tag']}")
            plt.show(); plt.close(fig)


def plot_inlet(result, paths):
    m = result["meta"]
    t = result["t_save"] / m["omega"] / m["advective_time"]
    fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
    ax.plot(t, result["f_history"][:,0], color="0.2", label="Fluid inlet")
    for ts in m["snapshot_crossings"]:
        ax.axvline(ts, color="0.6", ls=":")
    ax.axvline(m["inlet_duration_crossings"], color="0.4", ls="--", label="Inlet off")
    ax.set(xlabel=r"$t/t_a$", ylabel="Inlet temperature")
    ax.legend(frameon=False)
    show_figure(fig, paths, "inlet")


def plot_profiles(result, paths):
    m = result["meta"]
    x = result["x_columns"] / m["grid"]["Lx"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 8), constrained_layout=True)
    for ax, key, name, scale in zip(axes, ["weighted_columns", "fluid_columns", "solid_columns"],
                                   ["Capacity-weighted", "Fluid", "Solid (common scale)"], [1,1,m["Theta_T"]]):
        for j, t in enumerate(m["snapshot_crossings"]):
            ax.plot(x, scale*result[key][j], marker="o", ms=3, label=f"t/ta = {t:g}")
        ax.set_ylabel(name); ax.grid(alpha=.15)
    axes[0].legend(ncol=2, frameon=False)
    axes[-1].set_xlabel(r"$x/L$")
    show_figure(fig, paths, "mofa_profiles")


def plot_validation(paths, stations=(.25,.5,.75,.95)):
    r = load_pair(paths.mofa, paths.dns, paths.flow)
    show_figure(fig_validation(r), paths, "validation")
    x, t = r["x_col"], r["t_ta"]
    stations = [v for v in stations if x[0] <= v <= x[-1]]
    if not stations: stations = [float(x[len(x)//2])]
    fig, axes = plt.subplots(2,1,figsize=(9,7),sharex=True,constrained_layout=True)
    for station in stations:
        for ax, a, b in [(axes[0],r["col_d"],r["col_m"]),
                         (axes[1],r["colB_d"]-r["colG_d"],r["colB_m"]-r["colG_m"])]:
            d = np.array([np.interp(station,x,row) for row in a])
            m = np.array([np.interp(station,x,row) for row in b])
            line, = ax.plot(t,d,label=f"x/L = {station:g} (DNS)")
            ax.plot(t[::max(1,len(t)//40)],m[::max(1,len(t)//40)],"o",mfc="white",ms=4,color=line.get_color())
    axes[0].plot(t,r["f"],"--",color="0.6",label="Inlet")
    axes[0].set_ylabel("Capacity-weighted temperature")
    axes[1].set_ylabel("Fluid − solid temperature")
    axes[1].set_xlabel(r"$t/t_a$")
    axes[0].legend(ncol=2,fontsize=9,frameon=False,title="Lines: DNS; circles: MoFA")
    for ax in axes: ax.grid(alpha=.15)
    show_figure(fig, paths, "breakthrough_and_ltne")
    fig, ax = plt.subplots(figsize=(9,4),constrained_layout=True)
    ax.semilogy(t,np.maximum(r["E_t"],1e-300),label="Maximum intrinsic phase error")
    ax.axhline(r["meta"]["epsilon0"],ls="--",color="0.4",label=r"$\epsilon_0$")
    ax.set(xlabel=r"$t/t_a$",ylabel="Absolute error")
    ax.set_ylim(bottom=max(1e-16,r["meta"]["epsilon0"]*1e-4))
    ax.legend(frameon=False); ax.grid(alpha=.15)
    show_figure(fig, paths, "error_history")
    return r

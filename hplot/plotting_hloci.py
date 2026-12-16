"""H-Loci heatmap and H-Loci forest plot.

* :func:`plot_hloci_heatmap` - one cohort, many features. Rows are features,
  columns are H-Plot layers, colour is the group-mean deviation profile scaled to
  each row's maximum. Rows are ordered by the centroid of their elevated locus,
  so reading top to bottom walks from the tumour core into the stroma. Boxes
  mark FDR-significant bands, dots with whiskers mark locus centroids and their
  group-bootstrap 95% CIs. Optional margins show the native amplitude and the
  share of each profile reproduced by the lineage mixture; an optional context
  strip and micrometre axis sit on top.
* :func:`plot_hloci_forest` - few features, several cohorts or groups. Locus
  centroid with 95% CI per cohort on a shared layer axis; filled markers are
  significant bands, open markers are not, grey markers are cohorts that cannot
  reach FDR (see :func:`hplot.permutation_resolution`).

Inputs are the outputs of :func:`hplot.deviation_tensor` (``D``),
:func:`hplot.gradient_cluster_mass_screen` (``bands``),
:func:`hplot.locus_summary` (``loci``) and, optionally,
:func:`hplot.layer_distance_summary` (``layer_um``).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from .stats import _smooth_locus_profile

HLOCI_PEAK_BINS = (-np.inf, -3.0, 0.0, 3.0, 6.0, 9.0, np.inf)
_DEFAULT_COLORS = ("#33658a", "#b5523b", "#6a994e", "#8e6c8a", "#d4a017", "#2f4858")
_DEFAULT_MARKERS = ("o", "s", "D", "^", "v", "P")

_BAND_ALIASES = {
    "unit": ("unit", "gene", "feature"),
    "band_lo": ("band_lo", "band_start_layer"),
    "band_hi": ("band_hi", "band_end_layer"),
    "q": ("q", "fdr"),
    "peak_layer": ("peak_layer", "center_layer"),
    "effect": ("mean_z", "mean_signed_effect"),
}


def hloci_band_table(bands) -> pd.DataFrame:
    """Normalise an H-Loci band table to ``unit, direction, band_lo, band_hi, q, peak_layer, effect``.

    Accepts the dict returned by :func:`hplot.gradient_cluster_mass_screen`
    (its ``long`` table is used) or any long DataFrame with one row per unit and
    direction using either the package or the ``unit/band_lo/band_hi/q`` column
    names.
    """
    if isinstance(bands, Mapping):
        bands = bands["long"]
    if not isinstance(bands, pd.DataFrame):
        raise TypeError("bands must be a DataFrame or the dict from gradient_cluster_mass_screen.")
    out = pd.DataFrame(index=bands.index)
    for key, names in _BAND_ALIASES.items():
        col = next((c for c in names if c in bands.columns), None)
        if col is None and key in ("unit", "band_lo", "band_hi", "q"):
            raise ValueError(f"bands needs one of the columns {names}.")
        out[key] = bands[col] if col is not None else np.nan
    if "direction" not in bands.columns:
        raise ValueError("bands needs a 'direction' column (use band_mode='bidirectional').")
    out["direction"] = bands["direction"].to_numpy()
    out["unit"] = out["unit"].astype(str)
    return out.reset_index(drop=True)


def _locus_table(loci) -> pd.DataFrame:
    if loci is None:
        return pd.DataFrame(columns=["unit", "direction", "centroid", "centroid_lo95", "centroid_hi95"])
    need = {"unit", "direction", "centroid", "centroid_lo95", "centroid_hi95"}
    if not need.issubset(loci.columns):
        raise ValueError(f"loci needs columns {sorted(need)} (output of hplot.locus_summary).")
    out = loci.copy()
    out["unit"] = out["unit"].astype(str)
    return out


def _layer_um_arrays(layer_um):
    if isinstance(layer_um, pd.DataFrame):
        if not {"layer", "median_um"}.issubset(layer_um.columns):
            raise ValueError("layer_um DataFrame needs 'layer' and 'median_um' columns.")
        x, d = layer_um["layer"].to_numpy(float), layer_um["median_um"].to_numpy(float)
    else:
        x = np.asarray(sorted(layer_um), float)
        d = np.asarray([layer_um[k] for k in sorted(layer_um)], float)
    ok = np.isfinite(x) & np.isfinite(d)
    o = np.argsort(x[ok])
    x, d = x[ok][o], d[ok][o]
    if x.size < 2:
        raise ValueError("layer_um needs at least two finite layer-distance pairs.")
    # inverse interpolation needs a non-decreasing distance; medians can wobble by a fraction of a µm
    return x, np.maximum.accumulate(d)


def _add_um_axis(ax, layer_um, label, ticks=None):
    x, d = _layer_um_arrays(layer_um)
    top = ax.secondary_xaxis("top", functions=(lambda v: np.interp(v, x, d), lambda v: np.interp(v, d, x)))
    if ticks is None:
        lo, hi = np.interp(ax.get_xlim(), x, d)
        step = 50.0 if hi - lo > 150 else 25.0
        ticks = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    top.set_xticks(ticks)
    top.set_xlabel(label)
    return top


def hloci_mean_profile(D, groups=None, *, smooth=True, min_groups=3):
    """Group-mean deviation profile ``(n_layers, n_units)``, smoothed as in :func:`hplot.locus_summary`."""
    D = np.asarray(D, float)
    if D.ndim != 3:
        raise ValueError("D must have shape (n_samples, n_layers, n_units).")
    g = np.arange(D.shape[0]) if groups is None else np.asarray(groups)
    if g.shape != (D.shape[0],):
        raise ValueError("groups must have one label per sample.")
    _, inv = np.unique(g, return_inverse=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        P = np.stack([np.nanmean(D[inv == k], 0) for k in range(inv.max() + 1)])
        m = np.nanmean(P, 0)
    m[np.isfinite(P).sum(0) < min_groups] = np.nan
    if smooth:
        m = np.stack([_smooth_locus_profile(m[:, u]) for u in range(m.shape[1])], 1)
    return m


def select_hloci_features(bands, *, per_bin=7, fdr=0.05, direction="elevated", bins=HLOCI_PEAK_BINS):
    """Pick significant features stratified by the peak layer of their band.

    Ranking only by q fills a heatmap with near-identical monotone
    tumour-to-stroma gradients; taking the best ``per_bin`` features (by q, then
    by absolute effect) in each peak-layer bin shows the range of loci found.
    """
    t = hloci_band_table(bands)
    t = t[(t.q < fdr) & (t.direction == direction)].copy()
    t["bin"] = pd.cut(t.peak_layer, list(bins))
    t["abs_effect"] = t.effect.abs()
    t = t.sort_values(["q", "abs_effect"], ascending=[True, False])
    return t.groupby("bin", observed=True).head(per_bin).unit.drop_duplicates().tolist()


@dataclass
class HLociHeatmapBlock:
    """One row block of :func:`plot_hloci_heatmap` (e.g. lineages, or genes).

    Parameters
    ----------
    D : ndarray (n_samples, n_layers, n_units)
        Deviation tensor on the heatmap ``grid``.
    unit_names : sequence of str
        Labels of the unit axis of ``D``.
    groups : array-like, optional
        Independent unit per sample (patient); samples are averaged within it.
    bands : DataFrame or dict, optional
        Bidirectional screen output (see :func:`hloci_band_table`).
    loci : DataFrame, optional
        :func:`hplot.locus_summary` output; centroids and CIs are drawn for
        directions whose band passes ``fdr_hint``.
    units : sequence of str, optional
        Subset of ``unit_names`` to show (default: all).
    label : str, optional
        Y-axis label of the block.
    amplitude_scale, amplitude_label : float, str
        The amplitude margin shows ``(max - min) * amplitude_scale`` of each
        profile, e.g. ``100`` and ``"range (pp)"`` for proportions.
    composition_share : Mapping or Series, optional
        Unit -> share of the profile reproduced by the lineage mixture
        (from :func:`hplot.composition_decomposition`).
    fdr_hint : float, optional
        Bands with ``fdr <= q < fdr_hint`` are drawn dashed (default: none).
    label_colors : Mapping, optional
        Unit -> colour for the row label background (e.g. lineage colours).
    """

    D: Any
    unit_names: Sequence[str]
    groups: Any = None
    bands: Any = None
    loci: Any = None
    units: Sequence[str] | None = None
    label: str | None = None
    amplitude_scale: float = 1.0
    amplitude_label: str = "range"
    composition_share: Any = None
    fdr_hint: float | None = None
    label_colors: Mapping[str, Any] | None = None


def _order_units(units, loci, profile, order):
    if order == "given":
        return list(units)
    if order not in ("centroid", "peak"):
        raise ValueError("order must be 'centroid', 'peak' or 'given'.")
    peak = pd.Series([float(np.nanargmax(np.nan_to_num(profile[:, i], nan=-np.inf))) for i in range(len(units))],
                     index=units)
    if order == "centroid" and len(loci):
        cen = loci[loci.direction == "elevated"].drop_duplicates("unit").set_index("unit").centroid
        key = cen.reindex(units).fillna(peak + 1e6)
    else:
        key = peak
    return list(key.sort_values(kind="stable").index)


def _draw_block(ax, M, units, grid, bands, loci, fdr, fdr_hint, cmap):
    scale = np.nanmax(np.abs(M), 0)
    Z = (M / np.where(scale > 0, scale, 1.0)).T
    step = float(np.median(np.diff(grid))) if len(grid) > 1 else 1.0
    x0, x1 = grid[0] - step / 2, grid[-1] + step / 2
    im = ax.imshow(Z, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest",
                   extent=(x0, x1, len(units) - .5, -.5))
    hint = fdr if fdr_hint is None else max(fdr, fdr_hint)
    q_of = {}
    if bands is not None:
        for r in bands.itertuples():
            q_of[(r.unit, r.direction)] = r.q
    for i, u in enumerate(units):
        if bands is not None:
            for r in bands[bands.unit == u].itertuples():
                if not (np.isfinite(r.band_lo) and r.q < hint):
                    continue
                ls, lw = ("-", 1.1) if r.q < fdr else ((0, (2, 1.5)), .8)
                ax.add_patch(Rectangle((r.band_lo - step / 2, i - .42), r.band_hi - r.band_lo + step, .84,
                                       fill=False, ec="k", lw=lw, ls=ls))
        for r in loci[loci.unit == u].itertuples():
            if bands is not None and not (q_of.get((u, r.direction), np.inf) < hint):
                continue
            ax.plot([r.centroid_lo95, r.centroid_hi95], [i, i], c="k", lw=.8, zorder=3)
            ax.plot(r.centroid, i, "o", ms=3.2, mfc="k" if r.direction == "elevated" else "w",
                    mec="k", mew=.7, zorder=4)
    ax.set_yticks(range(len(units)))
    ax.set_yticklabels(units)
    ax.axvline(0, c="0.3", lw=.6, ls="--")
    ax.set_xlim(x0, x1)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return im


def plot_hloci_heatmap(blocks, grid, *, fdr=0.05, order="centroid", context=None, context_colors=None,
                       context_label="composition", layer_um=None, layer_um_label="median distance to border (µm)",
                       xlabel="H-Plot layer (hops; \u2264 0 tumour side)", title=None, smooth=True, min_groups=3,
                       row_height=0.19, width=7.4, cmap="RdBu_r", legend=True, left=0.2,
                       show_amplitude=True):
    """Draw an H-Loci heatmap: one or more feature blocks sharing the layer axis.

    Parameters
    ----------
    blocks : HLociHeatmapBlock or sequence of HLociHeatmapBlock
        Row blocks, drawn top to bottom.
    grid : array-like
        Layer coordinate of the layer axis of every block's ``D``.
    fdr : float
        Bands with ``q < fdr`` are boxed with a solid line.
    order : {"centroid", "peak", "given"}
        Row order within each block: elevated-locus centroid from ``loci``
        (units without one go last, by peak), peak of the mean profile, or the
        order of ``units``.
    context : DataFrame, optional
        Stacked-area strip on top; index = layer, columns = categories whose
        values sum to <= 1 (e.g. lineage shares from the H-Plot).
    context_colors : Mapping, optional
        Category -> colour for the context strip.
    layer_um : DataFrame or Mapping, optional
        :func:`hplot.layer_distance_summary` output or ``{layer: µm}``; adds a
        top micrometre axis. Only pass measured distances (e.g. Xenium); H&E
        layer spacing is not calibrated.
    smooth, min_groups :
        Passed to :func:`hloci_mean_profile` (match :func:`hplot.locus_summary`).
    show_amplitude : bool
        Draw the native profile-range margin. Set False for compact multi-panel
        layouts where the shared caption carries the amplitude interpretation.

    Returns
    -------
    (Figure, dict)
        The figure and its axes: ``context``, ``heat`` (list), ``amplitude``
        (list) and ``composition`` (list; ``None`` where absent).
    """
    if isinstance(blocks, HLociHeatmapBlock):
        blocks = [blocks]
    blocks = list(blocks)
    if not blocks:
        raise ValueError("blocks must not be empty.")
    grid = np.asarray(grid, float)
    prepared = []
    for b in blocks:
        names = [str(u) for u in b.unit_names]
        M = hloci_mean_profile(b.D, b.groups, smooth=smooth, min_groups=min_groups)
        if M.shape != (grid.size, len(names)):
            raise ValueError("Each block's D must have shape (n_samples, len(grid), len(unit_names)).")
        units = names if b.units is None else [str(u) for u in b.units]
        missing = sorted(set(units) - set(names))
        if missing:
            raise ValueError(f"units not in unit_names: {missing[:5]}")
        idx = {u: i for i, u in enumerate(names)}
        loci = _locus_table(b.loci)
        bands = None if b.bands is None else hloci_band_table(b.bands)
        sub = M[:, [idx[u] for u in units]]
        units = _order_units(units, loci, sub, order)
        prepared.append((b, units, M[:, [idx[u] for u in units]], bands, loci))

    has_comp = any(b.composition_share is not None for b, *_ in prepared)
    n_rows = [len(u) for _, u, *_ in prepared]
    ctx_h = 0.75 if context is not None else 0.0
    compact = not legend and not title and layer_um is None and not show_amplitude and context is None
    head_h = (0.04 if compact else 0.55) + (0.35 if layer_um is not None else 0.0) + (0.2 if title else 0.0)
    foot_h = (0.18 if compact and not xlabel else 0.3) if compact else 0.95 if legend else 0.55
    gap_h = 0.18 * (len(prepared) - 1 + (context is not None))
    body_h = row_height * sum(n_rows)
    fig_h = head_h + ctx_h + gap_h + body_h + foot_h
    fig = plt.figure(figsize=(width, fig_h))
    heights = ([ctx_h] if context is not None else []) + [row_height * n for n in n_rows]
    ncol = 1 + int(show_amplitude) + int(has_comp)
    width_ratios = [1] + ([.16] if show_amplitude else []) + ([.16] if has_comp else [])
    gs = fig.add_gridspec(len(heights), ncol, height_ratios=heights,
                          width_ratios=width_ratios, hspace=0.18 * len(heights) / max(sum(heights), 1e-9),
                          wspace=.06, left=left, right=.97, top=1 - head_h / fig_h, bottom=foot_h / fig_h)
    axes = {"context": None, "heat": [], "amplitude": [], "composition": []}
    r0 = 0
    first = None
    if context is not None:
        ctx = pd.DataFrame(context).reindex(grid)
        ax0 = fig.add_subplot(gs[0, 0])
        cols = list(ctx.columns)[::-1]
        colors = [(context_colors or {}).get(c) for c in cols]
        colors = None if any(c is None for c in colors) else colors
        ax0.stackplot(grid, *[np.nan_to_num(ctx[c].to_numpy(float)) for c in cols], colors=colors, lw=0, labels=cols)
        ax0.set_ylim(0, max(1.0, float(np.nanmax(ctx.sum(1)))))
        ax0.set_ylabel(context_label, fontsize=7)
        ax0.axvline(0, c="0.3", lw=.6, ls="--")
        ax0.tick_params(labelbottom=False)
        axes["context"] = first = ax0
        r0 = 1
    im = None
    for k, (b, units, M, bands, loci) in enumerate(prepared):
        ax = fig.add_subplot(gs[r0 + k, 0], sharex=first)
        first = first or ax
        im = _draw_block(ax, M, units, grid, bands, loci, fdr, b.fdr_hint, cmap)
        if b.label_colors:
            for t, u in zip(ax.get_yticklabels(), units):
                if u in b.label_colors:
                    t.set_bbox(dict(fc=b.label_colors[u], ec="none", alpha=.35, pad=.6))
        if len(units) > 25:
            ax.tick_params(axis="y", labelsize=6)
        if b.label:
            ax.set_ylabel(b.label, fontsize=7)
        last = k == len(prepared) - 1
        ax.tick_params(labelbottom=last)
        if last:
            ax.set_xlabel(xlabel)
        axes["heat"].append(ax)

        if show_amplitude:
            axa = fig.add_subplot(gs[r0 + k, 1], sharey=ax)
            rng = (np.nanmax(M, 0) - np.nanmin(M, 0)) * b.amplitude_scale
            axa.barh(range(len(units)), rng, color="0.55", height=.7)
            axa.tick_params(axis="y", left=False, labelleft=False)
            axa.tick_params(axis="x", labelsize=6)
            axa.spines[["top", "right"]].set_visible(False)
            if last:
                axa.set_xlabel(b.amplitude_label, fontsize=6.5)
            else:
                axa.set_title(b.amplitude_label, fontsize=6.5)
            axes["amplitude"].append(axa)
        else:
            axes["amplitude"].append(None)

        axc = None
        if has_comp and b.composition_share is not None:
            comp_col = 1 + int(show_amplitude)
            axc = fig.add_subplot(gs[r0 + k, comp_col], sharey=ax)
            f = pd.Series(b.composition_share).rename(index=str).reindex(units).clip(0, 1).to_numpy(float)
            y = np.arange(len(units))
            axc.barh(y, f, color="0.75", height=.7, label="lineage mix")
            axc.barh(y, 1 - f, left=f, color="#7b3294", height=.7, label="within-lineage")
            axc.set_xlim(0, 1)
            axc.set_xticks([0, .5, 1])
            axc.tick_params(axis="y", left=False, labelleft=False)
            axc.tick_params(axis="x", labelsize=6)
            axc.spines[["top", "right", "left"]].set_visible(False)
            axc.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=5.5, frameon=False, handlelength=.8,
                       title="profile share", title_fontsize=6)
        axes["composition"].append(axc)
    if layer_um is not None:
        axes["um"] = _add_um_axis(first, layer_um, layer_um_label)
        axes["um"].tick_params(labelsize=7)
        axes["um"].xaxis.label.set_size(7)
    if title:
        first.set_title(title, loc="left", fontsize=9, pad=22 if layer_um is not None else 6)
    if legend:
        cax = fig.add_axes([.13, .25 / fig_h, .25, .1 / fig_h])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
        cb.ax.tick_params(labelsize=6)
        cb.set_label("deviation from reference (scaled to row max)", fontsize=6.5)
        hint = [b.fdr_hint for b, *_ in prepared if b.fdr_hint is not None]
        txt = f"box: band q < {fdr:g}" + (f"   dashed: q < {max(hint):g}" if hint else "")
        fig.text(.42, .2 / fig_h, txt + "\n\u25cf / \u25cb elevated / depressed locus centroid \u00b1 95% CI",
                 fontsize=6.5, va="bottom")
    return fig, axes


def plot_hloci_forest(loci, units, *, bands=None, direction="elevated", fdr=0.05, resolvable=None, colors=None,
                      markers=None, layer_um=None, layer_um_label="\u2248 µm", xlim=None, xlabel=None, ax=None,
                      legend=True):
    """Draw an H-Loci forest plot: locus centroid ± 95% CI per feature and cohort (or group).

    Parameters
    ----------
    loci : DataFrame or Mapping[str, DataFrame]
        :func:`hplot.locus_summary` output, one per cohort/group.
    units : sequence of str
        Features (rows), top to bottom.
    bands : Mapping[str, DataFrame or dict], optional
        Screen output per cohort; markers are filled when the band in
        ``direction`` has ``q < fdr``, open otherwise. Without ``bands`` all
        markers are filled.
    direction : {"elevated", "depressed"}
    resolvable : Mapping[str, bool], optional
        Cohorts mapped to ``False`` are drawn grey and labelled descriptive,
        e.g. when :func:`hplot.permutation_resolution` reports that FDR is
        unreachable.
    colors, markers : Mapping[str, ...], optional
    layer_um : DataFrame or Mapping, optional
        Adds a top micrometre axis (see :func:`plot_hloci_heatmap`).

    Returns
    -------
    matplotlib.axes.Axes
    """
    if direction not in ("elevated", "depressed"):
        raise ValueError("direction must be 'elevated' or 'depressed'.")
    if isinstance(loci, pd.DataFrame):
        loci = {"": loci}
        bands = None if bands is None else {"": bands}
    labels = list(loci)
    resolvable = resolvable or {}
    colors = {k: (colors or {}).get(k, _DEFAULT_COLORS[i % len(_DEFAULT_COLORS)]) for i, k in enumerate(labels)}
    markers = {k: (markers or {}).get(k, _DEFAULT_MARKERS[i % len(_DEFAULT_MARKERS)]) for i, k in enumerate(labels)}
    units = [str(u) for u in units]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, .32 * len(units) + 1.1))
    offs = np.linspace(-.25, .25, len(labels)) if len(labels) > 1 else [0.0]
    lo_all, hi_all = [], []
    for j, k in enumerate(labels):
        t = _locus_table(loci[k])
        t = t[t.direction == direction].drop_duplicates("unit").set_index("unit")
        bt = None if bands is None or k not in bands else hloci_band_table(bands[k])
        q = {} if bt is None else bt[bt.direction == direction].groupby("unit").q.min().to_dict()
        ok = resolvable.get(k, True)
        c = colors[k] if ok else "0.6"
        for i, u in enumerate(units):
            if u not in t.index:
                continue
            r = t.loc[u]
            y = i + offs[j]
            ax.plot([r.centroid_lo95, r.centroid_hi95], [y, y], c=c, lw=1)
            filled = ok and (bt is None or q.get(u, np.inf) < fdr)
            ax.plot(r.centroid, y, markers[k], ms=4.5, mec=c, mfc=c if filled else "w", mew=1)
            lo_all.append(r.centroid_lo95)
            hi_all.append(r.centroid_hi95)
        if k:
            ax.plot([], [], markers[k], c=c, ms=4.5, ls="none", label=k + ("" if ok else " (descriptive)"))
    ax.set_yticks(range(len(units)))
    ax.set_yticklabels(units)
    ax.set_ylim(len(units) - .5, -.5)
    ax.axvline(0, c="0.3", lw=.6, ls="--")
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif lo_all:
        ax.set_xlim(np.nanmin(lo_all) - 1, np.nanmax(hi_all) + 1)
    ax.set_xlabel(xlabel or f"H-Plot layer of the {direction} locus (hops)")
    ax.grid(axis="y", c="0.92", lw=.6)
    if layer_um is not None:
        _add_um_axis(ax, layer_um, layer_um_label)
    if legend and any(labels):
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    return ax

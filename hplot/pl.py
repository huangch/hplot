"""Plotting: draw an H-Plot from ``adata.uns['hplot']`` or a saved CSV.

Mirrors ``scanpy.pl``: read the stored result and render it, returning the
matplotlib ``Axes`` so callers can further customise.

    hplot.pl.hplot(adata)                       # after hplot.tl.hplot
    hplot.pl.hplot_from_csv("hplot-outputs.csv")
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ._serial import deserialize
from .io import read_hplot_csv
from .plotting import plot_hplot, plot_hpathway_dotplot
from .plotting_hloci import (
    HLociHeatmapBlock,
    plot_hloci_forest,
    plot_hloci_heatmap,
)


def hplot(adata, *, key="hplot", ax=None, ci_show=True, **kwargs):
    """Render the H-Plot stored by :func:`hplot.tl.hplot`.

    Extra keyword arguments override the stored plot settings and are forwarded
    to :func:`hplot.plotting.plot_hplot`.
    """
    if key not in adata.uns:
        raise KeyError(
            f"adata.uns[{key!r}] missing; run hplot.tl.hplot(adata, ...) first."
        )
    stats, plot_kwargs = deserialize(adata.uns[key])
    plot_kwargs.update(kwargs)
    return plot_hplot(stats, ax=ax, ci_show=ci_show, **plot_kwargs)


def hplot_from_csv(path, *, group_col=None, ax=None, ci_show=True,
                   unit="um", value_kind="proportion",
                   display_base_type="tumour",
                   display_target_type="target", **kwargs):
    """Read an ``hplot-outputs.csv`` and draw it in one call.

    Returns the matplotlib ``Axes``.
    """
    stats = read_hplot_csv(path, group_col=group_col)
    return plot_hplot(
        stats, ax=ax, ci_show=ci_show, unit=unit, value_kind=value_kind,
        display_base_type=display_base_type,
        display_target_type=display_target_type, **kwargs,
    )


def hpathway_summary_from_csv(path, *, fdr_col=None, **kwargs):
    """Read a saved (pathway x layer) grid and draw the H-Pathway Summary.

    ``fdr_col`` defaults to ``None`` (position-only panel), which is the right
    reading when the pathway list was fixed elsewhere: pass the column name only
    when the grid carries a genuine competitive significance channel.
    """
    import pandas as pd

    return plot_hpathway_dotplot(pd.read_csv(path), fdr_col=fdr_col, **kwargs)


def _hloci_table(columns):
    return pd.DataFrame({
        name: np.asarray(values).astype(str) if np.asarray(values).dtype.kind in "OUS"
        else np.asarray(values)
        for name, values in columns.items()
    })


def _hloci_result(adata, key):
    if key not in adata.uns:
        raise KeyError(
            f"adata.uns[{key!r}] missing; run hplot.tl.hloci(adata, ...) first."
        )
    return adata.uns[key]


def hloci_heatmap(
    adata,
    *,
    key="hloci",
    units=None,
    fdr=0.05,
    order="centroid",
    context=None,
    context_colors=None,
    context_label="composition",
    layer_um=None,
    layer_um_label="median distance to border (µm)",
    xlabel="H-Plot layer (hops; ≤ 0 tumour side)",
    title=None,
    smooth=True,
    min_groups=3,
    row_height=0.19,
    width=7.4,
    cmap="RdBu_r",
    legend=True,
    left=0.2,
):
    """Render the H-Loci result stored by :func:`hplot.tl.hloci`.

    Optional context strips can be supplied as a layer-indexed DataFrame.
    Returns ``(figure, axes)`` as :func:`hplot.plot_hloci_heatmap` does.
    """
    result = _hloci_result(adata, key)
    if layer_um is None and result.get("has_layer_um", False):
        layer_um = _hloci_table(result["layer_um"])
    min_groups = min(int(min_groups), int(result["n_groups"]))
    block = HLociHeatmapBlock(
        D=np.asarray(result["D"], dtype=float),
        unit_names=np.asarray(result["unit_names"]).astype(str).tolist(),
        groups=np.asarray(result["groups"]).astype(str),
        bands=_hloci_table(result["bands"]),
        loci=_hloci_table(result["loci"]),
        units=units,
    )
    return plot_hloci_heatmap(
        block, np.asarray(result["grid"], dtype=float), fdr=fdr, order=order,
        context=context, context_colors=context_colors, context_label=context_label,
        layer_um=layer_um, layer_um_label=layer_um_label, xlabel=xlabel,
        title=title, smooth=smooth, min_groups=min_groups, row_height=row_height,
        width=width, cmap=cmap, legend=legend, left=left,
    )


def hloci_forest(
    adatas,
    units=None,
    *,
    key="hloci",
    direction="elevated",
    fdr=0.05,
    colors=None,
    markers=None,
    layer_um=None,
    layer_um_label="≈ µm",
    xlim=None,
    xlabel=None,
    ax=None,
    legend=True,
):
    """Compare stored H-Loci centroids across a mapping of cohort labels to AnnData.

    A single AnnData is accepted for a one-cohort panel; for cohort comparisons,
    pass ``{label: adata}``. If ``units`` is omitted, the observed unit order is
    the union of the cohorts' stored unit names.
    """
    if isinstance(adatas, Mapping):
        items = list(adatas.items())
    else:
        items = [("", adatas)]
    if not items:
        raise ValueError("adatas must contain at least one AnnData result.")
    loci, bands, resolvable = {}, {}, {}
    unit_order = []
    for label, adata in items:
        result = _hloci_result(adata, key)
        loci[str(label)] = _hloci_table(result["loci"])
        bands[str(label)] = _hloci_table(result["bands"])
        resolvable[str(label)] = bool(result["significant_possible"])
        for unit in np.asarray(result["unit_names"]).astype(str):
            if unit not in unit_order:
                unit_order.append(unit)
    if units is None:
        units = unit_order
    return plot_hloci_forest(
        loci, units, bands=bands, direction=direction, fdr=fdr,
        resolvable=resolvable, colors=colors, markers=markers,
        layer_um=layer_um, layer_um_label=layer_um_label, xlim=xlim,
        xlabel=xlabel, ax=ax, legend=legend,
    )



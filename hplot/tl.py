"""Tools: fit an H-Plot from AnnData and stash the result in ``adata.uns``.

Mirrors ``scanpy.tl``: read from ``adata``, run the method, write results back
to ``adata`` (here ``adata.uns['hplot']`` as an h5ad-safe dict)::

    hplot.pp.border_layers(adata, "cell_type", ["tumour"])
    hplot.tl.hplot(adata, target="CD8A", groupby="cell_subtype",
                   value_kind="expression")
    hplot.pl.hplot(adata)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._anndata import _adata_to_tidy, _category_order, _require_anndata, _sample_vector
from ._serial import serialize
from .core import HPlot
from .stats import (
    deviation_tensor,
    gradient_cluster_mass_screen,
    layer_distance_summary,
    locus_summary,
    permutation_resolution,
)


def hplot(
    adata,
    target,
    *,
    value_kind="expression",
    groupby=None,
    sample_key=None,
    layer_key="hplot_layer",
    distance_key="hplot_distance_um",
    smoother="mean",
    zscore=False,
    exclude_base=False,
    min_base_excluded_count=1,
    base_cluster_key=None,
    base_categories=None,
    color_map=None,
    legend_title=None,
    display_base_type="tumour",
    display_target_type=None,
    key_added="hplot",
    copy=False,
    **fit_kwargs,
):
    """Fit an H-Plot from an AnnData carrying border layers.

    Requires a prior :func:`hplot.pp.border_layers` run (or matching
    ``layer_key``/``distance_key`` columns in ``adata.obs``).

    Parameters
    ----------
    target : str
        A ``var_name`` (gene) when ``value_kind='expression'`` /
        ``'interaction'``; an ``.obs`` categorical column when
        ``value_kind='proportion'`` / ``'fraction'``.
    value_kind : {'expression', 'proportion', 'fraction', 'interaction'}
        Quantity profiled; also selects the y-axis phrasing at plot time.
    groupby : str | None
        ``.obs`` column splitting cells into one curve each (expression modes).
    sample_key : str | None
        Replicate/tissue column; curves are averaged across samples per layer.
    zscore : bool
        Z-score the gene per sample before aggregating (expression modes).
    key_added : str
        ``adata.uns`` key to write the serialised result to.
    copy : bool
        Operate on and return a copy instead of writing in place.

    Returns
    -------
    AnnData | None
        The modified AnnData when ``copy=True``, else ``None``.
    """
    _require_anndata()
    adata = adata.copy() if copy else adata

    if layer_key not in adata.obs.columns:
        raise KeyError(
            f"adata.obs[{layer_key!r}] missing; run hplot.pp.border_layers first."
        )

    is_proportion = value_kind in ("proportion", "fraction")
    if exclude_base and not is_proportion:
        import warnings
        warnings.warn(
            f"exclude_base=True is ignored for value_kind={value_kind!r}; it "
            "only affects proportion/fraction denominators.",
            stacklevel=2,
        )
    df, group_order = _adata_to_tidy(
        adata, target, value_kind=value_kind,
        groupby=None if is_proportion else groupby,
        sample_key=sample_key, layer_key=layer_key,
        distance_key=distance_key, zscore=zscore,
        exclude_base=exclude_base and is_proportion,
        min_base_excluded_count=min_base_excluded_count,
        base_cluster_key=base_cluster_key, base_categories=base_categories,
    )

    use_group = is_proportion or (groupby is not None)
    if display_target_type is None:
        display_target_type = target
    if legend_title is None:
        legend_title = (str(target) if is_proportion
                        else (str(groupby) if groupby else str(target)))

    hp = HPlot()
    hp.fit(
        df,
        targets="value",
        layer="layer",
        group="group" if use_group else None,
        distance="distance",
        unit="um",
        color_map=color_map,
        legend_order=group_order if use_group else None,
        legend_title=legend_title,
        smoother=smoother,
        **fit_kwargs,
    )

    adata.uns[key_added] = serialize(
        hp, value_kind=value_kind, display_base_type=display_base_type,
        display_target_type=display_target_type, target=target,
        group_order=group_order if use_group else None,
        color_map=color_map, legend_title=legend_title,
    )
    return adata if copy else None


def _table_to_uns(table):
    """Encode a DataFrame as fixed-name columns safe for ``AnnData.uns``."""
    out = {}
    for column in table.columns:
        values = table[column].to_numpy()
        if values.dtype.kind in "OUS":
            out[str(column)] = values.astype(str).astype(object)
        else:
            out[str(column)] = values
    return out


def hloci(
    adata,
    *,
    grid=None,
    cluster_key=None,
    sample_key=None,
    group_key=None,
    layer_key=None,
    distance_key=None,
    baseline_window=5,
    min_baseline_layers=3,
    min_baseline_cells=1,
    unit_names=None,
    band_mode="bidirectional",
    cluster_alpha=0.05,
    min_w=1,
    min_per_group=3,
    n_perm=1000,
    n_boot=1000,
    seed=0,
    key_added="hloci",
    copy=False,
):
    """Compute cell-type H-Loci from an AnnData with signed border layers.

    Requires :func:`hplot.pp.border_layers` first. The profile is each
    non-base cell type's share among non-base cells, centred on each sample's
    selected reference layers. ``group_key`` supplies the exchangeable
    patient/block identifier; all slides sharing a label are sign-flipped and
    bootstrapped together.

    Results are stored in ``adata.uns[key_added]`` as H5AD-safe arrays and can
    be drawn with :func:`hplot.pl.hloci_heatmap` or
    :func:`hplot.pl.hloci_forest`.

    Parameters
    ----------
    grid : array-like, optional
        Integer layers to analyse. Defaults to the range of finite layers.
    cluster_key, sample_key, layer_key, distance_key : str, optional
        Default to the values recorded by ``pp.border_layers``.
    group_key : str, optional
        Observation column identifying independent patients/blocks. If absent,
        each sample is treated as an independent group.
    baseline_window : {"window", "far", "core", int, (int, int)}
        Reference selector passed to :func:`hplot.deviation_tensor`. The
        default ``5`` uses the five layers immediately beyond ``grid``.
    copy : bool
        Return a modified copy instead of writing in place.

    Returns
    -------
    AnnData | None
        The modified AnnData when ``copy=True``, else ``None``.
    """
    _require_anndata()
    adata = adata.copy() if copy else adata
    border = adata.uns.get("hplot_border")
    if border is None:
        raise KeyError("adata.uns['hplot_border'] missing; run hplot.pp.border_layers first.")

    cluster_key = cluster_key or border.get("cluster_key")
    sample_key = sample_key or border.get("sample_key") or None
    layer_key = layer_key or border.get("layer_key", "hplot_layer")
    distance_key = distance_key or border.get("distance_key", "hplot_distance_um")
    if cluster_key not in adata.obs:
        raise KeyError(f"cluster_key={cluster_key!r} is not in adata.obs.")
    if layer_key not in adata.obs:
        raise KeyError(f"layer_key={layer_key!r} is not in adata.obs.")
    if sample_key is not None and sample_key not in adata.obs:
        raise KeyError(f"sample_key={sample_key!r} is not in adata.obs.")
    if group_key is not None and group_key not in adata.obs:
        raise KeyError(f"group_key={group_key!r} is not in adata.obs.")

    layer_values = pd.to_numeric(adata.obs[layer_key], errors="coerce").to_numpy(float)
    finite_layer = np.isfinite(layer_values)
    if not finite_layer.any():
        raise ValueError("No finite H-Plot layers are available.")
    rounded_layers = np.rint(np.where(finite_layer, layer_values, 0)).astype(int)
    if np.any(np.abs(layer_values[finite_layer] - rounded_layers[finite_layer]) > 1e-6):
        raise ValueError("H-Loci requires integer-valued signed H-Plot layers.")
    if grid is None:
        layer_min = int(rounded_layers[finite_layer].min())
        layer_max = int(rounded_layers[finite_layer].max())
        if isinstance(baseline_window, (int, np.integer)) and not isinstance(baseline_window, (bool, np.bool_)):
            width = abs(int(baseline_window))
            if width == 0:
                raise ValueError("baseline_window must not be zero.")
            if baseline_window > 0:
                layer_max -= width
            else:
                layer_min += width
        elif baseline_window != "window":
            raise ValueError("Pass grid explicitly when baseline_window is not an integer or 'window'.")
        grid = np.arange(layer_min, layer_max + 1)
    else:
        grid_values = np.asarray(grid, dtype=float)
        if (grid_values.ndim != 1 or not np.isfinite(grid_values).all()
                or np.any(grid_values != np.rint(grid_values))):
            raise ValueError("grid must contain finite integer-valued layers.")
        grid = grid_values.astype(int)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError("grid must contain at least two strictly increasing integer layers.")

    base_values = border.get("base_categories", [])
    if isinstance(base_values, str):
        base_values = [base_values]
    base_categories = [str(x) for x in base_values]
    categories = _category_order(adata, cluster_key)
    units = [u for u in categories if u not in base_categories]
    if unit_names is not None:
        units = [str(u) for u in unit_names]
        missing = sorted(set(units) - set(categories))
        if missing:
            raise ValueError(f"unit_names are not present in {cluster_key!r}: {missing[:5]}")
        if set(units) & set(base_categories):
            raise ValueError("unit_names must exclude the base categories.")
    if not units:
        raise ValueError("No non-base cell-type categories are available for H-Loci.")

    sample_ids = _sample_vector(adata, sample_key)
    type_values = adata.obs[cluster_key].astype("string").to_numpy()
    nonbase = ~pd.isna(type_values) & ~pd.Index(type_values).isin(base_categories)
    values, layers, cell_counts = [], [], []
    distance_layers, distance_values, distance_samples = [], [], []
    group_names = []
    distance = (pd.to_numeric(adata.obs[distance_key], errors="coerce").to_numpy(float)
                if distance_key in adata.obs else None)

    for sample in pd.unique(sample_ids):
        mask = (sample_ids == sample) & finite_layer
        nonbase_mask = mask & nonbase
        if not nonbase_mask.any():
            continue
        sample_layers = rounded_layers[nonbase_mask]
        sample_types = type_values[nonbase_mask].astype(str)
        counts = (pd.DataFrame({"layer": sample_layers, "unit": sample_types})
                  .groupby(["layer", "unit"], observed=True).size()
                  .unstack(fill_value=0).reindex(columns=units, fill_value=0)
                  .sort_index())
        totals = counts.sum(axis=1).to_numpy(float)
        profiles = counts.to_numpy(float) / totals[:, None]
        values.append(profiles)
        layers.append(counts.index.to_numpy(dtype=int))
        cell_counts.append(totals)
        if group_key is None:
            group_names.append(str(sample))
        else:
            group_values = pd.unique(adata.obs.loc[mask, group_key].dropna().astype(str))
            if len(group_values) != 1:
                raise ValueError(
                    f"Each sample must map to exactly one non-missing {group_key!r} label; "
                    f"sample {sample!r} has {len(group_values)}."
                )
            group_names.append(str(group_values[0]))
        if distance is not None:
            distance_mask = mask & np.isfinite(distance)
            distance_layers.append(rounded_layers[distance_mask])
            distance_values.append(distance[distance_mask])
            distance_samples.append(str(sample))

    if not values:
        raise ValueError("No samples contain non-base cells with finite H-Plot layers.")
    D = deviation_tensor(
        values, layers, grid, baseline_window=baseline_window,
        min_baseline_layers=min_baseline_layers,
        min_baseline_cells=min_baseline_cells, cell_counts=cell_counts,
        verbose=False,
    )
    keep = ~np.all(np.isnan(D), axis=(1, 2))
    if not keep.any():
        raise ValueError("No sample has enough reference-layer data to estimate H-Loci.")
    D = D[keep]
    group_names = np.asarray(group_names, dtype=object)[keep]
    n_groups = len(pd.unique(group_names))
    min_per_group = min(int(min_per_group), n_groups)
    if min_per_group < 1:
        raise ValueError("min_per_group must be positive.")
    screen = gradient_cluster_mass_screen(
        D, grid, unit_names=units, band_mode=band_mode,
        cluster_alpha=cluster_alpha, min_w=min_w,
        min_per_group=min_per_group, n_perm=n_perm, seed=seed,
        slide_groups=group_names,
    )
    loci = locus_summary(
        D, groups=group_names, grid=grid, unit_names=units, n_boot=n_boot,
        seed=seed, min_groups=min(3, n_groups),
    )
    bands = screen["long"]
    if bands.empty:
        bands = pd.DataFrame(columns=[
            "gene", "direction", "band_start_layer", "band_end_layer", "fdr",
            "peak_layer", "mean_signed_effect",
        ])
    if loci.empty:
        loci = pd.DataFrame(columns=[
            "unit", "direction", "centroid", "centroid_lo95", "centroid_hi95",
        ])

    layer_um = (layer_distance_summary(distance_layers, distance_values, distance_samples)
                if distance_layers and any(len(x) for x in distance_layers) else None)
    meta = {
        "n_groups": int(n_groups),
        "n_units": int(len(units)),
        "n_perm": int(n_perm),
        "significant_possible": bool(permutation_resolution(
            n_groups, max(1, 2 * len(units)), n_perm
        )["significant_possible"]),
    }
    adata.uns[key_added] = {
        "D": np.asarray(D, dtype=np.float32),
        "grid": np.asarray(grid, dtype=np.int64),
        "unit_names": np.asarray(units, dtype=object),
        "groups": np.asarray(group_names, dtype=object),
        "bands": _table_to_uns(bands),
        "loci": _table_to_uns(loci),
        "has_layer_um": layer_um is not None,
        "layer_um": {} if layer_um is None else _table_to_uns(layer_um),
        **meta,
        "band_mode": str(band_mode),
    }
    return adata if copy else None


def _to_dense(block):
    """Densify a sparse row-block; pass dense arrays through unchanged."""
    todense = getattr(block, "todense", None)
    return todense() if todense is not None else block

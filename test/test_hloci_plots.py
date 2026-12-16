import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.patches import Rectangle

import hplot
from hplot import (
    HLociHeatmapBlock,
    hloci_band_table,
    hloci_mean_profile,
    plot_hloci_forest,
    plot_hloci_heatmap,
    select_hloci_features,
)

GRID = np.arange(-6, 16)


def _bump_tensor(centers, n=12, amp=3.0, sd=1.5, seed=0):
    rng = np.random.default_rng(seed)
    D = rng.normal(scale=.3, size=(n, GRID.size, len(centers)))
    for u, c in enumerate(centers):
        D[:, :, u] += amp * np.exp(-0.5 * ((GRID - c) / sd) ** 2)
    return D


@pytest.fixture(scope="module")
def screened():
    names = ["late", "early", "mid"]
    D = _bump_tensor([10, -4, 3])
    bands = hplot.gradient_cluster_mass_screen(D, GRID, unit_names=names, n_perm=200, min_per_group=5)
    loci = hplot.locus_summary(D, grid=GRID, unit_names=names, n_boot=50)
    return D, names, bands, loci


def test_band_table_accepts_package_and_legacy_columns(screened):
    _, _, bands, _ = screened
    t = hloci_band_table(bands)
    assert {"unit", "direction", "band_lo", "band_hi", "q", "peak_layer", "effect"} <= set(t.columns)
    legacy = t.rename(columns={"effect": "mean_z"})
    assert hloci_band_table(legacy)[["unit", "q"]].equals(t[["unit", "q"]])
    with pytest.raises(ValueError):
        hloci_band_table(t.drop(columns="direction"))


def test_mean_profile_peak_matches_locus_summary(screened):
    D, names, _, loci = screened
    m = hloci_mean_profile(D)
    el = loci[loci.direction == "elevated"].set_index("unit").peak
    assert [GRID[np.nanargmax(m[:, i])] for i in range(len(names))] == [el[u] for u in names]


def test_select_features_stratifies_by_peak():
    rows = [dict(unit=f"core{i}", direction="elevated", band_lo=-6, band_hi=-3, q=.001, peak_layer=-5, mean_z=5 - i * .1)
            for i in range(10)]
    rows += [dict(unit="rim", direction="elevated", band_lo=1, band_hi=3, q=.04, peak_layer=2, mean_z=2),
             dict(unit="weak", direction="elevated", band_lo=8, band_hi=9, q=.3, peak_layer=8, mean_z=3)]
    sel = select_hloci_features(pd.DataFrame(rows), per_bin=2)
    assert sel == ["core0", "core1", "rim"]


def test_heatmap_orders_rows_and_boxes_significant_bands(screened):
    D, names, bands, loci = screened
    block = HLociHeatmapBlock(D, names, bands=bands, loci=loci, composition_share={"late": .9, "early": .2, "mid": .5})
    lum = pd.DataFrame({"layer": GRID, "median_um": GRID * 11.5})
    context = pd.DataFrame({"a": .3, "b": .5}, index=GRID)
    fig, axes = plot_hloci_heatmap(block, GRID, layer_um=lum, context=context)
    heat = axes["heat"][0]
    assert [t.get_text() for t in heat.get_yticklabels()] == ["early", "mid", "late"]
    solid = [p for p in heat.patches if isinstance(p, Rectangle) and p.get_linestyle() == "-"]
    assert len(solid) == int((hloci_band_table(bands).q < .05).sum()) > 0
    assert axes["composition"][0] is not None and axes["context"] is not None and "um" in axes
    plt.close(fig)


def test_heatmap_rejects_shape_mismatch(screened):
    D, names, _, _ = screened
    with pytest.raises(ValueError):
        plot_hloci_heatmap(HLociHeatmapBlock(D, names), GRID[:-1])


def test_heatmap_compact_layout_omits_amplitude_axis(screened):
    D, names, _, _ = screened
    fig, axes = plot_hloci_heatmap(HLociHeatmapBlock(D, names), GRID, show_amplitude=False, xlabel="")
    assert len(axes["heat"]) == len(axes["amplitude"]) == 1
    assert axes["amplitude"] == [None]
    assert axes["heat"][0].get_xlabel() == ""
    assert fig.subplotpars.top - fig.subplotpars.bottom > 0.65
    plt.close(fig)


def test_forest_marks_significance_and_resolvability(screened):
    _, names, bands, loci = screened
    long = hloci_band_table(bands)
    weak = long.assign(q=np.where(long.unit == "mid", .5, long.q))
    ax = plot_hloci_forest({"A": loci, "B": loci}, ["early", "mid"], bands={"A": bands, "B": weak},
                           resolvable={"B": True})
    marks = [l for l in ax.lines if l.get_marker() in ("o", "s") and len(l.get_xdata())]
    faces = [matplotlib.colors.to_hex(l.get_markerfacecolor()) for l in marks]
    assert faces.count("#ffffff") == 1  # cohort B, unit "mid"
    ax2 = plot_hloci_forest({"A": loci}, ["early"], bands={"A": bands}, resolvable={"A": False})
    m = [l for l in ax2.lines if l.get_marker() == "o" and len(l.get_xdata())][0]
    assert matplotlib.colors.to_hex(m.get_markeredgecolor()) == "#999999"
    assert "descriptive" in ax2.get_legend().get_texts()[0].get_text()
    plt.close("all")

"""Tests for the AnnData / scanpy / squidpy interface (pp / tl / pl / io).

Skipped automatically when ``anndata`` is not installed, so the core test suite
still runs with only the hard dependencies present.
"""

import os
import pathlib
import sys

import numpy as np
import pandas as pd

try:
    import pytest
except ModuleNotFoundError:  # noqa: F401
    # Minimal stand-in so this file runs under plain `python` too. The suite has no
    # pytest dependency and these 15 tests are the only coverage of the pp/tl/pl/io
    # AnnData API, so they must not silently not-run.
    import contextlib
    import importlib
    import types

    class _Skipped(Exception):
        pass

    def _fixture(fn=None, **_kw):
        def deco(f):
            f._hplot_fixture = True
            return f
        return deco(fn) if callable(fn) else deco

    @contextlib.contextmanager
    def _raises(exc, **_kw):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"{getattr(exc, '__name__', exc)} was not raised")

    def _skip(reason=""):
        raise _Skipped(reason)

    def _importorskip(name, **_kw):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError:
            raise _Skipped(f"{name} not installed")

    class _Approx:
        """`value == approx(expected)` for scalars and sequences."""

        def __init__(self, expected, rel=1e-6, abs=1e-12):
            self.expected, self.rel, self.abs = expected, rel, abs

        def __eq__(self, other):
            import math
            exp = self.expected
            if isinstance(exp, (list, tuple)):
                return (len(exp) == len(other)
                        and all(math.isclose(a, b, rel_tol=self.rel, abs_tol=self.abs)
                                for a, b in zip(other, exp)))
            return math.isclose(other, exp, rel_tol=self.rel, abs_tol=self.abs)

        def __repr__(self):
            return f"approx({self.expected!r})"

    pytest = types.SimpleNamespace(fixture=_fixture, raises=_raises, skip=_skip,
                                   importorskip=_importorskip, approx=_Approx,
                                   Skipped=_Skipped)

# Ensure the package can be imported without installation.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import hplot  # noqa: E402

ad = pytest.importorskip("anndata")

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #

def _make_sample(seed, n=1200):
    r = np.random.default_rng(seed)
    xy = r.uniform(0, 200, size=(n, 2))
    d = np.linalg.norm(xy - np.array([100.0, 100.0]), axis=1)
    is_tum = d < 60
    cell_type = np.where(is_tum, "tumour", "stroma").astype(object)
    ring = np.exp(-((d - 70) ** 2) / (2 * 12.0 ** 2))          # peaks ~just outside
    expr = r.poisson(1.0 + 6.0 * ring).astype(np.float32)
    return xy, cell_type, expr


@pytest.fixture
def adata():
    X, obsm, ct, samp = [], [], [], []
    for s in range(2):
        xy, cell_type, expr = _make_sample(seed=s)
        X.append(expr[:, None])
        obsm.append(xy)
        ct.append(cell_type)
        samp.append(np.full(len(xy), f"S{s}"))
    a = ad.AnnData(
        X=np.vstack(X).astype(np.float32),
        obs=pd.DataFrame({
            "cell_type": pd.Categorical(np.concatenate(ct)),
            "sample": np.concatenate(samp),
        }),
    )
    a.var_names = ["RINGGENE"]
    a.obsm["spatial"] = np.vstack(obsm)
    return a


# --------------------------------------------------------------------------- #
# lazy-import invariant
# --------------------------------------------------------------------------- #

def test_core_imports_without_anndata_reference():
    import importlib
    import hplot.core as core
    import hplot.stats as stats
    import hplot.plotting as plotting
    for mod in (core, stats, plotting):
        src = importlib.util.find_spec(mod.__name__).origin
        with open(src) as fh:
            text = fh.read()
        assert "import anndata" not in text
        assert "import squidpy" not in text


def test_namespaces_present():
    for ns in ("pp", "tl", "pl", "io"):
        assert hasattr(hplot, ns)


# --------------------------------------------------------------------------- #
# pp.border_layers
# --------------------------------------------------------------------------- #

def test_border_layers_delaunay_fallback(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    lay = adata.obs["hplot_layer"].to_numpy()
    assert np.isfinite(lay).all()
    assert np.nanmin(lay) < 0 < np.nanmax(lay)          # inside and outside
    assert (lay == 0).any()                             # a border layer exists
    assert adata.uns["hplot_border"]["graph_source"] == "delaunay"
    # signed micron distance sign convention matches the hop layer
    um = adata.obs["hplot_distance_um"].to_numpy()
    assert np.all(np.sign(um[np.isfinite(lay) & (lay != 0)])
                  == np.sign(lay[np.isfinite(lay) & (lay != 0)]))


def test_border_layers_reuses_precomputed_graph(adata):
    from scipy.sparse import lil_matrix
    import hplot._geometry as geom

    n = adata.n_obs
    conn = lil_matrix((n, n), dtype=np.uint8)
    for s in np.unique(adata.obs["sample"]):
        idx = np.where(adata.obs["sample"].to_numpy() == s)[0]
        e = geom.delaunay_edges(adata.obsm["spatial"][idx], max_edge=30.0)
        for a_, b_ in zip(e["source"].to_numpy(), e["target"].to_numpy()):
            conn[idx[a_], idx[b_]] = 1
            conn[idx[b_], idx[a_]] = 1
    adata.obsp["spatial_connectivities"] = conn.tocsr()

    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    assert adata.uns["hplot_border"]["graph_source"] == "precomputed"
    assert np.isfinite(adata.obs["hplot_layer"].to_numpy()).any()


def test_border_layers_no_graph_and_disallowed_raises(adata):
    with pytest.raises(KeyError):
        hplot.pp.border_layers(adata, "cell_type", ["tumour"],
                               build_graph_if_missing=False)


def test_border_layers_graph_options(adata):
    for graph, kw in [("radius", dict(radius=25.0)), ("knn", dict(n_neighbors=6))]:
        hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample",
                               graph=graph, **kw)
        lay = adata.obs["hplot_layer"].to_numpy()
        assert adata.uns["hplot_border"]["graph_source"] == graph
        assert np.nanmin(lay) < 0 < np.nanmax(lay) and (lay == 0).any()
    with pytest.raises(ValueError):
        hplot.pp.border_layers(adata, "cell_type", ["tumour"], graph="voronoi")


def test_border_layers_euclidean_bins(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hops = adata.obs["hplot_layer"].to_numpy().copy()
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample",
                           layer_bin_um=10.0)
    lay = adata.obs["hplot_layer"].to_numpy()
    um = adata.obs["hplot_distance_um"].to_numpy()
    assert adata.uns["hplot_border"]["layer_unit"] == "um_bin"
    np.testing.assert_array_equal(lay == 0, hops == 0)   # layer 0 == border cells only
    off = np.isfinite(lay) & (lay != 0)
    np.testing.assert_array_equal(np.sign(lay[off]), np.sign(hops[off]))
    assert np.all(np.abs(um[off]) <= np.abs(lay[off]) * 10.0 + 1e-9)
    assert np.all(np.abs(um[off]) > (np.abs(lay[off]) - 1) * 10.0 - 1e-9)


def test_graph_does_not_cross_tissue_tear():
    import hplot._geometry as geom

    # Tumour + stroma block, then a 40 um tear, then a detached stroma block.
    xs, ys = np.meshgrid(np.arange(0, 200, 10.0), np.arange(0, 100, 10.0))
    left = np.c_[xs.ravel(), ys.ravel()]
    right = left + [240.0, 0.0]
    pts = np.vstack([left, right])
    is_base = np.r_[left[:, 0] < 100, np.zeros(len(right), bool)]
    for graph in ("delaunay", "radius", "knn"):
        um, hops = geom.border_layers_from_coords(pts, is_base, graph=graph,
                                                  max_edge=15.0, radius=15.0)
        assert np.isnan(hops[len(left):]).all(), graph     # unreachable across the tear
        assert np.isnan(um[len(left):]).all(), graph
    _, hops_uncapped = geom.border_layers_from_coords(pts, is_base, max_edge=None)
    assert np.isfinite(hops_uncapped[len(left):]).all()   # uncapped Delaunay bridges it


# --------------------------------------------------------------------------- #
# tl.hplot + serialisation
# --------------------------------------------------------------------------- #

def test_tl_expression_peaks_just_outside_border(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="RINGGENE", value_kind="expression",
                   sample_key="sample")
    from hplot._serial import deserialize
    stats, _ = deserialize(adata.uns["hplot"])
    s = stats["overall"]
    peak = s["layer"].to_numpy()[int(np.nanargmax(s["mean"].to_numpy()))]
    assert 0 <= peak <= 3          # ring gene peaks just outside the border


def test_tl_proportion_groups(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="cell_type", value_kind="proportion",
                   sample_key="sample", key_added="hplot_prop")
    groups = list(np.asarray(adata.uns["hplot_prop"]["group_order"]).tolist())
    assert set(groups) == {"stroma", "tumour"}


def test_tl_requires_border_layers(adata):
    with pytest.raises(KeyError):
        hplot.tl.hplot(adata, target="RINGGENE")


def test_add_base_excluded_proportion_arithmetic():
    from hplot.runners import add_base_excluded_proportion
    df = pd.DataFrame({
        "target_count": [10, 20],
        "base_count": [40, 50],
        "all_count": [100, 100],
        "layer": [0, 1],
    })
    out, col = add_base_excluded_proportion(df)
    assert col == "target_prop_base_excluded"
    # target / (all - base)
    assert out[col].tolist() == pytest.approx([10 / 60, 20 / 50])


def test_add_base_excluded_proportion_min_count_nan():
    from hplot.runners import add_base_excluded_proportion
    df = pd.DataFrame({
        "target_count": [5, 3],
        "base_count": [99, 10],
        "all_count": [100, 100],
    })
    out, col = add_base_excluded_proportion(df, min_base_excluded_count=5)
    # row 0: all - base = 1 < 5  -> NaN ; row 1: 90 >= 5 -> 3/90
    assert np.isnan(out[col].iloc[0])
    assert out[col].iloc[1] == pytest.approx(3 / 90)


def test_tl_proportion_exclude_base(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="cell_type", value_kind="proportion",
                   sample_key="sample", exclude_base=True,
                   key_added="hplot_excl")
    groups = list(np.asarray(adata.uns["hplot_excl"]["group_order"]).tolist())
    # the base category (tumour) is dropped once excluded from the denominator
    assert "tumour" not in groups
    assert "stroma" in groups


def test_tl_exclude_base_without_border_raises(adata):
    adata.obs["hplot_layer"] = 0.0     # satisfy the layer_key check only
    with pytest.raises(KeyError):
        hplot.tl.hplot(adata, target="cell_type", value_kind="proportion",
                       sample_key="sample", exclude_base=True)


# --------------------------------------------------------------------------- #
# h5ad round-trip incl. '/' in a label (HDF5 separator)
# --------------------------------------------------------------------------- #

def test_h5ad_roundtrip_with_slash_label(adata, tmp_path):
    ct2 = np.where(adata.obs["cell_type"].astype(str).to_numpy() == "tumour",
                   "tumour", "T/NK cells").astype(object)
    adata.obs["ct_slash"] = pd.Categorical(ct2)
    hplot.pp.border_layers(adata, "ct_slash", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="ct_slash", value_kind="proportion",
                   sample_key="sample")
    assert "T/NK cells" in np.asarray(adata.uns["hplot"]["group_order"]).tolist()

    p = tmp_path / "hplot_slash.h5ad"
    adata.write_h5ad(p)                        # would corrupt if labels were keys
    a2 = ad.read_h5ad(p)
    groups = np.asarray(a2.uns["hplot"]["group_order"]).tolist()
    assert "T/NK cells" in groups
    ax = hplot.pl.hplot(a2)
    assert ax.__class__.__name__ == "Axes"


# --------------------------------------------------------------------------- #
# pl.hplot / CSV bridge
# --------------------------------------------------------------------------- #

def test_pl_hplot_returns_axes(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="RINGGENE", sample_key="sample")
    ax = hplot.pl.hplot(adata)
    assert ax.__class__.__name__ == "Axes"


def test_pl_hplot_layer_axis_follows_xlim(adata):
    hplot.pp.border_layers(adata, "cell_type", ["tumour"], sample_key="sample")
    hplot.tl.hplot(adata, target="RINGGENE", sample_key="sample")
    ax = hplot.pl.hplot(adata)
    ax.set_xlim(-3, 4)
    ax.figure.canvas.draw()
    (top,) = ax.child_axes
    assert top.get_xlim() == ax.get_xlim()
    labelled = [(t, lab.get_text()) for t, lab in zip(top.get_xticks(), top.get_xticklabels())
                if lab.get_text()]
    assert labelled and all(float(lab) == t for t, lab in labelled)
    for t, lab in zip(ax.get_xticks(), ax.get_xticklabels()):
        assert not lab.get_text() or float(t).is_integer()
    assert "border border" not in ax.get_xlabel()


def test_read_hplot_csv_and_plot(tmp_path):
    csv = tmp_path / "hplot-outputs.csv"
    pd.DataFrame({
        "layer": [-2, -1, 0, 1, 2],
        "distance_um": [-20, -10, 0, 10, 20],
        "target_type_prop": [0.1, 0.2, 0.5, 0.3, 0.1],
        "all_count": [100, 120, 130, 110, 90],
    }).to_csv(csv, index=False)

    d = hplot.io.read_hplot_csv(csv)
    assert set(d) == {"target"}
    cols = set(d["target"].columns)
    assert {"layer", "mean", "distance", "ci_lower", "ci_upper", "n"} <= cols
    ax = hplot.pl.hplot_from_csv(csv)
    assert ax.__class__.__name__ == "Axes"


def _make_hloci_adata():
    rows = []
    immune_counts = [2, 4, 8, 12, 16, 2, 2]
    for sample_index, sample in enumerate(("S0", "S1")):
        for layer, immune_count in zip(range(-2, 5), immune_counts):
            immune_count = min(19, immune_count + sample_index)
            rows.extend(
                {"sample": sample, "patient": f"P{sample_index}", "cell_type": cell_type,
                 "hplot_layer": layer, "hplot_distance_um": layer * 10.0}
                for cell_type, count in (
                    ("tumour", 5), ("immune", immune_count), ("stromal", 20 - immune_count),
                )
                for _ in range(count)
            )
    a = ad.AnnData(
        X=np.zeros((len(rows), 1), dtype=np.float32),
        obs=pd.DataFrame(rows),
    )
    a.uns["hplot_border"] = {
        "cluster_key": "cell_type",
        "base_categories": ["tumour"],
        "sample_key": "sample",
        "layer_key": "hplot_layer",
        "distance_key": "hplot_distance_um",
    }
    return a


def test_tl_pl_hloci_h5ad_roundtrip_and_cli(tmp_path):
    a = _make_hloci_adata()
    hplot.tl.hloci(
        a, baseline_window=2,
        min_baseline_layers=2, min_baseline_cells=5,
        group_key="patient", n_perm=64, n_boot=40, seed=2,
    )
    assert np.asarray(a.uns["hloci"]["grid"]).tolist() == [-2, -1, 0, 1, 2]
    assert set(a.uns["hloci"]) >= {
        "D", "grid", "unit_names", "groups", "bands", "loci", "layer_um",
    }

    fig, axes = hplot.pl.hloci_heatmap(a, units=["immune"], min_groups=2, legend=False)
    assert len(axes["heat"]) == 1
    plt.close(fig)
    ax = hplot.pl.hloci_forest({"cohort A": a, "cohort B": a}, units=["immune"])
    assert ax.__class__.__name__ == "Axes"
    plt.close(ax.figure)

    h5ad = tmp_path / "hloci.h5ad"
    a.write_h5ad(h5ad)
    restored = ad.read_h5ad(h5ad)
    fig, _ = hplot.pl.hloci_heatmap(restored, units=["immune"], min_groups=2, legend=False)
    plt.close(fig)

    from click.testing import CliRunner
    from hplot.cli import cli

    heatmap = tmp_path / "heatmap.svg"
    result = CliRunner().invoke(cli, [
        "hloci-heatmap", "--input", str(h5ad), "--unit", "immune",
        "--output", str(heatmap), "--dpi", "60",
    ])
    assert result.exit_code == 0, result.output
    assert heatmap.exists()

    forest = tmp_path / "forest.svg"
    result = CliRunner().invoke(cli, [
        "hloci-forest", "--input", str(h5ad), "--label", "A",
        "--input", str(h5ad), "--label", "B", "--unit", "immune",
        "--output", str(forest), "--dpi", "60",
    ])
    assert result.exit_code == 0, result.output
    assert forest.exists()


if __name__ == "__main__":
    # Run the pytest-style tests without pytest: build the `adata` fixture fresh per
    # test and hand out a temporary directory for `tmp_path`.
    import inspect
    import tempfile
    import traceback

    _skipped_exc = getattr(pytest, "Skipped", ())
    _tests = [(n, f) for n, f in sorted(globals().items())
              if n.startswith("test_") and callable(f)]
    _fail = _skip = 0
    for _name, _fn in _tests:
        _args = {}
        try:
            for _p in inspect.signature(_fn).parameters:
                if _p == "adata":
                    _args[_p] = adata() if not hasattr(adata, "__wrapped__") \
                        else adata.__wrapped__()
                elif _p in ("tmp_path", "tmpdir"):
                    _args[_p] = None            # filled in below
                else:
                    raise RuntimeError(f"unknown fixture {_p!r} for {_name}")
            if any(v is None for v in _args.values()):
                with tempfile.TemporaryDirectory() as _td:
                    for _k, _v in list(_args.items()):
                        if _v is None:
                            _args[_k] = pathlib.Path(_td)
                    _fn(**_args)
            else:
                _fn(**_args)
        except _skipped_exc as exc:            # type: ignore[misc]
            print(f"  SKIP {_name}: {exc}")
            _skip += 1
        except Exception:
            print(f"  FAIL {_name}")
            traceback.print_exc()
            _fail += 1
        else:
            print(f"  ok   {_name}")
    print(f"\n{len(_tests) - _fail - _skip}/{len(_tests)} passed"
          f"{f', {_skip} skipped' if _skip else ''}"
          f"{f', {_fail} FAILED' if _fail else ''}")
    raise SystemExit(1 if _fail else 0)

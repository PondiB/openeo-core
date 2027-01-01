"""Zonal statistics per geometry, and predictions for incomplete pixels."""

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import shapely
import xarray as xr
from shapely.geometry import Point, box

from openeo_core.ops.raster import aggregate_spatial, array_interpolate_linear

BANDS = ["B04", "B08"]


def _cube(size=6, ascending_y=False):
    rng = np.random.default_rng(0)
    y = np.arange(size) + 0.5
    return xr.DataArray(
        rng.random((2, 2, size, size)),
        dims=["time", "bands", "y", "x"],
        coords={
            "time": pd.date_range("2023-01-01", periods=2),
            "bands": BANDS,
            "y": y if ascending_y else y[::-1],
            "x": np.arange(size) + 0.5,
        },
    ).rio.write_crs("EPSG:32632")


def _gdf(*geoms):
    return gpd.GeoDataFrame(
        {"label": range(len(geoms))}, geometry=list(geoms), crs="EPSG:32632"
    )


def _aggregate(cube, gdf, **kwargs):
    return aggregate_spatial(cube, gdf, x_dim="x", y_dim="y", **kwargs)


def _expected(cube, geom, reducer):
    """Reduce the pixels whose centre is in *geom*; columns are band-major."""
    xx, yy = np.meshgrid(cube.x, cube.y)
    inside = shapely.contains_xy(geom, xx, yy)
    pixels = cube.transpose("bands", "time", "y", "x").values[..., inside]
    return getattr(np, reducer)(pixels, axis=-1).ravel()


@pytest.mark.parametrize("reducer", ["mean", "sum", "min", "max", "median"])
@pytest.mark.parametrize("ascending_y", [False, True])
def test_overlapping_geometries_each_use_all_their_pixels(reducer, ascending_y):
    cube = _cube(ascending_y=ascending_y)
    gdf = _gdf(
        box(0, 0, 4, 4),
        box(2, 2, 6, 6),
        box(0, 0, 4, 4),  # duplicate
        box(1, 1, 3, 3),  # nested
        box(0, 0, 6, 6),  # whole raster
    )
    out = _aggregate(cube, gdf, reducer=reducer)
    assert list(out["label"]) == list(gdf["label"])
    for row, geom in zip(out.drop(columns=["geometry", "label"]).to_numpy(), gdf.geometry):
        np.testing.assert_allclose(row, _expected(cube, geom, reducer))


def test_many_random_overlaps_match_on_dask():
    cube = _cube(size=40)
    rng = np.random.default_rng(1)
    geoms = [Point(*rng.uniform(5, 35, 2)).buffer(rng.uniform(1, 9)) for _ in range(60)]
    out = _aggregate(cube.chunk({"x": 15, "y": 15}), _gdf(*geoms))
    expected = [_expected(cube, g, "mean") for g in geoms]
    np.testing.assert_allclose(
        out.drop(columns=["geometry", "label"]).to_numpy(), expected
    )


def test_points_in_the_same_pixel_both_get_its_value():
    cube = _cube()
    out = _aggregate(cube, _gdf(Point(1.4, 1.4), Point(1.6, 1.6)))
    values = out.drop(columns=["geometry", "label"]).to_numpy()
    expected = cube.sel(x=1.5, y=1.5).transpose("bands", "time").values.ravel()
    np.testing.assert_allclose(values, [expected, expected])


@pytest.mark.parametrize("with_other", [False, True])
def test_geometry_without_a_pixel_centre_is_nan(with_other):
    tiny = box(1.1, 1.1, 1.2, 1.2)
    out = _aggregate(_cube(), _gdf(*([box(0, 0, 3, 3)] if with_other else []), tiny))
    values = out.drop(columns=["geometry", "label"]).to_numpy()
    assert values.shape == (1 + with_other, 4)
    assert np.isnan(values[-1]).all()
    assert not np.isnan(values[:-1]).any()


@pytest.mark.parametrize("name", [None, "reflectance"])
def test_cube_without_time_gives_one_row_per_geometry(name):
    cube = _cube().isel(time=0, drop=True).rename(name)
    gdf = _gdf(box(0, 0, 2, 2), box(3, 3, 5, 5))
    out = _aggregate(cube, gdf)
    assert list(out.columns) == [*BANDS, "geometry", "label"]
    expected = [
        cube.sel(x=slice(0, 2), y=slice(2, 0)).mean(["x", "y"]).values,
        cube.sel(x=slice(3, 5), y=slice(5, 3)).mean(["x", "y"]).values,
    ]
    np.testing.assert_allclose(out[BANDS].to_numpy(), expected)


def test_geometries_are_reprojected_without_importing_rioxarray_first():
    """A fresh process, since any import of rioxarray registers ``.rio``."""
    code = """
import geopandas as gpd, numpy as np, xarray as xr
from shapely.geometry import box
from openeo_core.ops.raster import aggregate_spatial
cube = xr.DataArray(
    np.arange(36.0).reshape(1, 6, 6), dims=["bands", "y", "x"],
    coords={"bands": ["B04"], "y": 5e6 + np.arange(6)[::-1] * 10 + 5,
            "x": 5e5 + np.arange(6) * 10 + 5},
)
cube = cube.assign_coords(spatial_ref=xr.DataArray(0, attrs={"crs_wkt": "EPSG:32632"}))
gdf = gpd.GeoDataFrame(geometry=[box(5e5, 5e6, 5e5 + 20, 5e6 + 20)], crs="EPSG:32632")
out = aggregate_spatial(cube, gdf.to_crs(4326), x_dim="x", y_dim="y")
assert out["B04"].tolist() == [27.5], out
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# --- predictions for pixels with missing values ----------------------------


def _trained(factory, labels):
    pytest.importorskip("torch")
    times = pd.date_range("2023-01-01", periods=7)
    names = [f"{b}_{t}" for b in BANDS for t in range(len(times))]
    levels = np.linspace(0.0, 1.0, len(labels))
    X = np.repeat(levels, 10)[:, None] * np.ones((1, 14))
    X = X + np.random.default_rng(0).normal(0, 0.02, X.shape)
    training = gpd.GeoDataFrame(
        pd.DataFrame(X, columns=names).assign(target=np.repeat(labels, 10)),
        geometry=[Point(0, 0)] * len(X),
        crs="EPSG:32632",
    )
    from openeo_core.model import base

    options = {"epochs": 40, "batch_size": 8, "seed": 0, "dimension": ["bands", "time"]}
    if factory == "mlm_class_tempcnn":
        options.update(
            cnn_layers=[16, 16], cnn_kernels=[3, 3], cnn_dropout_rates=[0.1, 0.1],
            dense_layer_nodes=16,
        )
    model = base.ml_fit(getattr(base, factory)(**options), training, "target")
    cube = xr.DataArray(
        np.ones((2, 7, 4, 4)),
        dims=["bands", "time", "y", "x"],
        coords={"bands": BANDS, "time": times, "y": np.arange(4.0), "x": np.arange(4.0)},
    )
    return model, cube


@pytest.mark.parametrize("factory", ["mlm_class_tempcnn", "mlm_class_lighttae"])
@pytest.mark.parametrize("labels", [[1, 2], ["crop", "forest"]])
@pytest.mark.parametrize("chunked", [False, True])
def test_incomplete_pixels_are_nodata_until_gaps_are_filled(factory, labels, chunked):
    from openeo_core.model.base import ml_predict

    model, cube = _trained(factory, labels)
    cube[0, 3, 1, 2] = np.nan
    lazy = cube.chunk({"x": 2, "y": 2}) if chunked else cube
    with pytest.warns(UserWarning, match="Fill gaps first"):
        predicted = ml_predict(lazy, model)
        computed = predicted.compute()
    assert predicted.dtype == computed.dtype
    result = computed.squeeze("predictions").transpose("y", "x")
    missing = result.isnull().values
    assert missing[1, 2] and missing.sum() == 1
    assert set(result.values[~missing]) == {labels[1]}

    filled = ml_predict(array_interpolate_linear(cube, dimension="time"), model)
    assert filled.dtype == computed.dtype
    assert (filled == labels[1]).all()


def test_all_pixels_missing():
    from openeo_core.model.base import ml_predict

    model, cube = _trained("mlm_class_lighttae", [1, 2])
    with pytest.warns(UserWarning, match="Fill gaps first"):
        assert ml_predict(cube * np.nan, model).isnull().all()


@pytest.mark.parametrize("factory", ["mlm_class_tempcnn", "mlm_class_lighttae"])
def test_default_dimensions_fit_cubes_from_the_loaders(factory):
    """The default dimension is "t", but the loaders call it "time"."""
    from openeo_core.model.base import ml_predict

    model, cube = _trained(factory, [1, 2])
    expected = ml_predict(cube, model)
    model._feature_dims = ["bands", "t"]
    xr.testing.assert_identical(ml_predict(cube, model), expected)
    xr.testing.assert_identical(ml_predict(cube.rename(time="t"), model), expected)

"""Regression tests for operations that used to return wrong results silently."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from openeo_core.model import mlm_class_random_forest, ml_fit, ml_predict
from openeo_core.ops.raster import aggregate_spatial, mask, mask_polygon

# --- mask_polygon ------------------------------------------------------------


@pytest.mark.parametrize("y_descending", [False, True])
@pytest.mark.parametrize("x_descending", [False, True])
@pytest.mark.parametrize("inside", [False, True])
def test_mask_polygon_uses_pixel_centres(y_descending, x_descending, inside):
    y = np.arange(6) + 0.5
    x = np.arange(8) + 0.5
    y = y[::-1] if y_descending else y
    x = x[::-1] if x_descending else x
    data = xr.DataArray(
        np.ones((6, 8)),
        dims=["latitude", "longitude"],
        coords={"latitude": y, "longitude": x},
    )
    # Asymmetric on both axes, so any flip or shift changes the outcome.
    result = mask_polygon(data, box(1, 4, 3, 6), inside=inside)

    in_polygon = (
        (data.latitude > 4) & (data.longitude > 1) & (data.longitude < 3)
    )
    expected = ~in_polygon if inside else in_polygon
    xr.testing.assert_equal(
        result.notnull().transpose("latitude", "longitude"),
        expected.transpose("latitude", "longitude"),
    )


def test_mask_polygon_single_pixel():
    data = xr.DataArray(
        np.ones((1, 1)),
        dims=["latitude", "longitude"],
        coords={"latitude": [0.5], "longitude": [0.5]},
    )
    assert mask_polygon(data, box(0, 0, 1, 1)).notnull().all()
    assert mask_polygon(data, box(5, 5, 6, 6)).isnull().all()


# --- mask --------------------------------------------------------------------


def _grid(values, y, x):
    return xr.DataArray(
        values, dims=["latitude", "longitude"], coords={"latitude": y, "longitude": x}
    )


@pytest.mark.parametrize("dtype", [bool, float])
@pytest.mark.parametrize("y_descending", [False, True])
def test_mask_leaves_pixels_outside_mask_extent(dtype, y_descending):
    c = np.arange(8) + 0.5
    y = c[::-1] if y_descending else c
    data = _grid(np.ones((8, 8)), y, c)
    small = _grid(np.zeros((4, 4), dtype=dtype), y[2:6], c[2:6])
    assert mask(data, small).notnull().all()

    small[0, 0] = 1
    result = mask(data, small)
    assert int(result.isnull().sum()) == 1
    assert bool(result.isnull()[2, 2])


@pytest.mark.parametrize("dtype", [bool, float])
def test_coarse_mask_covers_its_whole_cells(dtype):
    """Pixels past the outermost mask centres still belong to the edge cells."""
    c = np.arange(8) + 0.5
    data = _grid(np.ones((8, 8)), c, c)
    coarse = np.array([1.0, 3.0, 5.0, 7.0])
    assert mask(data, _grid(np.ones((4, 4), dtype=dtype), coarse, coarse)).isnull().all()


# --- aggregate_spatial / ml_predict feature handling -------------------------


def _cube(times, dims=("time", "bands", "latitude", "longitude")):
    """Cube whose value is ``10 * time_index + band_index`` everywhere."""
    values = np.zeros((len(times), 2, 8, 8))
    values += 10 * np.arange(len(times)).reshape(-1, 1, 1, 1)
    values += np.arange(2).reshape(1, -1, 1, 1)
    c = np.arange(8) + 0.5
    return xr.DataArray(
        values,
        dims=["time", "bands", "latitude", "longitude"],
        coords={"time": times, "bands": ["red", "nir"], "latitude": c, "longitude": c},
    ).transpose(*dims)


GEOMS = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 4), box(4, 4, 8, 8)], crs=4326)


def test_aggregate_spatial_monthly_labels_are_band_major():
    out = aggregate_spatial(_cube(pd.date_range("2023-01-01", periods=2, freq="MS")), GEOMS)
    cols = ["red_2023-01", "red_2023-02", "nir_2023-01", "nir_2023-02"]
    assert [c for c in out.columns if c != "geometry"] == cols
    assert out[cols].iloc[0].tolist() == [0, 10, 1, 11]


@pytest.mark.parametrize(
    "times, expected",
    [
        (pd.to_datetime(["2023-01-01", "2023-01-06"]), ["2023-01-01", "2023-01-06"]),
        (["2023-001", "2023-002"], ["2023-001", "2023-002"]),
        (pd.to_datetime(["2023-01-01", "2023-01-01"]), None),
    ],
)
def test_aggregate_spatial_labels_are_unique(times, expected):
    out = aggregate_spatial(_cube(times), GEOMS)
    cols = [c for c in out.columns if c != "geometry"]
    assert len(set(cols)) == len(cols) == 4
    if expected is not None:
        assert cols == [f"{b}_{t}" for b in ("red", "nir") for t in expected]


class _RecordingEstimator:
    """Stands in for a fitted estimator and records the matrix it is given."""

    def fit(self, X, y):
        self.fitted = X

    def predict(self, X):
        assert np.array_equal(X, np.tile(self.fitted[0], (len(X), 1)))
        return np.zeros(len(X))


@pytest.mark.parametrize("dimension", [["bands", "time"], ["time", "bands"]])
@pytest.mark.parametrize("dask", [False, True])
def test_predict_sees_features_in_training_order(dimension, dask):
    cube = _cube(pd.date_range("2023-01-01", periods=3, freq="MS"))
    training = aggregate_spatial(cube, GEOMS)
    training["label"] = [0, 1]

    model = mlm_class_random_forest(max_variables="sqrt", dimension=dimension)
    model._estimator = _RecordingEstimator()
    trained = ml_fit(model, training, target="label")
    if dask:
        cube = cube.chunk({"time": 1, "latitude": 4})
    assert ml_predict(cube, trained).compute().shape == (1, 8, 8)


def test_aggregate_spatial_rejects_unknown_reducer():
    cube = _cube(pd.date_range("2023-01-01", periods=2, freq="MS"))
    with pytest.raises(ValueError, match="std"):
        aggregate_spatial(cube, GEOMS, reducer="std")

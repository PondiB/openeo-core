"""TempCNN convolves over time, with the bands as channels."""

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Point

pytest.importorskip("torch")

from openeo_core.model import (  # noqa: E402
    load_stac_ml, ml_fit, ml_predict, mlm_class_tempcnn, save_ml_model,
)
from openeo_core.model.base import _band_time_layout  # noqa: E402

BANDS = ["red", "nir"]
TIMES = [f"2017-{m:02d}" for m in range(1, 7)]
NAMES = [f"{b}_{t}" for b in BANDS for t in TIMES]


def _model(**kwargs):
    options = dict(
        cnn_layers=[16, 16], cnn_kernels=[3, 3], cnn_dropout_rates=[0.0, 0.0],
        dense_layer_nodes=16, epochs=30, batch_size=16, seed=0,
    )
    return mlm_class_tempcnn(**{**options, **kwargs})


def _training(names=NAMES, n=80):
    """Two classes with the same values, peaking in month 2 or month 5."""
    rng = np.random.default_rng(0)
    label = np.arange(n) % 2
    X = rng.normal(0, 0.1, (n, 2, 6))
    X[np.arange(n), 1, np.where(label, 4, 1)] += 3
    gdf = gpd.GeoDataFrame(
        X.reshape(n, -1), columns=NAMES, geometry=[Point(i, 0) for i in range(n)]
    )[[*names, "geometry"]]
    gdf["label"] = label
    return gdf


def _cube():
    values = np.zeros((2, 6, 2, 3))
    values[1, 1, 0], values[1, 4, 1] = 3, 3  # first row class 0, second class 1
    return xr.DataArray(
        values, dims=("bands", "time", "latitude", "longitude"),
        coords={"bands": BANDS, "time": TIMES},
    )


@pytest.mark.parametrize("names, expected", [
    (["red_2017-01", "red_2017-02", "nir_2017-01", "nir_2017-02"], [[0, 1], [2, 3]]),
    (["red_2017-01", "nir_2017-01", "red_2017-02", "nir_2017-02"], [[0, 2], [1, 3]]),
    (["my_band_2017", "my_band_2018"], [[0, 1]]),
    (["red_2017-01-01T00:00:00_0", "red_2017-01-01T00:00:00_1"], [[0, 1]]),
    (["red_2017-01", "red_2017-02", "nir_2017-01"], None),  # incomplete
    (["red_2017", "nir_2017"], None),                       # a single time
    (["red", "nir"], None),
    (["red_mean", "red_std", "nir_mean", "nir_std"], None),
    ([], None),
])
def test_layout_from_feature_names(names, expected):
    assert _band_time_layout(names) == expected


@pytest.mark.parametrize("names", [NAMES, NAMES[::2] + NAMES[1::2]])
def test_learns_when_a_band_peaks(names):
    trained = ml_fit(_model(), _training(names), "label")

    network = trained._estimator._module
    assert network.conv[0].in_channels == 2
    result = ml_predict(_cube(), trained).squeeze("predictions")
    np.testing.assert_array_equal(result, [[0, 0, 0], [1, 1, 1]])


def test_channels_are_bands_over_time():
    import torch

    names = NAMES[::2] + NAMES[1::2]
    network = ml_fit(_model(epochs=1), _training(names), "label")._estimator._module
    seen = []
    network.conv.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    network.eval()
    network(torch.tensor([[float(NAMES.index(n)) for n in names]]))
    # January..June for red, then for nir, up to the order of the time steps
    np.testing.assert_array_equal(
        np.sort(seen[0][0].numpy(), axis=1), [np.arange(6), np.arange(6, 12)]
    )


@pytest.mark.parametrize("kernels", [[2, 4], [3, 6], [7, 7]])
def test_any_kernel_size(kernels):
    trained = ml_fit(_model(cnn_kernels=kernels, epochs=1), _training(), "label")
    assert ml_predict(_cube(), trained).sizes["latitude"] == 2


def test_other_feature_names_form_a_single_series():
    gdf = _training().rename(columns={n: f"f{i}" for i, n in enumerate(NAMES)})
    trained = ml_fit(_model(epochs=1), gdf, "label")
    assert trained._estimator._module.conv[0].in_channels == 1


def test_save_and_load(tmp_path):
    trained = ml_fit(_model(), _training(), "label")
    assert save_ml_model(trained, "m", options={"directory": str(tmp_path)})
    loaded = load_stac_ml(str(tmp_path / "m" / "m.stac.json"))
    xr.testing.assert_identical(ml_predict(_cube(), loaded), ml_predict(_cube(), trained))


def test_models_saved_before_the_layout_still_predict():
    gdf = _training().rename(columns={n: f"f{i}" for i, n in enumerate(NAMES)})
    trained = ml_fit(_model(), gdf, "label")
    expected = ml_predict(_cube(), trained)
    del trained._estimator._module.layout
    xr.testing.assert_identical(ml_predict(_cube(), trained), expected)

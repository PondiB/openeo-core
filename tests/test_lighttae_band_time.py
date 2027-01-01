"""LightTAE attends over time, on standardised band values."""

import numpy as np
import pytest
import xarray as xr

torch = pytest.importorskip("torch")

from openeo_core.model import (  # noqa: E402
    load_stac_ml, ml_fit, ml_predict, mlm_class_lighttae, save_ml_model,
)
from .test_tempcnn_band_time import BANDS, NAMES, TIMES, _cube, _training  # noqa: E402


def _fit(names=NAMES, scale=1.0, offset=0.0, rename=False, **kwargs):
    gdf = _training(names)
    gdf[names] = gdf[names] * scale + offset
    if rename:
        gdf = gdf.rename(columns={n: f"f{i}" for i, n in enumerate(names)})
    options = {"epochs": 40, "batch_size": 16, "seed": 0, **kwargs}
    return ml_fit(mlm_class_lighttae(**options), gdf, "label")


EXPECTED = [[0, 0, 0], [1, 1, 1]]


@pytest.mark.parametrize("names", [NAMES, NAMES[::2] + NAMES[1::2]])
def test_learns_when_a_band_peaks(names):
    trained = _fit(names)
    network = trained._estimator._module
    assert network.input_proj.in_features == len(BANDS)
    assert network.pos_enc.shape[1] == len(TIMES)
    np.testing.assert_array_equal(
        ml_predict(_cube(), trained).squeeze("predictions"), EXPECTED
    )


@pytest.mark.parametrize("learning_rate", [0.0005, 0.005])
def test_learns_from_unscaled_reflectances(learning_rate):
    trained = _fit(scale=1000, offset=3000, learning_rate=learning_rate)
    result = ml_predict(_cube() * 1000 + 3000, trained).squeeze("predictions")
    np.testing.assert_array_equal(result, EXPECTED)


def test_constant_feature_does_not_break_training():
    gdf = _training()
    gdf[NAMES[0]] = 0.1
    trained = ml_fit(mlm_class_lighttae(epochs=40, batch_size=16, seed=0), gdf, "label")
    assert torch.isfinite(trained._estimator._module.input_std).all()
    X = gdf[NAMES].to_numpy()
    assert (trained._estimator.predict(X) == gdf["label"]).all()


def test_other_feature_names_form_a_single_series():
    network = _fit(rename=True, epochs=1)._estimator._module
    assert network.input_proj.in_features == 1
    assert network.pos_enc.shape[1] == len(NAMES)


def test_save_and_load(tmp_path):
    trained = _fit()
    assert save_ml_model(trained, "m", options={"directory": str(tmp_path)})
    loaded = load_stac_ml(str(tmp_path / "m" / "m.stac.json"))
    xr.testing.assert_identical(ml_predict(_cube(), loaded), ml_predict(_cube(), trained))


def test_models_saved_by_earlier_versions_still_predict():
    """They have no layout and no scaling buffers."""
    trained = _fit(rename=True, epochs=1)
    network = trained._estimator._module
    network.input_mean.zero_()
    network.input_std.fill_(1)
    expected = ml_predict(_cube(), trained)
    del network.layout, network.input_mean, network.input_std
    xr.testing.assert_identical(ml_predict(_cube(), trained), expected)

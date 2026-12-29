"""Label handling, retraining and cross-backend behaviour of the ML models."""

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Point

from openeo_core.model import (
    load_stac_ml,
    ml_fit,
    ml_predict,
    mlm_class_lighttae,
    mlm_class_tempcnn,
    mlm_class_xgboost,
    save_ml_model,
)


def _training(labels):
    """40 samples whose first feature fully determines the label."""
    f1 = np.repeat(np.linspace(0, 1, len(labels)), 40 // len(labels))
    y = np.repeat(np.array(labels, dtype=object), 40 // len(labels))
    gdf = gpd.GeoDataFrame({"f1": f1, "f2": 0.0, "label": y}, geometry=[Point(0, 0)] * len(y))
    gdf["label"] = gdf["label"].infer_objects()
    return gdf


@pytest.mark.parametrize("labels", [["crop", "forest"], [1, 2], [10, 20, 40, 70]])
@pytest.mark.parametrize("dask", [False, True])
def test_xgboost_returns_original_labels(labels, dask, tmp_path):
    pytest.importorskip("xgboost")
    model = mlm_class_xgboost(seed=0, subsample=1, min_split_loss=0)
    trained = ml_fit(model, _training(labels), target="label")
    assert save_ml_model(trained, "m", {"directory": str(tmp_path)})

    cube = xr.DataArray(
        np.stack([np.linspace(0, 1, len(labels)), np.zeros(len(labels))], axis=1),
        dims=["x", "bands"],
        coords={"bands": ["f1", "f2"]},
    )
    if dask:
        cube = cube.chunk({"x": 1})
    for m in (trained, load_stac_ml(str(tmp_path / "m" / "m.stac.json"))):
        preds = ml_predict(cube, m)
        computed = preds.compute()
        assert computed.values.ravel().tolist() == labels
        assert preds.dtype == computed.dtype


def test_xgboost_rejects_missing_labels():
    pytest.importorskip("xgboost")
    with pytest.raises(ValueError, match="missing"):
        ml_fit(mlm_class_xgboost(), _training([0.0, np.nan]), target="label")


@pytest.mark.parametrize("factory", [mlm_class_tempcnn, mlm_class_lighttae])
def test_torch_models_can_be_retrained(factory):
    pytest.importorskip("torch")
    gdf = _training([0, 1])
    first = ml_fit(factory(epochs=1, seed=0), gdf, target="label")
    before = first._estimator.predict(gdf[["f1", "f2"]].to_numpy())
    second = ml_fit(first, _training([0, 1, 2, 3]), target="label")
    assert second._estimator is not first._estimator
    # Retraining must leave the first model untouched.
    assert np.array_equal(first._estimator.predict(gdf[["f1", "f2"]].to_numpy()), before)


_XGB_THEN_TORCH = """
import geopandas as gpd, numpy as np
from shapely.geometry import Point
from openeo_core.model import ml_fit, mlm_class_tempcnn, mlm_class_xgboost
g = gpd.GeoDataFrame(np.random.rand(20, 6), columns=list("abcdef"), geometry=[Point(0, 0)] * 20)
g["label"] = [0, 1] * 10
ml_fit(mlm_class_xgboost(seed=0), g, "label")
ml_fit(mlm_class_tempcnn(epochs=1, seed=0), g, "label")
"""


def test_xgboost_then_torch_does_not_hang():
    """Needs a fresh process: the outcome depends on library load order."""
    pytest.importorskip("xgboost")
    pytest.importorskip("torch")
    subprocess.run([sys.executable, "-c", _XGB_THEN_TORCH], check=True, timeout=45)

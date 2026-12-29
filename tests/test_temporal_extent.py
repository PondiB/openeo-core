"""Left-closed temporal interval handling in filter_temporal and load_stac."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import openeo_core
from openeo_core.io.stac import load_stac
from openeo_core.ops.raster import filter_temporal


def _series(times):
    return xr.DataArray(np.arange(len(times)), dims=["time"], coords={"time": times})


DAYS = pd.date_range("2023-01-01", periods=5, freq="12h")


@pytest.mark.parametrize(
    "extent, expected",
    [
        (("2023-01-01", "2023-01-02"), [0, 1]),
        (("2023-01-01", "2023-01-03"), [0, 1, 2, 3]),
        (("2023-01-01T12:00:00Z", "2023-01-02T12:00:00Z"), [1, 2]),
        (("2023-01-01T14:00:00+02:00", "2023-01-02"), [1]),
        ((None, "2023-01-02"), [0, 1]),
        (("2023-01-02", None), [2, 3, 4]),
    ],
)
def test_filter_temporal_excludes_end(extent, expected):
    assert filter_temporal(_series(DAYS), extent=extent).values.tolist() == expected


def test_filter_temporal_unsorted_times():
    result = filter_temporal(_series(DAYS[::-1]), extent=("2023-01-01", "2023-01-02"))
    assert result.values.tolist() == [3, 4]


def test_filter_temporal_period_labels():
    """Labels written by aggregate_temporal are strings, not datetimes."""
    data = _series(["2023-01", "2023-02", "2023-03"])
    assert filter_temporal(data, extent=("2023-01", "2023-03")).values.tolist() == [0, 1]
    assert filter_temporal(data, extent=("2023-02", None)).values.tolist() == [1, 2]


@pytest.mark.parametrize("extent", [("2023-01-02", "2023-01-02"), ("2023-01-03", "2023-01-01")])
def test_empty_extent_raises(extent):
    with pytest.raises(openeo_core.TemporalExtentEmpty):
        filter_temporal(_series(DAYS), extent=extent)


def _items(*datetimes):
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "stac_version": "1.0.0",
                "id": dt,
                "geometry": None,
                "properties": {"datetime": dt},
                "links": [],
                "assets": {},
            }
            for dt in datetimes
        ],
    }


@pytest.mark.parametrize(
    "extent, expected",
    [
        (("2023-06-01", "2023-06-30"), ["2023-06-01T00:00:00Z", "2023-06-29T23:00:00Z"]),
        (("2023-06-01T00:00:00Z", "2023-06-02T00:00:00Z"), ["2023-06-01T00:00:00Z"]),
        (("2023-06-30", None), ["2023-06-30T00:00:00Z"]),
    ],
)
def test_load_stac_temporal_extent(monkeypatch, extent, expected):
    seen = []

    def fake_stack(items, **kwargs):
        seen.extend(item.id for item in items)
        return xr.DataArray(np.zeros((1, 1, 1, 1)), dims=["time", "band", "y", "x"])

    monkeypatch.setattr("stackstac.stack", fake_stack)
    source = _items("2023-06-01T00:00:00Z", "2023-06-29T23:00:00Z", "2023-06-30T00:00:00Z")
    load_stac(source, temporal_extent=extent)
    assert seen == expected

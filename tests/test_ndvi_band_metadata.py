"""``ndvi(target_band=...)`` on cubes whose bands carry STAC metadata."""

import numpy as np
import pytest
import xarray as xr

from openeo_core.ops.raster import ndvi


@pytest.fixture
def cube():
    values = np.stack([np.full((2, 3, 3), 1000.0), np.full((2, 3, 3), 3000.0)], axis=1)
    return xr.DataArray(
        values,
        dims=("time", "bands", "latitude", "longitude"),
        coords={
            "time": [0, 1],
            "bands": ["red", "nir"],
            "title": ("bands", ["Band 4 - Red - 10m", "Band 8 - NIR - 10m"]),
            "gsd": ("bands", [10, 10]),
            "epsg": 32630,
        },
    )


@pytest.mark.parametrize("chunked", [False, True])
def test_target_band_is_appended(cube, chunked):
    out = ndvi(cube.chunk() if chunked else cube, target_band="NDVI")

    assert out.dims == cube.dims
    assert list(out.bands.values) == ["red", "nir", "NDVI"]
    np.testing.assert_allclose(out.sel(bands="NDVI"), 0.5)
    np.testing.assert_array_equal(out.isel(bands=[0, 1]), cube)


def test_band_metadata_is_kept_and_empty_for_the_new_band(cube):
    out = ndvi(cube, target_band="NDVI")

    assert list(out.title.values) == ["Band 4 - Red - 10m", "Band 8 - NIR - 10m", None]
    np.testing.assert_array_equal(out.gsd, [10, 10, np.nan])
    assert out.epsg.item() == 32630


def test_metadata_along_bands_and_time(cube):
    cube = cube.assign_coords(offset=(("time", "bands"), [[1, 2], [3, 4]]))

    out = ndvi(cube, target_band="NDVI")

    np.testing.assert_array_equal(out.offset, [[1, 2, np.nan], [3, 4, np.nan]])


def test_input_is_not_changed(cube):
    before = cube.copy(deep=True)
    ndvi(cube, target_band="NDVI")
    xr.testing.assert_identical(cube, before)

"""Extents and polygons are converted to the CRS of the data."""

import datetime as dt

import geopandas as gpd
import numpy as np
import pystac
import pytest
import rasterio
import rioxarray  # noqa: F401
import xarray as xr
import xvec  # noqa: F401
from pyproj import CRS
from rasterio.transform import from_origin
from shapely.geometry import Point, box, mapping

import openeo_core.io.collection as collection
from openeo_core import DataCube
from openeo_core.ops.raster import mask_polygon, resample_spatial
from openeo_core.ops.vector import vector_buffer, vector_reproject

X0, Y1, SIZE = 500_000, 5_000_200, 20  # 10 m pixels, EPSG:32632
VALUES = np.arange(SIZE * SIZE, dtype="float32").reshape(SIZE, SIZE)
# Covers rows 5-9 and columns 5-14; edges lie between centres and pixel borders.
UTM_BOX = (X0 + 52, Y1 - 98, X0 + 148, Y1 - 52)
WKT = CRS.from_epsg(32632).to_wkt()


def _extent(bounds, crs=None):
    extent = dict(zip(("west", "south", "east", "north"), bounds))
    return extent if crs is None else {**extent, "crs": crs}


def _wgs84(geom=box(*UTM_BOX)):
    return gpd.GeoSeries([geom], crs=32632).to_crs(4326)


# --- loaders ----------------------------------------------------------------


@pytest.fixture(scope="module", params=["item", "asset", "code_only"])
def item(request, tmp_path_factory):
    """A STAC item with its projection on the item or only on the asset.

    ``code_only`` is how Planetary Computer publishes Sentinel-2: ``proj:code``
    on the item, the grid on the asset, and no ``proj:epsg``.
    """
    path = tmp_path_factory.mktemp("stac") / "a.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=1,
        dtype="float32", crs="EPSG:32632", transform=from_origin(X0, Y1, 10, 10),
    ) as dst:
        dst.write(VALUES, 1)
    footprint = _wgs84(box(X0, Y1 - 200, X0 + 200, Y1)).iloc[0]
    proj = {
        "proj:code": "EPSG:32632", "proj:epsg": 32632, "proj:shape": [SIZE, SIZE],
        "proj:transform": [10, 0, X0, 0, -10, Y1],
    }
    on_item, on_asset = (proj, {}) if request.param == "item" else ({}, proj)
    if request.param == "code_only":
        del proj["proj:epsg"]
        on_item = {"proj:code": proj.pop("proj:code")}
    result = pystac.Item(
        "a", mapping(footprint), list(footprint.bounds),
        dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc), on_item,
    )
    result.add_asset("B04", pystac.Asset(
        str(path), media_type="image/tiff; application=geotiff",
        extra_fields=on_asset,
    ))
    return result


@pytest.fixture(params=["load_collection", "load_stac"])
def load(request, item):
    searches = []

    class Loader(collection.BaseCollectionLoader):
        DEFAULT_API_URL = "https://example.com"

        def _open_catalog(self):
            return self

        def search(self, **kwargs):
            searches.append(kwargs)
            return self

        def items(self):
            return iter([item])

    def run(extent, **kwargs):
        if request.param == "load_collection":
            return DataCube.load_collection(
                "c", adapter=Loader(), spatial_extent=extent, **kwargs
            ).data
        return DataCube.load_stac(item.to_dict(), spatial_extent=extent, **kwargs).data

    run.searches = searches
    return run


@pytest.mark.parametrize("crs", [32632, "EPSG:32632", WKT])
def test_projected_box(load, crs):
    cube = load(_extent(UTM_BOX, crs))
    assert int(cube.epsg) == 32632
    assert cube.longitude.values.tolist() == [X0 + 55 + 10 * i for i in range(10)]
    np.testing.assert_array_equal(cube.squeeze().values, VALUES[5:10, 5:15])
    if load.searches:
        np.testing.assert_allclose(
            load.searches[0]["bbox"], _wgs84().total_bounds, atol=1e-6
        )


@pytest.mark.parametrize("crs", [None, 4326, "EPSG:4326"])
def test_wgs84_box_keeps_the_grid_of_the_data(load, crs):
    """An explicit 4326 used to resample the data to a lat/lon grid."""
    cube = load(_extent(_wgs84().total_bounds, crs))
    assert int(cube.epsg) == 32632
    np.testing.assert_array_equal(cube.squeeze().values, VALUES[5:10, 5:15])


def test_box_in_another_projection(load):
    mercator = gpd.GeoSeries([box(*UTM_BOX)], crs=32632).to_crs(3857).total_bounds
    cube = load(_extent(mercator, 3857))
    assert int(cube.epsg) == 32632
    np.testing.assert_array_equal(cube.squeeze().values, VALUES[5:10, 5:15])


def test_output_crs_can_be_chosen(load):
    cube = load(_extent(UTM_BOX, 32632), epsg=4326, resolution=0.0001)
    assert int(cube.epsg) == 4326
    west, south, east, north = _wgs84().total_bounds
    assert abs(float(cube.longitude.min()) - west) < 2e-4
    assert abs(float(cube.latitude.max()) - north) < 2e-4


def test_metres_without_crs_raise(load):
    with pytest.raises(ValueError, match="not degrees"):
        load(_extent(UTM_BOX))


# --- raster operations ------------------------------------------------------


def _raster(kind):
    """A UTM cube whose CRS is stored like rioxarray or stackstac does."""
    cube = xr.DataArray(
        VALUES, dims=["latitude", "longitude"],
        coords={
            "latitude": Y1 - 5 - 10.0 * np.arange(SIZE),
            "longitude": X0 + 5 + 10.0 * np.arange(SIZE),
        },
    )
    if kind == "rioxarray":
        return cube.rio.write_crs(32632)
    return cube.assign_coords(epsg=32632) if kind == "stackstac" else cube


@pytest.mark.parametrize("kind", ["rioxarray", "stackstac"])
def test_filter_bbox_converts_the_box(kind):
    cube = DataCube(_raster(kind))
    west, south, east, north = _wgs84().total_bounds
    for result in (
        cube.filter_bbox(west=west, south=south, east=east, north=north),
        cube.filter_bbox(**_extent(UTM_BOX, 32632)),
        cube.filter_bbox(**_extent(UTM_BOX, WKT)),
    ):
        np.testing.assert_array_equal(result.data.values, VALUES[5:10, 5:15])
    with pytest.raises(ValueError, match="not degrees"):
        cube.filter_bbox(**_extent(UTM_BOX))


def test_filter_bbox_without_known_crs_uses_the_coordinates():
    result = DataCube(_raster(None)).filter_bbox(**_extent(UTM_BOX))
    np.testing.assert_array_equal(result.data.values, VALUES[5:10, 5:15])


@pytest.mark.parametrize("kind", ["rioxarray", "stackstac"])
def test_mask_polygon_converts_the_polygons(kind):
    cube = _raster(kind)
    expected = np.full_like(VALUES, np.nan)
    expected[5:10, 5:15] = VALUES[5:10, 5:15]
    legacy = {"crs": {"type": "name", "properties": {"name": "EPSG:32632"}}}
    for polygon in (
        _wgs84(),
        gpd.GeoDataFrame(geometry=_wgs84()),
        mapping(_wgs84().iloc[0]),
        {**mapping(box(*UTM_BOX)), **legacy},
        box(*UTM_BOX),  # no CRS: coordinates of the data
    ):
        np.testing.assert_array_equal(mask_polygon(cube, polygon).values, expected)
    with pytest.raises(ValueError, match="not degrees"):
        mask_polygon(cube, mapping(box(*UTM_BOX)))


def test_resample_uses_the_crs_kept_by_stackstac():
    """Attributes, and the CRS in them, are lost in arithmetic."""
    for extra in ({}, {"time": [0, 1], "bands": ["a"]}):
        cube = _raster("stackstac").expand_dims(extra)
        result = resample_spatial(cube, projection=4326)
        west, south, east, north = _wgs84(
            box(X0, Y1 - 200, X0 + 200, Y1)
        ).total_bounds
        assert west - 1e-3 < float(result.longitude.mean()) < east + 1e-3
        assert south - 1e-3 < float(result.latitude.mean()) < north + 1e-3


# --- vector cubes -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["geopandas", "dask", "xvec"])
def test_vector_filter_bbox_converts_the_box(kind):
    points = [Point(X0 + 100, Y1 - 70), Point(X0 + 5000, Y1)]
    if kind == "xvec":
        data = xr.DataArray(
            [0, 1], dims=["geom"], coords={"geom": points}
        ).xvec.set_geom_indexes("geom", crs=32632)
    else:
        data = gpd.GeoDataFrame({"v": [0, 1]}, geometry=points, crs=32632)
        if kind == "dask":
            data = pytest.importorskip("dask_geopandas").from_geopandas(data, npartitions=1)
    for extent in (_extent(_wgs84().total_bounds), _extent(UTM_BOX, 32632)):
        result = DataCube(data).filter_bbox(**extent).data
        result = result.compute() if kind == "dask" else result
        assert np.asarray(result if kind == "xvec" else result["v"]).tolist() == [0]


def test_xvec_buffer_and_reproject_keep_track_of_the_crs():
    """Both used to fail because the CRS of the cube was not found."""
    cube = xr.DataArray(
        [0], dims=["geom"], coords={"geom": [Point(X0, Y1)]}
    ).xvec.set_geom_indexes("geom", crs=32632)
    buffered = vector_buffer(cube, distance=10)
    assert buffered.xindexes["geom"].crs.to_epsg() == 32632
    assert buffered.geom.values[0].bounds == (X0 - 10, Y1 - 10, X0 + 10, Y1 + 10)

    reprojected = vector_reproject(buffered, projection=4326)
    assert reprojected.xindexes["geom"].crs.to_epsg() == 4326
    centre = reprojected.geom.values[0].centroid
    expected = _wgs84(Point(X0, Y1)).iloc[0]
    assert centre.distance(expected) < 1e-6

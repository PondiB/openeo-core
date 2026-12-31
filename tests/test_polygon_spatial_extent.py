"""Polygons as ``spatial_extent``, loaded from real GeoTIFFs."""

import datetime as dt

import geopandas as gpd
import numpy as np
import pystac
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box, mapping

import openeo_core.io.collection as collection
from openeo_core import DataCube, NoDataAvailable
from openeo_core.io.stac import load_stac
from openeo_core.ops.raster import aggregate_spatial

X0, Y1, SIZE = 500_000, 5_000_200, 20  # 10 m pixels, EPSG:32632
VALUES = np.arange(SIZE * SIZE, dtype="float32").reshape(SIZE, SIZE)
# Edges avoid pixel borders and centres, where CRS rounding could go either way.
TRIANGLE = Polygon([(X0 + 22, Y1 - 153), (X0 + 131, Y1 - 148), (X0 + 63, Y1 - 31)])
SQUARE = box(X0 + 151, Y1 - 189, X0 + 179, Y1 - 161)


def _item(folder, name, x0, day):
    path = folder / f"{name}.tif"
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=1,
        dtype="float32", crs="EPSG:32632", transform=from_origin(x0, Y1, 10, 10),
    ) as dst:
        dst.write(VALUES, 1)
    footprint = _wgs84(box(x0, Y1 - 200, x0 + 200, Y1)).iloc[0]
    item = pystac.Item(
        name, mapping(footprint), list(footprint.bounds),
        dt.datetime(2023, 1, day, tzinfo=dt.timezone.utc),
        {"proj:epsg": 32632, "proj:shape": [SIZE, SIZE],
         "proj:transform": [10, 0, x0, 0, -10, Y1]},
    )
    media_type = "image/tiff; application=geotiff"
    item.add_asset("B04", pystac.Asset(str(path), media_type=media_type))
    return item


def _utm(*geoms):
    return gpd.GeoSeries(list(geoms), crs="EPSG:32632")


def _wgs84(*geoms):
    return _utm(*geoms).to_crs(4326)


@pytest.fixture(scope="module")
def items(tmp_path_factory):
    folder = tmp_path_factory.mktemp("stac")
    return [_item(folder, "here", X0, 1), _item(folder, "elsewhere", X0 + 5000, 2)]


@pytest.fixture(params=["load_collection", "load_stac"])
def load(request, items):
    """Load the items with either loader; ``load.searches`` has the searches."""
    searches = []

    class Loader(collection.BaseCollectionLoader):
        DEFAULT_API_URL = "https://example.com"

        def _open_catalog(self):
            return self

        def search(self, **kwargs):
            searches.append(kwargs)
            return self

        def items(self):
            return iter(items)

    def run(extent, **kwargs):
        if request.param == "load_collection":
            return DataCube.load_collection(
                "c", adapter=Loader(), spatial_extent=extent, **kwargs
            ).data
        source = pystac.ItemCollection(items).to_dict()
        return DataCube.load_stac(source, spatial_extent=extent, **kwargs).data

    run.searches = searches
    return run


def _assert_only_inside(cube, *polygons):
    """Loaded pixels hold the source value if inside a polygon, else NaN."""
    xx, yy = np.meshgrid(cube.longitude, cube.latitude)
    inside = shapely.contains_xy(shapely.union_all(polygons), xx, yy)
    cols, rows = ((xx - X0) // 10).astype(int), ((Y1 - yy) // 10).astype(int)
    assert cube.sizes["time"] == 1  # the item elsewhere is left out
    np.testing.assert_array_equal(
        cube.isel(time=0, bands=0).values,
        np.where(inside, VALUES[rows, cols], np.nan),
    )
    assert inside.any() and not inside.all()


def _feature(geom):
    return {"type": "Feature", "properties": {}, "geometry": mapping(geom)}


def test_geojson_types(load):
    triangle, square = _wgs84(TRIANGLE, SQUARE)
    both = shapely.union_all([triangle, square])
    empty = {"type": "Feature", "properties": {}, "geometry": None}
    for extent, expected in [
        (mapping(triangle), [TRIANGLE]),
        (mapping(both), [TRIANGLE, SQUARE]),
        (_feature(triangle), [TRIANGLE]),
        (
            {"type": "FeatureCollection",
             "features": [_feature(triangle), empty, _feature(square)]},
            [TRIANGLE, SQUARE],
        ),
    ]:
        _assert_only_inside(load(extent), *expected)


def test_vector_cubes(load):
    series = _utm(TRIANGLE, SQUARE)
    frame = gpd.GeoDataFrame(geometry=series)
    for extent in (series, frame, frame.to_crs(4326), DataCube(frame)):
        _assert_only_inside(load(extent), TRIANGLE, SQUARE)


def test_result_covers_the_bounding_box_in_the_native_crs(load):
    cube = load(_wgs84(SQUARE))
    assert int(cube.epsg) == 32632
    assert cube.longitude.values.tolist() == [X0 + 155, X0 + 165, X0 + 175]
    assert cube.latitude.values.tolist() == [Y1 - 165, Y1 - 175, Y1 - 185]
    if load.searches:
        west, south, east, north = load.searches[0]["bbox"]
        assert (west, south, east, north) == tuple(_wgs84(SQUARE).total_bounds)


def test_geojson_with_legacy_crs_member(load):
    crs = {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32632"}}
    _assert_only_inside(load({**mapping(TRIANGLE), "crs": crs}), TRIANGLE)


def test_custom_fill_value_and_dtype_are_kept(load):
    fill = np.uint16(9999)
    cube = load(_utm(TRIANGLE), dtype=np.dtype("uint16"), fill_value=fill, rescale=False)
    assert cube.dtype == np.uint16
    values = cube.values
    assert (values == fill).any() and (values != fill).any()


def test_loading_stays_lazy(load):
    assert load(_utm(TRIANGLE)).chunks is not None


def test_no_data_available(load):
    far_away = box(X0 + 90_000, Y1, X0 + 90_100, Y1 + 100)
    between_centres = box(X0 + 21, Y1 - 24, X0 + 23, Y1 - 22)
    for polygon in (far_away, between_centres):
        with pytest.raises(NoDataAvailable):
            load(_utm(polygon))


@pytest.mark.parametrize(
    ("extent", "error", "match"),
    [
        (mapping(Point(9, 45)), ValueError, "bounding box"),
        ({"type": "FeatureCollection", "features": []}, ValueError, "non-empty"),
        (gpd.GeoSeries([Point(9, 45)], crs=4326), ValueError, "Polygon"),
        (gpd.GeoSeries([box(9, 45, 10, 46)]), ValueError, "no CRS"),
        ("9,45,10,46", TypeError, "str"),
    ],
)
def test_unsupported_extents(load, extent, error, match):
    with pytest.raises(error, match=match):
        load(extent)
    assert not load.searches


def test_loaded_coordinates_are_pixel_centres(load, items):
    """Statistics were off by half a pixel with stackstac's corner labels."""
    west, south, east, north = _wgs84(box(X0, Y1 - 200, X0 + 200, Y1)).total_bounds
    cube = load(dict(west=west, south=south, east=east, north=north)).isel(time=[0])
    out = aggregate_spatial(cube, gpd.GeoDataFrame(geometry=_utm(SQUARE)))
    assert out.iloc[0, 0] == VALUES[16:19, 15:18].mean()

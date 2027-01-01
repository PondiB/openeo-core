"""Shared handling of coordinate reference systems and openEO spatial extents."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr
from pyproj import CRS, Transformer
from shapely.geometry import shape

from openeo_core.exceptions import NoDataAvailable


def cube_crs(data: Any) -> CRS | None:
    """Return the CRS of a raster cube, or ``None`` if it is unknown."""
    import rioxarray  # noqa: F401  (registers the .rio accessor)

    crs = data.rio.crs
    if crs is not None:
        epsg = crs.to_epsg()
        return CRS.from_epsg(epsg) if epsg else CRS.from_wkt(crs.to_wkt())
    # stackstac keeps an "epsg" coordinate, also when attributes are dropped.
    if "epsg" in data.coords and data.coords["epsg"].size == 1:
        return CRS.from_epsg(int(data.coords["epsg"].item()))
    return None


def transform_bbox(bounds: Any, src: Any, dst: Any) -> list[float]:
    """Return the envelope of ``(west, south, east, north)`` in another CRS."""
    src, dst = CRS.from_user_input(src), CRS.from_user_input(dst)
    west, south, east, north = bounds = [float(value) for value in bounds]
    _check_degrees(bounds, src)
    if src.equals(dst, ignore_axis_order=True):
        return bounds
    result = Transformer.from_crs(src, dst, always_xy=True).transform_bounds(
        west, south, east, north, densify_pts=21
    )
    if not np.isfinite(result).all():
        raise ValueError(f"The extent {bounds} cannot be converted to {dst.name}.")
    return list(result)


def transform_geometries(geoms: gpd.GeoSeries, dst: Any) -> gpd.GeoSeries:
    """Convert geometries with a known CRS to another CRS."""
    if len(geoms):
        _check_degrees(geoms.total_bounds, geoms.crs)
    return geoms.to_crs(dst)


def _check_degrees(bounds: Any, crs: CRS) -> None:
    west, south, east, north = bounds
    if crs.is_geographic and (
        max(abs(west), abs(east)) > 360 or max(abs(south), abs(north)) > 90
    ):
        raise ValueError(
            f"The coordinates {[float(v) for v in bounds]} are not degrees, but their "
            f"CRS is {crs.name} (the openEO default). Specify the CRS they are in."
        )


def geojson_crs(geojson: dict) -> Any:
    """GeoJSON is WGS 84 unless it has the "crs" member of older versions."""
    return (geojson.get("crs") or {}).get("properties", {}).get("name", 4326)


def parse_bbox(extent: dict | None) -> tuple[list[float], Any] | None:
    """Split a bounding box into its bounds and CRS (by default WGS 84)."""
    if extent is None:
        return None
    crs = extent.get("crs")
    bounds = [extent[side] for side in ("west", "south", "east", "north")]
    return bounds, 4326 if crs is None else crs


def parse_polygons(extent: Any) -> gpd.GeoSeries | None:
    """Return the polygons of a spatial extent, or ``None`` for a bounding box.

    Accepts a GeoJSON Polygon, MultiPolygon, Feature or FeatureCollection, or
    a vector cube (GeoDataFrame, GeoSeries or their dask versions). Empty
    geometries are ignored.
    """
    if extent is None or (isinstance(extent, dict) and "west" in extent):
        return None

    if isinstance(extent, dict):
        kind = extent.get("type")
        if kind == "FeatureCollection":
            members = [feature.get("geometry") for feature in extent["features"]]
        elif kind == "Feature":
            members = [extent.get("geometry")]
        elif kind in ("Polygon", "MultiPolygon"):
            members = [extent]
        else:
            raise ValueError(
                "spatial_extent must be a bounding box with west, south, east and "
                "north, or a GeoJSON Polygon, MultiPolygon, Feature or "
                f"FeatureCollection; got a dict with type {kind!r}."
            )
        geoms = gpd.GeoSeries(
            [shape(m) for m in members if m is not None], crs=geojson_crs(extent)
        )
    else:
        if hasattr(extent, "compute"):
            extent = extent.compute()
        if not isinstance(extent, (gpd.GeoDataFrame, gpd.GeoSeries)):
            raise TypeError(
                "spatial_extent must be a bounding box, GeoJSON or a vector cube; "
                f"got {type(extent).__name__}."
            )
        geoms = extent.geometry
        if geoms.crs is None:
            raise ValueError("The vector cube used as spatial_extent has no CRS.")

    geoms = geoms[~(geoms.isna() | geoms.is_empty)]
    if len(geoms) == 0:
        raise ValueError("spatial_extent contains no non-empty geometry.")
    if not geoms.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError(
            "spatial_extent only supports Polygon and MultiPolygon geometries; "
            f"got {sorted(set(geoms.geom_type))}."
        )
    return geoms


def items_intersecting(items: list, polygons: gpd.GeoSeries) -> list:
    """Keep the STAC items whose footprint touches a polygon."""
    index = transform_geometries(polygons, 4326).sindex
    return [
        item
        for item in items
        if item.geometry is None
        or len(index.query(shapely.make_valid(shape(item.geometry)), "intersects"))
    ]


def mask_outside(
    stack: xr.DataArray, polygons: gpd.GeoSeries, fill_value: Any = np.nan
) -> xr.DataArray:
    """Set pixels of a stackstac array to no-data unless a polygon has their centre."""
    from rasterio.features import geometry_mask

    inside = geometry_mask(
        polygons,
        out_shape=(stack.sizes["y"], stack.sizes["x"]),
        transform=stack.attrs["transform"],
        invert=True,
    )
    if not inside.any():
        raise NoDataAvailable("No pixel centre lies within the polygons.")
    return stack.where(xr.DataArray(inside, dims=("y", "x")), fill_value)

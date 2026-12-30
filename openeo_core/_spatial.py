"""Shared handling of polygons as openEO spatial extents."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr
from shapely.geometry import shape

from openeo_core.exceptions import NoDataAvailable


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
        # GeoJSON is WGS 84 unless it has the "crs" member of older versions.
        crs = (extent.get("crs") or {}).get("properties", {}).get("name", 4326)
        geoms = gpd.GeoSeries([shape(m) for m in members if m is not None], crs=crs)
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
    index = polygons.to_crs(4326).sindex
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

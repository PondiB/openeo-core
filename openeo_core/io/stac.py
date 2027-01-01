"""STAC loader – load STAC Items / Collections into data cubes.

The default implementation uses **pystac-client** for API searches and
**stackstac** to materialise raster items as lazy xarray DataArrays.
"""

from __future__ import annotations

from typing import Any, Protocol, Union, runtime_checkable

import geopandas as gpd
import xarray as xr

from openeo_core._spatial import (
    items_intersecting,
    mask_outside,
    parse_bbox,
    parse_polygons,
    transform_bbox,
    transform_geometries,
)
from openeo_core.exceptions import NoDataAvailable

# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class StacLoader(Protocol):
    """Protocol for STAC loaders (``load_stac``)."""

    def load_stac(
        self,
        source: str | dict,
        *,
        assets: list[str] | None = None,
        spatial_extent: dict | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
        temporal_extent: tuple[str, str] | None = None,
        **kwargs: Any,
    ) -> Union[xr.DataArray, gpd.GeoDataFrame]:
        ...


# ---------------------------------------------------------------------------
# Default implementation
# ---------------------------------------------------------------------------


class DefaultStacLoader:
    """Load STAC resources using pystac + stackstac.

    Supports:
    * Single STAC Item URL / file path / inline dict  -> raster DataArray
    * STAC ItemCollection / API search URL            -> raster DataArray
    """

    def load_stac(
        self,
        source: str | dict,
        *,
        assets: list[str] | None = None,
        spatial_extent: dict | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
        temporal_extent: tuple[str, str] | None = None,
        **kwargs: Any,
    ) -> Union[xr.DataArray, gpd.GeoDataFrame]:
        import pystac
        import stackstac

        polygons = parse_polygons(spatial_extent)
        bbox = parse_bbox(spatial_extent) if polygons is None else None

        items = self._resolve_items(source)

        # Filter by temporal extent if provided
        if temporal_extent is not None:
            from openeo_core._temporal import parse_temporal_extent, to_utc_naive

            # Left-closed interval: the end is excluded, as in the openEO spec.
            t_start, t_end = parse_temporal_extent(temporal_extent)
            items = [
                it
                for it in items
                if it.datetime is not None
                and (t_start is None or to_utc_naive(it.datetime) >= t_start)
                and (t_end is None or to_utc_naive(it.datetime) < t_end)
            ]

        if polygons is not None:
            items = items_intersecting(items, polygons)

        if len(items) == 0:
            raise NoDataAvailable("No STAC items matched the given filters.")

        from openeo_core.io.collection import _add_proj_epsg, _detect_common_epsg

        # The library treats coordinates as pixel centres.
        stack_kwargs: dict[str, Any] = {"xy_coords": "center"}
        if assets is not None:
            stack_kwargs["assets"] = assets

        stack_kwargs.update(kwargs)
        # Extents are converted to the CRS of the data, not the other way round.
        if stack_kwargs.get("epsg") is None:
            stack_kwargs["epsg"] = _detect_common_epsg(items)
        if polygons is not None:
            polygons = transform_geometries(polygons, stack_kwargs["epsg"])
            bounds = polygons.total_bounds.tolist()
        elif bbox is not None:
            bounds = transform_bbox(*bbox, stack_kwargs["epsg"])
        else:
            bounds = None
        if bounds is not None and "bounds_latlon" not in kwargs:
            stack_kwargs.setdefault("bounds", bounds)

        _add_proj_epsg(items)
        da: xr.DataArray = stackstac.stack(items, **stack_kwargs)
        if polygons is not None:
            da = mask_outside(da, polygons, stack_kwargs.get("fill_value", float("nan")))

        # Normalise dimension names.
        # stackstac produces: (time, band, y, x)
        # We normalise to: (time, bands, latitude, longitude)
        rename: dict[str, str] = {}
        if "band" in da.dims:
            rename["band"] = "bands"
        if "y" in da.dims:
            rename["y"] = "latitude"
        if "x" in da.dims:
            rename["x"] = "longitude"
        if rename:
            da = da.rename(rename)

        return da

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_items(source: str | dict) -> list:
        """Resolve *source* to a list of :class:`pystac.Item` objects."""
        import pystac
        import pystac_client

        if isinstance(source, dict):
            # Inline STAC JSON
            stac_type = source.get("type", "")
            if stac_type == "Feature":
                return [pystac.Item.from_dict(source)]
            if stac_type == "FeatureCollection":
                return [
                    pystac.Item.from_dict(f)
                    for f in source.get("features", [])
                ]
            # Try as catalog / collection
            catalog = pystac.Catalog.from_dict(source)
            return list(catalog.get_all_items())

        # String source – URL or file path
        if source.startswith(("http://", "https://")):
            # Try as a STAC API search endpoint first
            try:
                client = pystac_client.Client.open(source)
                return list(client.get_collection(client.id).get_all_items())  # type: ignore[arg-type]
            except Exception:
                pass

            # Try as a direct STAC Item / Collection JSON URL
            obj = pystac.read_file(source)
            if isinstance(obj, pystac.Item):
                return [obj]
            if isinstance(obj, (pystac.Collection, pystac.Catalog)):
                return list(obj.get_all_items())
            raise ValueError(f"Cannot interpret STAC resource at {source!r}")

        # Local file
        obj = pystac.read_file(source)
        if isinstance(obj, pystac.Item):
            return [obj]
        if isinstance(obj, (pystac.Collection, pystac.Catalog)):
            return list(obj.get_all_items())
        raise ValueError(f"Cannot interpret STAC resource at {source!r}")


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_default = DefaultStacLoader()


def load_stac(
    source: str | dict,
    *,
    assets: list[str] | None = None,
    spatial_extent: dict | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
    temporal_extent: tuple[str, str] | None = None,
    adapter: StacLoader | None = None,
    **kwargs: Any,
) -> Union[xr.DataArray, gpd.GeoDataFrame]:
    """Load STAC items into a data cube.

    Parameters
    ----------
    adapter : StacLoader | None
        Custom STAC loader.  Uses :class:`DefaultStacLoader` when *None*.
    spatial_extent : dict | GeoDataFrame | GeoSeries | None
        Bounding box (WGS 84 unless it has a ``crs``), or polygons as GeoJSON
        or a vector cube; pixels whose centre is outside all polygons are set
        to no-data.
    """
    loader = adapter or _default
    return loader.load_stac(
        source,
        assets=assets,
        spatial_extent=spatial_extent,
        temporal_extent=temporal_extent,
        **kwargs,
    )

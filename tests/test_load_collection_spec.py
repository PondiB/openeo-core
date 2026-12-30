"""``load_collection`` follows https://processes.openeo.org/#load_collection."""

import datetime as dt
import warnings

import pystac
import pytest

import openeo_core.io.collection as collection
from openeo_core.exceptions import NoDataAvailable, TemporalExtentEmpty


def _item(when, start=None):
    properties = {}
    if start is not None:
        properties = {"start_datetime": start, "end_datetime": "2024-01-01T00:00:00Z"}
    return pystac.Item(
        id=str(when or start),
        geometry=None,
        bbox=None,
        datetime=dt.datetime.fromisoformat(when + "+00:00") if when else None,
        properties=properties,
    )


@pytest.fixture
def load(monkeypatch):
    """Return a loader over given items, plus the search arguments it used."""
    searches = []

    def run(items, **kwargs):
        class Catalog:
            def search(self, **search_kwargs):
                searches.append(search_kwargs)
                limit = search_kwargs["max_items"]

                class Result:
                    def items(self):
                        return iter(items[:limit])

                return Result()

        class Loader(collection.BaseCollectionLoader):
            DEFAULT_API_URL = "https://example.com"

            def _open_catalog(self):
                return Catalog()

        # Return the items to stack; ".rename" and co. are not under test.
        class Stacked(list):
            coords = dims = ()

        monkeypatch.setattr(
            collection.stackstac, "stack", lambda found, **kw: Stacked(i.id for i in found)
        )
        return collection.load_collection("c", adapter=Loader(), **kwargs)

    run.searches = searches
    return run


ITEMS = ["2023-01-31T23:59:59", "2023-02-01T00:00:00", "2023-02-01T10:00:00"]


def test_end_is_excluded(load):
    found = load([_item(i) for i in ITEMS], temporal_extent=("2023-01-01", "2023-02-01"))
    assert found == ITEMS[:1]
    # A bare end date would make pystac-client search that whole day.
    assert load.searches[0]["datetime"] == "2023-01-01T00:00:00Z/2023-02-01T00:00:00Z"


def test_end_with_time_and_offset(load):
    extent = ("2023-01-01T00:00:00Z", "2023-02-01T12:00:00+02:00")  # 10:00 UTC
    assert load([_item(i) for i in ITEMS], temporal_extent=extent) == ITEMS[:2]


@pytest.mark.parametrize(
    ("extent", "searched"),
    [
        (("2023-01-01", None), "2023-01-01T00:00:00Z/.."),
        ((None, "2024-01-01"), "../2024-01-01T00:00:00Z"),
    ],
)
def test_open_intervals(load, extent, searched):
    assert load([_item(i) for i in ITEMS], temporal_extent=extent) == ITEMS
    assert load.searches[0]["datetime"] == searched


def test_items_with_a_time_range_use_its_start(load):
    items = [_item(None, "2023-01-15T00:00:00Z"), _item(None, "2023-02-01T00:00:00Z")]
    found = load(items, temporal_extent=("2023-01-01", "2023-02-01"))
    assert found == ["2023-01-15T00:00:00Z"]


@pytest.mark.parametrize("end", ["2023-01-01", "2022-12-31"])
def test_empty_extent_raises_before_searching(load, end):
    with pytest.raises(TemporalExtentEmpty):
        load([_item(ITEMS[0])], temporal_extent=("2023-01-01", end))
    assert not load.searches


@pytest.mark.parametrize("items", [[], [_item("2023-02-01T00:00:00")]])
def test_no_data_available(load, items):
    with pytest.raises(NoDataAvailable):
        load(items, temporal_extent=("2023-01-01", "2023-02-01"))


def test_warns_when_the_item_limit_is_reached(load):
    items = [_item(i) for i in ITEMS]
    with pytest.warns(UserWarning, match="only the first 2 items"):
        assert len(load(items, max_items=2)) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(load(items, max_items=None)) == 3
        assert len(load(items)) == 3

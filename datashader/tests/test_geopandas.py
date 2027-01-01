# Testing GeoPandas and SpatialPandas

from importlib.util import find_spec

import datashader as ds
from datashader.tests.test_pandas import assert_eq_ndarray
import numpy as np
import pandas as pd
import pytest

try:
    import dask.dataframe as dd
except ImportError:
    dd = None


try:
    import dask_geopandas
except ImportError:
    dask_geopandas = None

try:
    import geodatasets
except ImportError:
    geodatasets = None

try:
    import geopandas
except ImportError:
    geopandas = None

try:
    # Import to register extension arrays
    import spatialpandas  # noqa (register EAs)
except ImportError:
    spatialpandas = None

_ = np.nan  # To reduce visual noise in test data
nybb_lines_sol = np.array([
    [0, 0, 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _],
    [0, _, 0, 0, 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _],
    [0, 0, _, _, 0, 0, _, _, _, _, _, 1, 1, 1, _, _, _, _, _, _],
    [_, 0, _, _, _, 0, 0, 0, 2, 2, 2, 2, 2, 2, 1, 1, _, _, _, _],
    [_, 0, 0, _, _, _, 0, 0, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, _],
    [_, 0, 0, _, _, _, 0, 2, 2, _, _, 2, 2, 2, 2, 2, 1, 1, 1, _],
    [_, 0, 0, 0, 0, 0, 0, 2, _, _, _, _, 2, 2, 2, 2, 1, 1, 1, _],
    [_, _, 0, 0, _, 0, 0, 2, 2, 2, _, _, _, 2, 2, 1, 1, _, 1, 1],
    [_, _, _, _, _, _, _, _, 3, 2, _, _, 2, 2, 2, _, _, _, 1, 1],
    [_, _, _, _, _, _, _, 3, 3, 3, 2, _, 2, 2, 2, _, _, _, _, 1],
    [_, _, _, _, _, _, _, _, 3, 3, 3, 2, 2, _, _, _, _, _, 1, 1],
    [_, _, _, _, _, _, _, _, 3, _, 3, 2, _, _, _, _, _, _, _, 1],
    [_, _, _, _, _, _, _, _, 3, 3, 3, 3, _, _, 1, _, _, 1, 1, 1],
    [_, _, _, _, _, _, _, _, _, 3, _, 3, 3, 4, 1, 1, 1, 1, 1, _],
    [_, _, _, _, _, _, _, _, _, 3, 3, 4, 4, 4, 4, 4, 4, 1, _, _],
    [_, _, _, _, _, _, _, _, _, _, 3, 4, _, 4, 4, 4, 4, _, _, _],
    [_, _, _, _, _, _, _, _, _, _, 3, 4, _, _, 4, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, 4, 4, _, _, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, 4, 4, _, _, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, _, 4, 4, 4, _, _, _, _, _],
])

# This data is for checking repeatability in our tests, not correctness.
# GeoPandas 1.1.0 updated the sampling of points in https://github.com/geopandas/geopandas/pull/3471
nybb_points_sol = np.array([
    [2,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [3,  4,  1,  4,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [0,  3,  6,  6,  1,  1,  0,  0,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0,  0,  0],
    [0,  4,  4,  6,  2,  2,  1,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
    [0,  1,  2,  3,  5,  4,  3,  3,  0,  2,  1,  1,  0,  3,  0,  0,  0,  3,  2,  0],
    [0,  0,  3,  2,  5,  2,  2,  0,  1,  2,  1,  5,  0,  1,  0,  0,  1,  0,  0,  0],
    [0,  0,  2,  1,  3,  7,  0,  0,  1,  5,  7,  6,  0,  0,  1,  0,  0,  0,  1,  0],
    [0,  0,  0,  0,  0,  0,  1,  0,  1,  6,  4,  6,  3,  3,  1,  2,  1,  2,  5,  2],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  5,  2,  3,  4,  2,  5,  5,  1,  2,  2,  0],
    [0,  0,  0,  0,  0,  0,  0,  1,  1,  2,  3,  2,  3,  2,  4,  0,  4,  0,  3,  2],
    [0,  0,  0,  0,  0,  0,  0,  0,  0, 11,  3,  2,  2,  4,  1,  4,  1,  2,  0,  4],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  4,  3,  1,  3,  1,  1,  2,  0,  4,  1],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  5, 10,  1,  0,  1,  1,  2,  1,  1,  3,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  1, 14,  7,  1,  1,  5,  2,  2,  3,  3,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  9,  7,  2,  0,  0,  1,  0,  0,  0,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  2,  7,  6,  5,  2,  2,  1,  0,  0,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  3,  1,  8, 12,  7,  1,  0,  0,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  5,  4,  8,  2,  7,  2,  4,  0,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  6,  5,  4,  4,  4,  2,  0,  0],
    [0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  3,  2,  3,  1,  0,  0,  0],
], dtype=np.uint32)


nybb_polygons_sol = np.array([
    [0, 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _],
    [0, 0, 0, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _],
    [_, 0, 0, 0, 0, _, _, _, _, _, _, 1, _, _, _, _, _, _, _, _],
    [_, _, 0, 0, 0, 0, _, 0, _, _, _, _, _, _, _, _, _, _, _, _],
    [_, _, 0, 0, 0, 0, 0, 0, _, 2, 2, 2, 2, 2, 2, 1, 1, _, _, _],
    [_, _, 0, 0, 0, 0, 0, _, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, _, _],
    [_, _, 0, 0, 0, 0, 0, _, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, _, _],
    [_, _, _, 0, _, _, _, _, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, _],
    [_, _, _, _, _, _, _, _, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, _],
    [_, _, _, _, _, _, _, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, _],
    [_, _, _, _, _, _, _, _, _, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, _],
    [_, _, _, _, _, _, _, _, _, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [_, _, _, _, _, _, _, _, _, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [_, _, _, _, _, _, _, _, _, _, 3, 3, 1, 4, _, 1, 1, 1, _, _],
    [_, _, _, _, _, _, _, _, _, _, 3, 3, 4, 4, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, 3, 4, 4, 4, 4, _, _, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, 3, 4, 4, 4, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, _, 4, 4, 4, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, 3, 4, 4, 4, 4, 4, 4, _, _],
    [_, _, _, _, _, _, _, _, _, _, _, _, 4, 4, 4, _, _, _, _, _],
])


def _nybb_data():
    if find_spec("pyogrio") or find_spec("fiona"):
        return geopandas.read_file(geodatasets.get_path("nybb"))
    else:
        pytest.skip("Neither pyogrio nor fiona is installed")


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("geom_type, explode, use_boundary",
    [
        ("multipolygon", False, False),
        ("polygon", True, False),
        ("multilinestring", False, True),
        ("linestring", True, True),
    ],
)
def test_lines_geopandas(geom_type, explode, use_boundary):
    df = _nybb_data()
    df["col"] = np.arange(len(df))  # Extra column for aggregation.
    geometry = "boundary" if use_boundary else "geometry"

    if explode:
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    if use_boundary:
        df["boundary"] = df.boundary
    unique_geom_type = df[geometry].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.line(source=df, geometry=geometry, agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_lines_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not dask_geopandas, reason="dask_geopandas not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize('npartitions', [1, 2, 5])
@pytest.mark.parametrize("geom_type, explode, use_boundary",
    [
        ("multipolygon", False, False),
        ("polygon", True, False),
        ("multilinestring", False, True),
        ("linestring", True, True),
    ],
)
def test_lines_dask_geopandas(geom_type, explode, use_boundary, npartitions):
    df = _nybb_data()
    df["col"] = np.arange(len(df))  # Extra column for aggregation.
    geometry = "boundary" if use_boundary else "geometry"

    if explode:
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    if use_boundary:
        df["boundary"] = df.boundary
    unique_geom_type = df[geometry].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = dd.from_pandas(df, npartitions=npartitions)
    assert df.npartitions == npartitions
    df.calculate_spatial_partitions()

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.line(source=df, geometry=geometry, agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_lines_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not spatialpandas, reason="spatialpandas not installed")
@pytest.mark.parametrize('npartitions', [1, 2, 5])
@pytest.mark.parametrize("geom_type, explode, use_boundary",
    [
        ("multipolygon", False, False),
        ("polygon", True, False),
        ("multilinestring", False, True),
        ("linestring", True, True),
    ],
)
def test_lines_spatialpandas(geom_type, explode, use_boundary, npartitions):
    df = _nybb_data()
    df["col"] = np.arange(len(df))  # Extra column for aggregation.
    geometry = "boundary" if use_boundary else "geometry"

    if explode:
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    if use_boundary:
        df["boundary"] = df.boundary
    unique_geom_type = df[geometry].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = spatialpandas.GeoDataFrame(df)
    if npartitions > 0:
        df = dd.from_pandas(df, npartitions=npartitions)
        assert df.npartitions == npartitions

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.line(source=df, geometry=geometry, agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_lines_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("geom_type", ["multipoint", "point"])
def test_points_geopandas(geom_type):
    df = _nybb_data()

    df["geometry"] = df["geometry"].sample_points(100, rng=93814)  # multipoint
    if geom_type == "point":
        df = df.explode(index_parts=False)  # Multipoint -> point.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.points(source=df, geometry="geometry", agg=ds.count())
    assert_eq_ndarray(agg.data, nybb_points_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not dask_geopandas, reason="dask_geopandas not installed")
@pytest.mark.parametrize('npartitions', [1, 2, 5])
@pytest.mark.parametrize("geom_type", ["multipoint", "point"])
def test_points_dask_geopandas(geom_type, npartitions):
    df = _nybb_data()

    df["geometry"] = df["geometry"].sample_points(100, rng=93814)  # multipoint
    if geom_type == "point":
        df = df.explode(index_parts=False)  # Multipoint -> point.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = dd.from_pandas(df, npartitions=npartitions)
    assert df.npartitions == npartitions
    df.calculate_spatial_partitions()

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.points(source=df, geometry="geometry", agg=ds.count())
    assert_eq_ndarray(agg.data, nybb_points_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not spatialpandas, reason="spatialpandas not installed")
@pytest.mark.parametrize('npartitions', [0, 1, 2, 5])
@pytest.mark.parametrize("geom_type", ["multipoint", "point"])
def test_points_spatialpandas(geom_type, npartitions):
    df = _nybb_data()

    df["geometry"] = df["geometry"].sample_points(100, rng=93814)  # multipoint
    if geom_type == "point":
        df = df.explode(index_parts=False)  # Multipoint -> point.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = spatialpandas.GeoDataFrame(df)
    if npartitions > 0:
        df = dd.from_pandas(df, npartitions=npartitions)
        assert df.npartitions == npartitions

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.points(source=df, geometry="geometry", agg=ds.count())
    assert_eq_ndarray(agg.data, nybb_points_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("geom_type", ["multipolygon", "polygon"])
def test_polygons_geopandas(geom_type):
    df = _nybb_data()
    df["col"] = np.arange(len(df))  # Extra column for aggregation.

    if geom_type == "polygon":
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.polygons(source=df, geometry="geometry", agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_polygons_sol)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not dask_geopandas, reason="dask_geopandas not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize('npartitions', [1, 2, 5])
@pytest.mark.parametrize("geom_type", ["multipolygon", "polygon"])
def test_polygons_dask_geopandas(geom_type, npartitions):
    df = _nybb_data()
    df["col"] = np.arange(len(df))

    if geom_type == "polygon":
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = dd.from_pandas(df, npartitions=npartitions)
    assert df.npartitions == npartitions
    df.calculate_spatial_partitions()

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.polygons(source=df, geometry="geometry", agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_polygons_sol)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
def test_polygons_touching_at_vertex():
    # Test for https://github.com/holoviz/datashader/issues/1494
    from shapely.geometry import MultiPolygon, Polygon

    polys = [
        MultiPolygon([Polygon([(-2.0, 0.0), (-1.0, -1.0), (0.0, 0.0), (-1.0, 1.0)])]),
        MultiPolygon([Polygon([(0.0, 0.0), (1.0, -1.0), (2.0, 0.0), (1.0, 1.0)])]),
    ]
    df = geopandas.GeoDataFrame(
        {"polygons": polys, "v": [1.0, 2.0]}, geometry="polygons",
    )
    canvas = ds.Canvas(
        plot_width=20, plot_height=10, x_range=(-2.0, 2.0), y_range=(-1.0, 1.0),
    )
    agg = canvas.polygons(df, geometry="polygons", agg=ds.mean("v")).values

    expected = np.array([
        [_, _, _, _, 1, 1, _, _, _, _, _, _, _, _, 2, 2, _, _, _, _],
        [_, _, _, 1, 1, 1, 1, _, _, _, _, _, _, 2, 2, 2, 2, _, _, _],
        [_, _, 1, 1, 1, 1, 1, 1, _, _, _, _, 2, 2, 2, 2, 2, 2, _, _],
        [_, 1, 1, 1, 1, 1, 1, 1, 1, _, _, 2, 2, 2, 2, 2, 2, 2, 2, _],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        [_, 1, 1, 1, 1, 1, 1, 1, 1, _, _, 2, 2, 2, 2, 2, 2, 2, 2, _],
        [_, _, 1, 1, 1, 1, 1, 1, _, _, _, _, 2, 2, 2, 2, 2, 2, _, _],
        [_, _, _, 1, 1, 1, 1, _, _, _, _, _, _, 2, 2, 2, 2, _, _, _],
        [_, _, _, _, 1, 1, _, _, _, _, _, _, _, _, 2, 2, _, _, _, _],
    ])
    assert_eq_ndarray(agg, expected)


@pytest.mark.skipif(not geodatasets, reason="geodatasets not installed")
@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.skipif(not spatialpandas, reason="spatialpandas not installed")
@pytest.mark.parametrize('npartitions', [0, 1, 2, 5])
@pytest.mark.parametrize("geom_type", ["multipolygon", "polygon"])
def test_polygons_spatialpandas(geom_type, npartitions):
    df = _nybb_data()
    df["col"] = np.arange(len(df))

    if geom_type == "polygon":
        df = df.explode(index_parts=False)  # Multipolygon -> polygon.
    unique_geom_type = df["geometry"].geom_type.unique()
    assert len(unique_geom_type) == 1 and unique_geom_type[0].lower() == geom_type

    df = spatialpandas.GeoDataFrame(df)
    if npartitions > 0:
        df = dd.from_pandas(df, npartitions=npartitions)
        assert df.npartitions == npartitions

    canvas = ds.Canvas(plot_height=20, plot_width=20)
    agg = canvas.polygons(source=df, geometry="geometry", agg=ds.max("col"))
    assert_eq_ndarray(agg.data, nybb_polygons_sol)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize(["start", "end"], ([(2, 5), (8, 5)], [(2, 2), (15, 8)]))
def test_geopandas_line_direction_invariance(start, end):
    import shapely

    gdf_fwd = geopandas.GeoDataFrame(geometry=[shapely.LineString([start, end])])
    gdf_rev = geopandas.GeoDataFrame(geometry=[shapely.LineString([end, start])])

    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(0, 10), y_range=(0, 10))
    img_fwd = cvs.line(gdf_fwd, geometry="geometry", agg=ds.count(), line_width=1)
    img_rev = cvs.line(gdf_rev, geometry="geometry", agg=ds.count(), line_width=1)

    assert_eq_ndarray(img_fwd.data, img_rev.data)


@pytest.mark.skipif(not spatialpandas, reason="spatialpandas not installed")
@pytest.mark.parametrize(["start", "end"], ([(2, 5), (8, 5)], [(2, 2), (15, 8)]))
def test_spatialpandas_line_direction_invariance(start, end):
    from spatialpandas.geometry import Line, LineArray

    line_fwd = Line([*start, *end])
    line_rev = Line([*end, *start])
    gdf_fwd = spatialpandas.GeoDataFrame({"geometry": LineArray([line_fwd])})
    gdf_rev = spatialpandas.GeoDataFrame({"geometry": LineArray([line_rev])})

    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(0, 10), y_range=(0, 10))
    img_fwd = cvs.line(gdf_fwd, geometry="geometry", agg=ds.count(), line_width=1)
    img_rev = cvs.line(gdf_rev, geometry="geometry", agg=ds.count(), line_width=1)

    assert_eq_ndarray(img_fwd.data, img_rev.data)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.skipif(not spatialpandas, reason="spatialpandas not installed")
@pytest.mark.parametrize(["start", "end"], ([(2, 5), (8, 5)], [(2, 2), (15, 8)]))
def test_spatialpandas_geopandas_line(start, end):
    import shapely
    from spatialpandas.geometry import Line, LineArray

    spd_df = spatialpandas.GeoDataFrame({"geometry": LineArray([Line([*start, *end])])})
    gpd_df = geopandas.GeoDataFrame(geometry=[shapely.LineString([end, start])])

    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(0, 10), y_range=(0, 10))
    img_spd = cvs.line(spd_df, geometry="geometry", agg=ds.count(), line_width=1)
    img_gpd = cvs.line(gpd_df, geometry="geometry", agg=ds.count(), line_width=1)

    assert_eq_ndarray(img_spd.data, img_gpd.data)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("glyph", ["line", "points", "polygons"])
@pytest.mark.parametrize("line_width", [0, 1])
@pytest.mark.parametrize("agg", [ds.count(), ds.max("col"), ds.count_cat("cat")])
def test_geopandas_empty_viewport(glyph, line_width, agg):
    import shapely

    if glyph == "points":
        geometry = [shapely.Point(0, 0), shapely.Point(10, 10)]
    elif glyph == "polygons":
        line = shapely.LineString([(0, 0), (10, 10)])
        geometry = [line.buffer(1)]
    else:
        line = shapely.LineString([(0, 0), (10, 10)])
        geometry = [line]

    df = geopandas.GeoDataFrame(geometry=geometry)
    df["col"] = np.arange(len(df))
    df["cat"] = pd.Categorical(["a", "b"][:len(df)])

    kwargs = {"line_width": line_width} if glyph == "line" else {}
    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(100, 110), y_range=(100, 110))
    out = getattr(cvs, glyph)(df, geometry="geometry", agg=agg, **kwargs)

    assert out.shape[:2] == (10, 10)
    assert np.all(np.isnan(out.data) | (out.data == 0))


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("glyph", ["line", "points", "polygons"])
def test_geopandas_empty_dataframe(glyph):
    import shapely

    df = geopandas.GeoDataFrame(geometry=shapely.from_wkt([]))

    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(0, 10), y_range=(0, 10))
    out = getattr(cvs, glyph)(df, geometry="geometry", agg=ds.count())

    assert out.shape == (10, 10)
    assert np.all(out.data == 0)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
@pytest.mark.parametrize("as_multipolygon", [False, True])
@pytest.mark.parametrize("shell_ccw", [True, False])
def test_geopandas_polygon_hole_same_winding(as_multipolygon, shell_ccw):
    # Regression test for https://github.com/holoviz/datashader/issues/1580
    from shapely.geometry import MultiPolygon, Polygon

    shell = [(1, 1), (9, 1), (9, 9), (1, 9)]  # CCW
    hole_cw = [(3, 3), (3, 7), (7, 7), (7, 3)]  # CW
    hole_ccw = [(3, 3), (7, 3), (7, 7), (3, 7)]  # CCW
    if not shell_ccw:
        shell = list(reversed(shell))
        hole_opposite, hole_same = hole_ccw, hole_cw
    else:
        hole_opposite, hole_same = hole_cw, hole_ccw

    geom_opp = Polygon(shell, [hole_opposite])
    geom_same = Polygon(shell, [hole_same])
    if as_multipolygon:
        geom_opp = MultiPolygon([geom_opp])
        geom_same = MultiPolygon([geom_same])

    cvs = ds.Canvas(plot_width=10, plot_height=10, x_range=(0, 10), y_range=(0, 10))
    agg_opp = cvs.polygons(
        geopandas.GeoDataFrame(geometry=[geom_opp]), geometry="geometry", agg=ds.count()
    )
    agg_same = cvs.polygons(
        geopandas.GeoDataFrame(geometry=[geom_same]), geometry="geometry", agg=ds.count()
    )

    assert agg_opp.values[5, 5] == 0
    assert agg_same.values[5, 5] == 0
    assert agg_same.values[2, 2] == 1
    assert_eq_ndarray(agg_same.values, agg_opp.values)


@pytest.mark.skipif(not geopandas, reason="geopandas not installed")
def test_geopandas_polygon_multiple_holes_mixed_winding_and_large_coords():
    from shapely.geometry import Polygon

    ox, oy = 1_000_000.0, 5_000_000.0
    shell = [(ox + 1, oy + 1), (ox + 19, oy + 1), (ox + 19, oy + 19), (ox + 1, oy + 19)]
    # One hole wound CW (opposite to shell) and one wound CCW (same as shell)
    hole1_cw = [(ox + 3, oy + 3), (ox + 3, oy + 8), (ox + 8, oy + 8), (ox + 8, oy + 3)]
    hole2_ccw = [(ox + 12, oy + 12), (ox + 17, oy + 12), (ox + 17, oy + 17), (ox + 12, oy + 17)]

    poly = Polygon(shell, [hole1_cw, hole2_ccw])
    gdf = geopandas.GeoDataFrame(geometry=[poly])
    cvs = ds.Canvas(
        plot_width=20, plot_height=20, x_range=(ox, ox + 20), y_range=(oy, oy + 20)
    )
    agg = cvs.polygons(gdf, geometry="geometry", agg=ds.count()).values

    assert agg[5, 5] == 0
    assert agg[14, 14] == 0
    assert agg[2, 2] == 1
    assert agg[10, 10] == 1


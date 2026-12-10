import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import datashader as ds


def all_subclasses(cls):
    items1 = {cls, *cls.__subclasses__()}
    items2 = {s for c in cls.__subclasses__() for s in all_subclasses(c)}
    return items1 | items2


def test_string_output():
    expected = {
        "any": "any('col')",
        "by": "by(column='col', reduction=count())",
        "count": "count()",
        "count_cat": "count_cat(column='col')",
        "first": "first('col')",
        "first_n": "first_n(column='col', n=1)",
        "last": "last('col')",
        "last_n": "last_n(column='col', n=1)",
        "m2": "m2('col')",
        "max": "max('col')",
        "max_n": "max_n(column='col', n=1)",
        "mean": "mean('col')",
        "min": "min('col')",
        "min_n": "min_n(column='col', n=1)",
        "mode": "mode('col')",
        "std": "std('col')",
        "sum": "sum('col')",
        "summary": "summary(a=1)",
        "var": "var('col')",
        "where": "where(selector=min('col'), lookup_column='col')",
    }

    count = 0
    for red in all_subclasses(ds.reductions.Reduction) | all_subclasses(ds.reductions.summary):
        red_name = red.__name__
        if red_name.startswith("_") or "Reduction" in red_name:
            continue
        elif red_name in ("by", "count_cat"):
            assert str(red("col")) == expected[red_name]
        elif red_name == "where":
            assert str(red(ds.min("col"), "col")) == expected[red_name]
        elif red_name == "summary":
            assert str(red(a=1)) == expected[red_name]
        else:
            assert str(red("col")) == expected[red_name]
        count += 1

    assert count == 20  # Update if more subclasses are added


def test_mode_raise_error():
    # Test for https://github.com/holoviz/datashader/issues/1435
    xr_ds = xr.Dataset(
        {"foo": (("x", "y"), np.arange(120).reshape(30, 4))},
        coords={"x": np.arange(30), "y": np.arange(4)},
    )
    xr_ds = xr_ds.drop_indexes(("x", "y"))
    xr_ds["x"], xr_ds["y"] = xr.broadcast(xr_ds.x, xr_ds.y)

    cvs = ds.Canvas(x_range=(0, 3), y_range=(0, 4))
    with pytest.raises(NotImplementedError):
        cvs.quadmesh(xr_ds, x="x", y="y", agg=ds.reductions.mode("foo"))


def _count_refcount_calls(agg):
    # The non-wrapper function in the kernel's LLVM IR is the compiled extend loop
    from datashader.compiler import compile_components
    from datashader.utils import dshape_from_pandas

    df = pd.DataFrame(dict(x=np.arange(5.), y=np.arange(5.), v=np.arange(5.),
                           c=pd.Categorical(list("ababa"))))
    glyph = ds.glyphs.Point("x", "y")
    create, info, append, _, _, aa2, aa2f, _ = compile_components(
        agg, dshape_from_pandas(df), glyph, antialias=False, cuda=False, partitioned=False)
    canvas = ds.Canvas(4, 4, x_range=(0, 4), y_range=(0, 4))
    extend = glyph._build_extend(canvas.x_axis.mapper, canvas.y_axis.mapper, info, append,
                                 aa2, aa2f)
    extend_cpu = [c.cell_contents for c in extend.__closure__
                  if type(c.cell_contents).__name__ == "CPUDispatcher"][0]
    bases = create((4, 4))
    extend_cpu(1.0, 0.0, 1.0, 0.0, 0.0, 4.0, 0.0, 4.0, df.x.values, df.y.values, 4, 4,
               *bases, *info(df, (4, 4)))
    ir = next(iter(extend_cpu.inspect_llvm().values()))
    functions = re.findall(r"(define [^\n]*\{.*?\n\})", ir, re.S)
    body = max((f for f in functions if "cpython" not in f.split("{")[0]
                and "cfunc" not in f.split("{")[0]), key=len)
    return body.count("NRT_incref") + body.count("NRT_decref")


@pytest.mark.parametrize("agg", [
    ds.max("v"),
    ds.max_n("v", 3),
    ds.min_n("v", 3),
    ds.first_n("v", 3),
    ds.last_n("v", 3),
    ds.where(ds.max("v")),
    ds.where(ds.max("v"), "x"),
    ds.where(ds.first("v"), "x"),
    ds.by("c", ds.max_n("v", 2)),
], ids=str)
def test_append_kernel_has_no_refcounts(agg):
    # A `return` inside a `for` loop or a non-inlined call inside a conditional in an
    # append function makes numba emit atomic refcount updates for every point
    assert _count_refcount_calls(agg) == 0

"""Pandas 3 conversion tests, centred on exact ``Categorical`` round-trips.

Pandas has one categorical concept (0-based codes, unique non-null categories,
-1 for missing); riptable has string/numeric/dictionary/multi-key modes, a
base index, a filtered bin distinct from an invalid category, and codes that
need not be positions.  The tests below pin down what survives
riptable -> pandas -> riptable, what the pandas side looks like, and what is
rejected instead of silently corrupted.
"""

import enum
import io
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

import riptable as rt
from riptable.rt_enum import CategoryMode
from riptable.Utils.pandas_utils import fastarray_to_pandas_series, pandas_series_to_riptable


def _assert_array_identical(actual, expected):
    """Same class, dtype and bytes (so NaN payloads and -0.0 count too)."""
    assert type(actual) is type(expected), f"{type(actual)} is not {type(expected)}"
    assert actual.dtype == expected.dtype
    assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes(), f"{actual!r} != {expected!r}"
    if isinstance(expected, rt.DateTimeNano):
        assert actual._timezone._from_tz == expected._timezone._from_tz
        assert actual._timezone._to_tz == expected._timezone._to_tz
    if isinstance(expected, rt.Categorical):
        assert_categorical_identical(actual, expected)


def assert_categorical_identical(actual, expected):
    assert isinstance(actual, rt.Categorical)
    assert actual.category_mode == expected.category_mode
    assert actual.base_index == expected.base_index
    assert actual.dtype == expected.dtype
    assert_array_equal(np.asarray(actual._fa), np.asarray(expected._fa))
    assert actual.ordered == expected.ordered
    assert actual._sorted == expected._sorted
    assert actual.sort_gb == expected.sort_gb
    assert actual.invalid_category == expected.invalid_category
    assert type(actual.invalid_category) is type(expected.invalid_category)
    assert actual.filtered_name == expected.filtered_name
    assert actual._locked == expected._locked
    assert actual._auto_add_categories == expected._auto_add_categories
    if expected.isenum:
        # Order matters, and so do aliases: an IntEnum may have two names for
        # one code, which only str2int remembers.
        assert list(actual.category_mapping.items()) == list(expected.category_mapping.items())
        assert list(actual.grouping._enum._str_to_int_dict.items()) == list(
            expected.grouping._enum._str_to_int_dict.items()
        )
    elif expected.ismultikey:
        assert list(actual.category_dict) == list(expected.category_dict)
        for key, arr in expected.category_dict.items():
            _assert_array_identical(actual.category_dict[key], arr)
    else:
        _assert_array_identical(actual.category_array, expected.category_array)


def _roundtrip(cat, **to_pandas_kwargs):
    ds = rt.Dataset({"x": cat})
    df = ds.to_pandas(**to_pandas_kwargs)
    return df, rt.Dataset.from_pandas(df)["x"]


class LogLevel(enum.IntEnum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40
    FATAL = 40  # alias for ERROR


def _locked_categorical():
    cat = rt.Categorical(rt.FastArray([0, 1, 2, 0], dtype=np.int32), ["a", "b"])
    cat.filtered_set_name("MISSING")
    cat.lock()
    return cat


def _auto_add_categorical():
    cat = rt.Categorical(["a", "b", "a"])
    cat.auto_add_on()
    return cat


def _added_category():
    # category_add() leaves the Grouping uniques stale; category_array is
    # authoritative and the rebuilt categorical is consistent again.
    cat = rt.Categorical(["a", "b", "a"])
    cat.category_add("z")
    return cat


CATEGORICALS = {
    "string": lambda: rt.Categorical(["b", "a", "b", "c"]),
    "string_unordered": lambda: rt.Categorical(["b", "a", "b", "c"], ordered=False),
    "string_base0": lambda: rt.Categorical(["b", "a", "b", "c"], base_index=0),
    "string_filtered_unused": lambda: rt.Categorical(
        rt.FastArray([0, 1, 3, 0, 1], dtype=np.int16), rt.FastArray([b"a", b"unused", b"c"], dtype="S10")
    ),
    "string_unicode": lambda: rt.Categorical(["Namé", "b", "Namé"], unicode=True),
    "string_empty_category": lambda: rt.Categorical(["", "a", ""]),
    "string_invalid_category": lambda: rt.Categorical(["b", "a", "c", "b"], invalid="b"),
    "string_sort_gb": lambda: rt.Categorical(["b", "a", "c"], ordered=False, sort_gb=True),
    "string_locked": _locked_categorical,
    "string_auto_add": _auto_add_categorical,
    "string_added_category": _added_category,
    "empty": lambda: rt.Categorical(rt.FastArray([], dtype=np.int8), ["a", "b"]),
    "all_filtered": lambda: rt.Categorical(rt.FastArray([0, 0], dtype=np.int8), ["a", "b"]),
    "numeric_int": lambda: rt.Categorical(rt.FastArray([10, 20, 10, 30], dtype=np.int32)),
    "numeric_float": lambda: rt.Categorical(rt.FastArray([1.5, 2.5, 1.5], dtype=np.float32)),
    "numeric_filtered": lambda: rt.Categorical(rt.FastArray([1, 0, 2], dtype=np.int64), rt.FastArray([100, 200, 300])),
    "numeric_bool": lambda: rt.Categorical(rt.FastArray([True, False, True])),
    "numeric_sentinel_category": lambda: rt.Categorical(rt.FastArray([1, -2147483648, 2], dtype=np.int32)),
    "numeric_invalid_category": lambda: rt.Categorical(rt.FastArray([1, 2, 3, 2]), invalid=2),
    "datetime": lambda: rt.Categorical(
        rt.DateTimeNano(["20190101 12:00", "20190102 00:00", "20190101 12:00"], from_tz="NYC", to_tz="DUBLIN")
    ),
    "timespan": lambda: rt.Categorical(rt.TimeSpan([1000000000, 2000000000, 1000000000])),
    "date": lambda: rt.Categorical(rt.Date(["20190101", "20190102", "20190101"])),
    "datespan": lambda: rt.Categorical(rt.DateSpan([1, 2, 1])),
    # Sparse codes, an unused mapping, and two distinct unmapped codes.
    "dictionary": lambda: rt.Categorical(
        [0, 2, 32, 999, 2, 7], categories={0: "USA", 2: "IRL", 4: "GBR", 8: "AUS", 32: "JPN"}
    ),
    "dictionary_negative": lambda: rt.Categorical(
        rt.FastArray([-3, 5, 7, -3, 0], dtype=np.int16), {-3: "one", 2: "two", 5: "three", 7: "four"}
    ),
    "dictionary_big_codes": lambda: rt.Categorical(rt.FastArray([10, 2**40, 10]), {10: "a", 2**40: "big"}),
    "dictionary_uint_codes": lambda: rt.Categorical(
        rt.FastArray([10, 4000000000], dtype=np.uint32), {10: "a", 20: "b"}
    ),
    "dictionary_unicode_labels": lambda: rt.Categorical([10, 20, 10], {10: "Namé", 20: "b"}),
    "dictionary_invalid": lambda: rt.Categorical([10, 999, 20], {10: "a", 20: "b"}, invalid="a"),
    # A real label that looks exactly like the display of unmapped code 999.
    "dictionary_unmapped_label_collision": lambda: rt.Categorical([10, 999, 20], {10: "!<999>", 20: "b"}),
    "intenum": lambda: rt.Categorical([10, 40, 10, 0, 30], LogLevel),
    "multikey": lambda: rt.Categorical(
        [rt.FastArray(["a", "b", "a", "b"]), rt.FastArray([1, 1, 2, 1], dtype=np.int32)]
    ),
    "multikey_named": lambda: rt.Categorical(
        {
            "sym": rt.FastArray(["AAPL", "MSFT", "AAPL"]),
            "qty": rt.FastArray([1, 1, 2]),
            "px": rt.FastArray([1.5, 2.5, 1.5], dtype=np.float32),
        }
    ),
    "multikey_filtered": lambda: rt.Categorical(
        [rt.FastArray(["a", "b", "a", "c"]), rt.FastArray([1, 1, 2, 3])],
        filter=rt.FastArray([True, False, True, True]),
    ),
    "multikey_base0": lambda: rt.Categorical([rt.FastArray(["a", "b", "a"]), rt.FastArray([1, 1, 2])], base_index=0),
    "multikey_ordered": lambda: rt.Categorical([rt.FastArray(["b", "a", "b"]), rt.FastArray([2, 1, 1])], ordered=True),
    # Joining the keys with "_" (the old conversion) makes these two collide.
    "multikey_separator_collision": lambda: rt.Categorical(
        [rt.FastArray(["a_1", "a", "a_1"]), rt.FastArray(["2", "1_2", "2"])]
    ),
    "multikey_datetime_and_nan": lambda: rt.Categorical(
        [
            rt.DateTimeNano(["20190101 00:00", "20190102 00:00", "20190101 00:00"], from_tz="NYC"),
            rt.FastArray([np.nan, 1.0, np.nan]),
        ]
    ),
    "multikey_nested_categorical": lambda: rt.Categorical(
        [rt.Categorical(["a", "b", "a", "b"]), rt.FastArray([1, 1, 2, 1])]
    ),
    "multikey_bool": lambda: rt.Categorical([rt.FastArray(["a", "b"]), rt.FastArray([True, False])]),
}


@pytest.mark.parametrize("name", sorted(CATEGORICALS))
def test_categorical_roundtrip_is_exact(name):
    cat = CATEGORICALS[name]()
    df, back = _roundtrip(cat)
    assert isinstance(df["x"].dtype, pd.CategoricalDtype)
    assert_categorical_identical(back, cat)


@pytest.mark.parametrize("name", sorted(CATEGORICALS))
def test_categorical_roundtrip_bytes_categories(name):
    cat = CATEGORICALS[name]()
    _df, back = _roundtrip(cat, unicode=False)
    assert_categorical_identical(back, cat)


def test_all_modes_are_covered():
    modes = {make().category_mode for make in CATEGORICALS.values()}
    # Default and IntEnum cannot be constructed: IntEnum mappings are stored
    # as Dictionary (see Categories.__init__), and nothing sets Default.
    assert modes == {
        CategoryMode.StringArray,
        CategoryMode.NumericArray,
        CategoryMode.Dictionary,
        CategoryMode.MultiKey,
    }


def test_pandas_side_is_native():
    cat = CATEGORICALS["dictionary"]()
    df = rt.Dataset({"x": cat}).to_pandas()
    # Labels, not codes -- plus one category per unmapped code, displayed the
    # way riptable displays it, so 999 and 7 do not collapse into one NA.
    assert list(df["x"].cat.categories) == ["USA", "IRL", "GBR", "AUS", "JPN", "!<7>", "!<999>"]
    assert list(df["x"].astype(object)) == ["USA", "IRL", "JPN", "!<999>", "IRL", "!<7>"]

    df = rt.Dataset({"x": CATEGORICALS["multikey_named"]()}).to_pandas()
    assert list(df["x"].cat.categories) == [
        ("AAPL", 1, np.float32(1.5)),
        ("MSFT", 1, np.float32(2.5)),
        ("AAPL", 2, np.float32(1.5)),
    ]

    df = rt.Dataset({"x": CATEGORICALS["string_filtered_unused"]()}).to_pandas()
    assert list(df["x"].cat.categories) == ["a", "unused", "c"]
    assert list(df["x"].isna()) == [True, False, False, True, False]

    # An invalid category is a real category, not a missing value.
    df = rt.Dataset({"x": CATEGORICALS["string_invalid_category"]()}).to_pandas()
    assert not df["x"].isna().any()

    df = rt.Dataset({"x": CATEGORICALS["datetime"]()}).to_pandas()
    assert str(df["x"].cat.categories.dtype) == "datetime64[ns, Europe/Dublin]"

    # riptable's `ordered` means "categories are sorted", pandas' means
    # "categories are an ordinal ranking"; do not conflate them.
    assert rt.Categorical(["a", "b"]).ordered
    assert not rt.Dataset({"x": rt.Categorical(["a", "b"])}).to_pandas()["x"].cat.ordered


def test_metadata_is_json_serialisable_and_holds_no_rows():
    # Bytes or ndarrays in attrs break DataFrame.merge/join (pandas compares
    # attrs) and are dropped by parquet; JSON-safe attrs survive both.
    ds = rt.Dataset({"d": CATEGORICALS["dictionary"](), "n": rt.arange(6)})
    df = ds.to_pandas()
    json.dumps(df.attrs)
    assert df.merge(df, on="n").shape[0] == len(ds)


def _mixed_dataset():
    return rt.Dataset(
        {
            "d": rt.Categorical([0, 2, 32, 999, 2, 7], categories={0: "USA", 2: "IRL", 4: "GBR", 32: "JPN"}),
            "m": rt.Categorical([rt.FastArray(["a", "b", "a", "b", "c", "a"]), rt.FastArray([1, 1, 2, 1, 3, 1])]),
            "s": rt.Categorical(rt.FastArray([1, 0, 2, 1, 2, 0]), ["a", "b", "unused"]),
            "n": rt.FastArray([5, 3, 9, 1, 7, 2]),
        }
    )


def test_roundtrip_after_pandas_row_operations():
    """Metadata describes the schema, never the rows, so edits in pandas win."""
    ds = _mixed_dataset()
    df = ds.to_pandas()

    for name, changed, rows in [
        ("copy", df.copy(), list(range(6))),
        ("filter", df[df["n"] > 3], [0, 2, 4]),
        ("sort", df.sort_values("n", ascending=False), [2, 4, 0, 1, 5, 3]),
        ("slice", df.iloc[2:5], [2, 3, 4]),
        ("concat", pd.concat([df, df.iloc[:2]], ignore_index=True), [0, 1, 2, 3, 4, 5, 0, 1]),
        ("pickle", pickle.loads(pickle.dumps(df)), list(range(6))),
        ("assign", df.assign(extra=1), list(range(6))),
    ]:
        back = rt.Dataset.from_pandas(changed)
        for key in ("d", "m", "s"):
            assert back[key].category_mode == ds[key].category_mode, (name, key)
            assert_array_equal(np.asarray(back[key]._fa), np.asarray(ds[key]._fa)[rows], err_msg=f"{name} {key}")
            # Unused categories/mappings are not dropped by row operations.
            if ds[key].isenum:
                assert back[key].category_mapping == ds[key].category_mapping
            elif ds[key].ismultikey:
                assert list(back[key].category_dict) == list(ds[key].category_dict)
            else:
                assert_array_equal(back[key].category_array, ds[key].category_array)
        assert_array_equal(np.asarray(back["n"]), np.asarray(ds["n"])[rows])


def test_roundtrip_after_rename_and_column_subset():
    ds = _mixed_dataset()
    df = ds.to_pandas().rename(columns={"d": "country"})[["country", "m"]]
    back = rt.Dataset.from_pandas(df)
    assert_categorical_identical(back["country"], ds["d"])
    assert_categorical_identical(back["m"], ds["m"])


def test_roundtrip_after_category_reorder_and_remove_unused():
    ds = _mixed_dataset()
    df = ds.to_pandas()
    df["s"] = df["s"].cat.remove_unused_categories()
    df["d"] = df["d"].cat.reorder_categories(list(reversed(df["d"].cat.categories)))
    back = rt.Dataset.from_pandas(df)

    # Removed in pandas, so removed in riptable -- rows still mean the same.
    assert_array_equal(back["s"].category_array, np.array([b"a", b"b"]))
    assert_array_equal(np.asarray(back["s"]._fa), np.asarray(ds["s"]._fa))
    assert back["d"].category_mode == CategoryMode.Dictionary
    assert_array_equal(np.asarray(back["d"]._fa), np.asarray(ds["d"]._fa))
    assert back["d"].category_mapping == ds["d"].category_mapping
    assert list(back["d"].category_mapping) == list(reversed(ds["d"].category_mapping))


def test_stale_metadata_is_ignored_not_trusted():
    ds = _mixed_dataset()
    df = ds.to_pandas()
    # Same column name, unrelated categories: the schema no longer describes it.
    df["d"] = pd.Categorical(["p", "q", "p", "q", "p", "q"])
    with pytest.warns(UserWarning, match="riptable metadata"):
        back = rt.Dataset.from_pandas(df)
    assert back["d"].category_mode == CategoryMode.StringArray
    assert_array_equal(back["d"].category_array, np.array([b"p", b"q"]))

    # A category riptable never had cannot be given a dictionary code.
    df = ds.to_pandas()
    df["d"] = df["d"].cat.add_categories(["FRA"])
    with pytest.warns(UserWarning, match="riptable metadata"):
        back = rt.Dataset.from_pandas(df)
    assert back["d"].category_mode == CategoryMode.StringArray
    assert b"FRA" in back["d"].category_array


def test_without_metadata_pandas_categorical_still_converts():
    ds = _mixed_dataset()
    df = ds.to_pandas()
    del df.attrs["riptable"]
    back = rt.Dataset.from_pandas(df)
    # Labels survive; sparse codes and the base index are exactly what attrs add.
    assert_array_equal(back["d"].category_array, np.array([b"USA", b"IRL", b"GBR", b"JPN", b"!<7>", b"!<999>"]))
    # Tuple categories are self-describing, so multi-key comes back regardless.
    assert back["m"].category_mode == CategoryMode.MultiKey
    assert_array_equal(np.asarray(back["m"]._fa), np.asarray(ds["m"]._fa))


def test_series_and_dataset_entry_points():
    cat = CATEGORICALS["dictionary"]()
    series = fastarray_to_pandas_series(cat)
    assert_categorical_identical(pandas_series_to_riptable(series), cat)
    sliced = pandas_series_to_riptable(series.iloc[:3])
    assert_array_equal(np.asarray(sliced._fa), np.asarray(cat._fa)[:3])
    assert sliced.category_mapping == cat.category_mapping
    assert_categorical_identical(rt.Categorical(series), cat)

    ds = _mixed_dataset()
    df = ds.to_pandas()
    assert_categorical_identical(rt.Dataset(df)["d"], ds["d"])
    assert_categorical_identical(rt.Dataset({"d": df["d"]})["d"], ds["d"])
    out = rt.Dataset({"n": rt.arange(6)})
    out["d"] = df["d"]
    assert_categorical_identical(out["d"], ds["d"])
    out["m"] = df["m"]
    assert_categorical_identical(out["m"], ds["m"])


def test_unrepresentable_categories_raise():
    # Pandas categories must be unique and non-null.  Inventing placeholder
    # labels would make the DataFrame lie, so these are errors.
    with pytest.raises(ValueError, match="Duplicate"):
        rt.Dataset({"x": rt.Categorical(rt.FastArray([1, 2, 3]), ["a", "a", "b"])}).to_pandas()
    with pytest.raises(ValueError, match="null"):
        rt.Dataset({"x": rt.Categorical(rt.FastArray([1.5, np.nan, 1.5]))}).to_pandas()
    with pytest.raises(ValueError, match="Duplicate"):
        rt.Dataset({"x": rt.Categorical(rt.FastArray([1, 2, 3]), rt.FastArray([-0.0, 0.0, 1.0]))}).to_pandas()

    cat = rt.Categorical(rt.FastArray([1, 2, 1], dtype=np.int32), ["a", "b"])
    cat._fa[1] = 9  # only reachable by mutating the code array directly
    with pytest.raises(ValueError, match="out of range"):
        rt.Dataset({"x": cat}).to_pandas()


def test_pandas_categorical_to_riptable():
    # Pandas 3 defaults to the str dtype, whose .values is not an ndarray.
    cat = rt.Categorical(pd.Categorical.from_codes([0, 1, -1, 0], categories=["b", "a", "c"]))
    assert_array_equal(cat.category_array, np.array([b"b", b"a", b"c"]))
    assert_array_equal(np.asarray(cat._fa), np.array([1, 2, 0, 1]))
    assert cat.base_index == 1
    assert rt.Categorical(pd.Categorical(["a", "b"]), unicode=True).category_array.dtype.char == "U"
    assert rt.Categorical(pd.Categorical(["a", "b"]), unicode=False).category_array.dtype.char == "S"
    assert rt.Categorical(pd.Categorical(["Namé", "b"])).category_array.dtype.char == "U"
    assert rt.Categorical(pd.Categorical(["a", "b"]), dtype=np.int64).dtype == np.int64

    df = pd.DataFrame(
        {
            "dt": pd.Categorical(pd.date_range("20190101", periods=3, tz="US/Eastern")),
            "td": pd.Categorical(pd.to_timedelta(["1h", "2h", "1h"])),
            "i": pd.Categorical(pd.array([10, 20, 10], dtype="Int64")),
            "t": pd.Categorical.from_codes([0, 1, 0], categories=[("a", 1), ("b", 2)]),
        }
    )
    ds = rt.Dataset.from_pandas(df)
    assert isinstance(ds["dt"].category_array, rt.DateTimeNano)
    assert ds["dt"].category_array._timezone._to_tz == "America/New_York"
    assert_array_equal(
        np.asarray(ds["dt"].category_array), pd.date_range("20190101", periods=3, tz="US/Eastern").as_unit("ns").asi8
    )
    assert isinstance(ds["td"].category_array, rt.TimeSpan)
    assert_array_equal(np.asarray(ds["td"].category_array), np.array([3600e9, 7200e9]))
    assert_array_equal(ds["i"].category_array, np.array([10, 20]))
    assert ds["t"].category_mode == CategoryMode.MultiKey

    cut = rt.Categorical(pd.cut([0.1, 3.1, 6.1, 9.1], [0, 3, 6, 7]))
    assert_array_equal(np.asarray(cut._fa), np.array([1, 2, 3, 0]))

    # An ordinal ranking that is not the sorted order has no riptable counterpart.
    with pytest.warns(UserWarning, match="ordered"):
        rt.Dataset.from_pandas(
            pd.DataFrame({"x": pd.Categorical.from_codes([0, 1], categories=["b", "a"], ordered=True)})
        )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_pandas_datetime_resolution(unit):
    # Pandas 3 no longer forces ns; date_range defaults to us.
    stamps = pd.date_range("20190101", periods=3, tz="US/Eastern").as_unit(unit)
    ds = rt.Dataset.from_pandas(pd.DataFrame({"d": stamps, "t": pd.to_timedelta(["1h", None, "3h"]).as_unit(unit)}))
    assert_array_equal(np.asarray(ds["d"]), stamps.as_unit("ns").asi8)
    assert ds["d"]._timezone._to_tz == "America/New_York"
    assert np.asarray(ds["t"])[0] == 3600e9
    assert np.isnan(np.asarray(ds["t"])[1])


def test_pandas_datetime_out_of_nanosecond_range():
    with pytest.raises((ValueError, OverflowError)):
        rt.Dataset.from_pandas(pd.DataFrame({"d": pd.to_datetime(["1500-01-01", "2500-01-01"])}))


def test_pandas_3_dtypes():
    df = pd.DataFrame(
        {
            "s": pd.Series(["a", "b", None]),
            "s_na": pd.Series(["a", "b", None], dtype="string"),
            "u": pd.Series(["Namé", "b", None]),
            "by": pd.Series(np.array([b"a", b"b", None], dtype=object)),
            "i": pd.Series(pd.array([1, None, 3], dtype="Int64")),
            "f": pd.Series(pd.array([1.5, None, 2.5], dtype="Float32")),
            "b": pd.Series(pd.array([True, False, True], dtype="boolean")),
        }
    )
    assert str(df["s"].dtype) == "str"
    ds = rt.Dataset.from_pandas(df)
    # Missing strings are riptable's invalid "", not the literals "nan"/"<NA>".
    assert_array_equal(ds["s"], np.array([b"a", b"b", b""]))
    assert_array_equal(ds["s_na"], np.array([b"a", b"b", b""]))
    assert_array_equal(ds["u"], np.array(["Namé", "b", ""]))
    assert_array_equal(ds["by"], np.array([b"a", b"b", b""]))
    assert ds["i"].dtype == np.int64 and ds["i"].isnan()[1]
    assert ds["f"].dtype == np.float32 and np.isnan(ds["f"][1])
    assert ds["b"].dtype == np.bool_

    with pytest.raises(ValueError, match="boolean"):
        rt.Dataset.from_pandas(pd.DataFrame({"b": pd.array([True, None], dtype="boolean")}))


def test_parquet_roundtrip_keeps_dictionary_categorical():
    pytest.importorskip("pyarrow")
    ds = rt.Dataset({"d": CATEGORICALS["dictionary"](), "n": rt.arange(6)})
    buf = io.BytesIO()
    ds.to_pandas().to_parquet(buf)
    buf.seek(0)
    assert_categorical_identical(rt.Dataset.from_pandas(pd.read_parquet(buf))["d"], ds["d"])


def test_missing_introduced_in_pandas():
    # Base 0 has no filtered bin, and a dictionary's unmapped codes are real
    # categories, so a pandas NA needs somewhere to go in both cases.
    df = rt.Dataset({"x": rt.Categorical(["a", "b", "a"], base_index=0)}).to_pandas()
    df["x"] = pd.Categorical.from_codes([0, -1, 0], categories=df["x"].cat.categories)
    with pytest.warns(UserWarning, match="base index 1"):
        back = rt.Dataset.from_pandas(df)["x"]
    assert back.base_index == 1
    assert_array_equal(np.asarray(back._fa), np.array([1, 0, 1]))

    df = rt.Dataset({"x": rt.Categorical([10, 20, 10], {10: "a", 20: "b"})}).to_pandas()
    df["x"] = pd.Categorical.from_codes([0, -1, 0], categories=df["x"].cat.categories)
    back = rt.Dataset.from_pandas(df)["x"]
    assert back.category_mapping == {10: "a", 20: "b"}
    assert_array_equal(np.asarray(back._fa), np.array([10, np.iinfo(np.int64).min, 10]))


def test_categories_removed_entirely_in_pandas():
    df = rt.Dataset({"x": rt.Categorical(rt.FastArray([0, 0], dtype=np.int8), ["a", "b"])}).to_pandas()
    df["x"] = df["x"].cat.remove_unused_categories()
    back = rt.Dataset.from_pandas(df)["x"]
    assert back.category_mode == CategoryMode.StringArray
    assert len(back.category_array) == 0
    assert_array_equal(np.asarray(back._fa), np.array([0, 0]))

    df = rt.Dataset({"x": rt.Categorical([999, 7], {10: "a"})}).to_pandas()
    df["x"] = df["x"].cat.remove_unused_categories()
    back = rt.Dataset.from_pandas(df)["x"]
    assert_array_equal(np.asarray(back._fa), np.array([999, 7]))


def test_roundtripped_categoricals_still_group():
    ds = _mixed_dataset()
    back = rt.Dataset.from_pandas(ds.to_pandas())
    for key in ("d", "m", "s"):
        assert_array_equal(back[key].count().Count, ds[key].count().Count)
    assert_array_equal(back.groupby("d").sum(back["n"])["n"], ds.groupby("d").sum(ds["n"])["n"])


def test_uint64_dictionary_and_non_utf8_bytes():
    cat = rt.Categorical(rt.FastArray([10, 2**63 + 5], dtype=np.uint64), {10: "a", 20: "b"})
    _df, back = _roundtrip(cat)
    assert_categorical_identical(back, cat)

    cat = rt.Categorical(rt.FastArray([1, 2, 1]), rt.FastArray([b"\xff", b"a"], dtype="S1"))
    df, back = _roundtrip(cat)
    assert list(df["x"].cat.categories) == [b"\xff", b"a"]  # not decodable, so not decoded
    assert_categorical_identical(back, cat)


def test_malformed_metadata_is_ignored():
    df = rt.Dataset({"x": rt.Categorical([10, 20], {10: "a", 20: "b"})}).to_pandas()
    for attrs in (
        {"riptable": "nonsense"},
        {"riptable": {"version": 99, "categoricals": []}},
        {"riptable": {"version": 1, "categoricals": [{"column": "x", "mode": 3}]}},
        {"riptable": {"version": 1, "categoricals": "x"}},
    ):
        changed = df.copy()
        changed.attrs = attrs
        back = rt.Dataset.from_pandas(changed)["x"]
        assert back.category_mode == CategoryMode.StringArray
        assert_array_equal(back.category_array, np.array([b"a", b"b"]))

import json
import warnings
from enum import IntEnum

import numpy as np
import pandas as pd
import pytest

import riptable as rt
from riptable import Categorical, Dataset, FastArray
from riptable.rt_enum import CategoryMode
from riptable.Utils.pandas_utils import (
    dataset_as_pandas_df,
    dataset_from_pandas_df,
    fastarray_to_pandas_series,
    pandas_series_to_riptable,
)


def test_dataset_from_pandas_df_warn():
    df = pd.DataFrame({"a": [1, 2, 3]})
    with pytest.warns(FutureWarning):
        dataset_from_pandas_df(df)


def test_dataset_as_pandas_df_warn():
    ds = Dataset({"a": [1, 2, 3]})
    with pytest.warns(FutureWarning):
        dataset_as_pandas_df(ds)


# ------------------------------------------------------------------------------------------
# Categorical round trips
# ------------------------------------------------------------------------------------------
class Likert(IntEnum):
    Bad = -3
    Ok = 0
    Good = 5


def _dtn():
    return rt.DateTimeNano(["20200101", "20200102", "20200101", "20200103", "20200102"], from_tz="NYC", to_tz="NYC")


# All categoricals have 5 rows so they can share a Dataset.
CATEGORICALS = {
    "string": lambda: Categorical(["a", "b", "a", "c", "b"]),
    "string_filtered": lambda: Categorical([0, 1, 2, 1, 3], categories=["x", "y", "z"]),
    "string_base0": lambda: Categorical([0, 1, 2, 1, 0], categories=["x", "y", "z"], base_index=0),
    "string_unused_categories": lambda: Categorical([1, 1, 2, 1, 1], categories=["x", "y", "z", "w"]),
    "unicode": lambda: Categorical(["α", "β", "α", "β", "α"]),
    "unordered": lambda: Categorical(["c", "a", "b", "c", "a"], ordered=False),
    "sort_gb": lambda: Categorical(["c", "a", "b", "c", "a"], sort_gb=True),
    "invalid_category": lambda: Categorical(["a", "b", "Inv", "a", "b"], invalid="Inv"),
    "int16_codes": lambda: Categorical(FastArray([1, 2, 1, 2, 1], dtype=np.int16), categories=["p", "q"]),
    "numeric": lambda: Categorical([10, 20, 10, 30, 10]),
    "numeric_float32": lambda: Categorical(FastArray([1.5, 2.5, 1.5, 1.5, 2.5], dtype=np.float32)),
    "numeric_uint8": lambda: Categorical(FastArray([3, 4, 3, 3, 4], dtype=np.uint8)),
    "datetime": lambda: Categorical(_dtn()),
    "timespan": lambda: Categorical(rt.TimeSpan([1e9, 2e9, 1e9, 3e9, 1e9])),
    "dictionary": lambda: Categorical([10, 20, 10, 0, 50], {10: "DEBUG", 20: "INFO", 50: "CRIT", 70: "UNUSED"}),
    "dictionary_int8": lambda: Categorical(FastArray([1, 2, 1, 2, 1], dtype=np.int8), {1: "one", 2: "two"}),
    "intenum": lambda: Categorical([-3, 0, 5, 0, 7], Likert),
    "multikey": lambda: Categorical([FastArray([1, 2, 1, 3, 2], dtype=np.int32), FastArray(["a", "b", "a", "c", "b"])]),
    "multikey_filtered": lambda: Categorical(
        [FastArray([1, 2, 1, 3, 2]), FastArray(["a", "b", "a", "c", "b"])],
        filter=FastArray([True, True, False, True, True]),
    ),
    "multikey_datetime": lambda: Categorical([_dtn(), FastArray(["a", "b", "a", "c", "b"])]),
    "wide_bytes": lambda: Categorical(FastArray(["1", "22", "1", "333", "22"], dtype="S8")),
    "utf8_bytes": lambda: Categorical(FastArray(["é".encode(), b"x", "é".encode(), b"y", b"x"])),
    "latin1_bytes": lambda: Categorical(FastArray([b"caf\xe9", b"x", b"caf\xe9", b"y", b"x"])),
    "nan_category": lambda: Categorical([1.0, np.nan, 2.0, 1.0, np.nan]),
    "nan_category_base0": lambda: Categorical([0, 1, 2, 1, 0], categories=[1.5, np.nan, 2.5], base_index=0),
    "bool": lambda: Categorical(FastArray([True, False, True, True, False])),
    "custom_key_names": lambda: Categorical(
        {"sym": FastArray(["a", "b", "a", "c", "b"]), "n": FastArray([1, 2, 1, 3, 2])}
    ),
}


def _nan_safe(values: list) -> list:
    """Replace NaN (which never compares equal) with a marker so lists can be compared with ==."""
    return ["<NaN>" if isinstance(x, float) and np.isnan(x) else x for x in values]


def _cat_state(c: Categorical) -> dict:
    """Everything that identifies a riptable Categorical."""
    state = {
        "mode": CategoryMode(c.category_mode),
        "base_index": c.base_index,
        "ordered": c.ordered,
        "sort_gb": c._sort_gb,
        "invalid_category": c.invalid_category,
        "filtered_name": c.filtered_name,
        "codes_dtype": c._fa.dtype,
        "codes": c._fa.tolist(),
    }
    if c.ismultikey:
        state["expanded"] = [x.tolist() for x in c.expand_array]
    elif c.category_array.dtype.kind != "b":  # riptable cannot expand bool categoricals
        state["expanded"] = _nan_safe(c.expand_array.tolist())
    if c.isenum:
        state["mapping"] = c.category_mapping
    else:
        state["categories"] = {
            k: (
                type(v).__name__,
                v.dtype,
                _nan_safe(v.tolist()),
                getattr(getattr(v, "_timezone", None), "_to_tz", None),
            )
            for k, v in c.category_dict.items()
        }
    return state


@pytest.mark.parametrize("name", list(CATEGORICALS))
def test_categorical_roundtrip_series(name):
    cat = CATEGORICALS[name]()
    series = fastarray_to_pandas_series(cat)
    assert isinstance(series.dtype, pd.CategoricalDtype)
    result = pandas_series_to_riptable(series)
    assert isinstance(result, Categorical)
    assert _cat_state(result) == _cat_state(cat)


def test_categorical_roundtrip_dataset():
    ds = Dataset({name: make() for name, make in CATEGORICALS.items()})
    df = ds.to_pandas()
    for name in CATEGORICALS:
        assert isinstance(df[name].dtype, pd.CategoricalDtype), name
    ds2 = Dataset.from_pandas(df)
    assert list(ds2.keys()) == list(ds.keys())
    for name in CATEGORICALS:
        assert _cat_state(ds2[name]) == _cat_state(ds[name]), name


def test_categorical_roundtrip_bytes_categories_unicode_false():
    cat = Categorical(["a", "b", "a"])
    df = Dataset({"c": cat}).to_pandas(unicode=False)
    assert _cat_state(Dataset.from_pandas(df).c) == _cat_state(cat)


def test_categorical_metadata_is_json_serializable():
    ds = Dataset({name: make() for name, make in CATEGORICALS.items()})
    df = ds.to_pandas()
    meta = json.loads(json.dumps(df.attrs))
    df.attrs = meta
    ds2 = Dataset.from_pandas(df)
    for name in CATEGORICALS:
        assert _cat_state(ds2[name]) == _cat_state(ds[name]), name


# ------------------------------------------------------------------------------------------
# pandas representation of riptable categoricals
# ------------------------------------------------------------------------------------------
def test_to_pandas_filtered_is_nan():
    s = fastarray_to_pandas_series(Categorical([0, 1, 2, 1], categories=["x", "y"]))
    assert s.isna().tolist() == [True, False, False, False]
    assert s.cat.categories.tolist() == ["x", "y"]


def test_to_pandas_dictionary():
    s = fastarray_to_pandas_series(Categorical([10, 20, 0, 50], {10: "DEBUG", 20: "INFO", 50: "CRIT"}))
    assert s.cat.categories.tolist() == ["DEBUG", "INFO", "CRIT"]
    assert s.astype(object).where(s.notna(), None).tolist() == ["DEBUG", "INFO", None, "CRIT"]


def test_to_pandas_multikey_tuple_categories():
    c = Categorical([FastArray([1, 2, 1]), FastArray(["a", "b", "a"])])
    s = fastarray_to_pandas_series(c)
    assert s.cat.categories.tolist() == [(1, "a"), (2, "b")]
    assert s.tolist() == [(1, "a"), (2, "b"), (1, "a")]


def test_to_pandas_ordered():
    assert fastarray_to_pandas_series(Categorical(["b", "a"])).cat.ordered
    assert not fastarray_to_pandas_series(Categorical(["b", "a"], ordered=False)).cat.ordered


def test_to_pandas_unmapped_codes_warns():
    c = Categorical([10, 1, 2, 10], {10: "ten"})
    with pytest.warns(UserWarning, match="not in its mapping"):
        s = fastarray_to_pandas_series(c)
    result = pandas_series_to_riptable(s)
    assert result.category_mapping == {10: "ten"}
    assert result._fa.tolist() == [10, 1, 1, 10]


def test_to_pandas_no_warning_for_dictionary_and_multikey():
    ds = Dataset({name: make() for name, make in CATEGORICALS.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds.to_pandas()


# ------------------------------------------------------------------------------------------
# metadata robustness
# ------------------------------------------------------------------------------------------
def test_metadata_survives_row_operations():
    ds = Dataset({name: make() for name, make in CATEGORICALS.items()})
    df = ds.to_pandas()
    rows = [4, 0, 2]
    for df2 in (df.iloc[rows], df.take(rows), pd.concat([df.iloc[rows[:1]], df.iloc[rows[1:]]])):
        ds2 = Dataset.from_pandas(df2)
        for name in CATEGORICALS:
            expected = ds[name][rows]
            actual = ds2[name]
            assert CategoryMode(actual.category_mode) == CategoryMode(expected.category_mode), name
            assert actual._fa.tolist() == expected._fa.tolist(), name
            assert actual.base_index == expected.base_index, name


def test_metadata_ignored_when_categories_change():
    ds = Dataset({"d": CATEGORICALS["dictionary"](), "m": CATEGORICALS["multikey"]()})
    df = ds.to_pandas()
    df["d"] = df["d"].cat.rename_categories(["d", "i", "c", "u"])
    df["m"] = df["m"].cat.add_categories([(9, "z")])
    ds2 = Dataset.from_pandas(df)
    # fall back to inference: values are still correct
    assert ds2.d.category_mode == CategoryMode.StringArray
    assert ds2.d.expand_array.astype("U").tolist() == ["d", "i", "d", "Filtered", "c"]
    assert ds2.m.category_mode == CategoryMode.MultiKey
    assert [x.tolist() for x in ds2.m.expand_array][0] == [1, 2, 1, 3, 2]


def test_metadata_ignored_for_replaced_column():
    df = Dataset({"c": CATEGORICALS["dictionary"]()}).to_pandas()
    df["c"] = pd.Categorical(["a", "b", "c", "d", "a"])
    ds = Dataset.from_pandas(df)
    assert ds.c.category_mode == CategoryMode.StringArray
    assert ds.c.base_index == 1


def test_base0_with_missing_values_from_pandas():
    df = Dataset({"c": CATEGORICALS["string_base0"]()}).to_pandas()
    df.loc[1, "c"] = np.nan
    c = Dataset.from_pandas(df).c
    assert c.base_index == 1
    assert c.expand_array.tolist() == [b"x", b"Filtered", b"z", b"y", b"x"]


def test_preserve_index_keeps_metadata():
    df = Dataset({"c": CATEGORICALS["intenum"]()}).to_pandas()
    ds = Dataset.from_pandas(df, preserve_index=True)
    assert _cat_state(ds.c) == _cat_state(CATEGORICALS["intenum"]())


def test_categorical_roundtrip_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    # pyarrow only round trips categoricals with string categories (no tuples, numbers, datetimes)
    names = [
        n
        for n in CATEGORICALS
        if n.startswith(
            ("string", "unicode", "unordered", "sort_gb", "invalid", "int16", "dict", "intenum", "wide", "utf8")
        )
    ]
    ds = Dataset({name: CATEGORICALS[name]() for name in names})
    path = tmp_path / "cats.parquet"
    ds.to_pandas().to_parquet(path)
    ds2 = Dataset.from_pandas(pd.read_parquet(path))
    for name in names:
        expected, actual = _cat_state(ds[name]), _cat_state(ds2[name])
        assert actual == expected, name


# ------------------------------------------------------------------------------------------
# pandas -> riptable -> pandas
# ------------------------------------------------------------------------------------------
PANDAS_CATEGORICALS = {
    "str": lambda: pd.Categorical(["a", "b", "a", None]),
    "str_ordered": lambda: pd.Categorical(["lo", "hi", "mid", "lo"], categories=["lo", "mid", "hi"], ordered=True),
    "str_unused": lambda: pd.Categorical(["a", "a"], categories=["a", "b", "c"]),
    "int": lambda: pd.Categorical([3, 1, 3, 2]),
    "float": lambda: pd.Categorical([0.5, 1.5, None, 0.5]),
    "datetime_tz": lambda: pd.Categorical(pd.date_range("2020-01-01", periods=3, tz="America/New_York")),
    "tuples": lambda: pd.Categorical.from_codes(
        [0, 1, -1, 0], categories=pd.Index([(1, "a"), (2, "b")], tupleize_cols=False)
    ),
}


@pytest.mark.parametrize("name", list(PANDAS_CATEGORICALS))
def test_pandas_categorical_roundtrip(name):
    pd_cat = PANDAS_CATEGORICALS[name]()
    df = pd.DataFrame({"c": pd_cat})
    ds = Dataset.from_pandas(df)
    assert isinstance(ds.c, Categorical)
    df2 = ds.to_pandas()
    result = df2["c"].array
    assert result.ordered == pd_cat.ordered
    assert result.categories.tolist() == pd_cat.categories.tolist()
    assert result.codes.tolist() == pd_cat.codes.tolist()


def test_pandas_tuple_categories_become_multikey():
    pd_cat = PANDAS_CATEGORICALS["tuples"]()
    c = Dataset.from_pandas(pd.DataFrame({"c": pd_cat})).c
    assert c.category_mode == CategoryMode.MultiKey
    keys = list(c.category_dict.values())
    assert keys[0].tolist() == [1, 2]
    assert keys[1].tolist() == [b"a", b"b"]
    assert c._fa.tolist() == [1, 2, 0, 1]


def test_categorical_ctor_from_pandas_string_categories():
    # pandas 3 stores string categories in an extension array
    pd_cat = pd.Categorical(["b", "a", None, "b"])
    c = Categorical(pd_cat)
    assert c.category_array.tolist() == [b"a", b"b"]
    assert c._fa.tolist() == [2, 1, 0, 2]


# ------------------------------------------------------------------------------------------
# pandas 3 dtype behavior
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_from_pandas_datetime_any_resolution(unit):
    s = pd.Series(pd.to_datetime(["2023-08-08 11:00:00", None]).as_unit(unit))
    arr = pandas_series_to_riptable(s)
    assert isinstance(arr, rt.DateTimeNano)
    assert arr._fa[0] == pd.Timestamp("2023-08-08 11:00:00").value
    assert arr.isnan().tolist() == [False, True]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_from_pandas_timedelta_any_resolution(unit):
    s = pd.Series(pd.to_timedelta(["11:00:00", None]).as_unit(unit))
    arr = pandas_series_to_riptable(s)
    assert isinstance(arr, rt.TimeSpan)
    assert arr._fa[0] == 11 * 3600 * 1e9
    assert arr.isnan().tolist() == [False, True]


def test_from_pandas_arrays_are_writable():
    df = pd.DataFrame({"i": [1, 2, 3], "f": [1.0, 2.0, 3.0], "b": [True, False, True]})
    ds = Dataset.from_pandas(df)
    # pandas >= 3 (copy-on-write) hands out read-only views; riptable columns must still be writable
    for key in df:
        ds[key][0] = ds[key][1]
        assert ds[key][0] == ds[key][1]


def test_from_pandas_string_dtype():
    df = pd.DataFrame({"s": pd.Series(["a", None, "c"], dtype="str"), "u": pd.Series(["é", "b", "c"], dtype="str")})
    ds = Dataset.from_pandas(df)
    assert ds.s.dtype.char == "S"
    assert ds.u.tolist() == ["é", "b", "c"]


def test_dataset_ctor_from_dataframe_writable():
    df = pd.DataFrame({"i": [1, 2], "f": [1.0, 2.0], "c": pd.Categorical(["x", "y"])})
    ds = Dataset(df)
    ds.i[0] = 5
    ds.f[0] = 5.0
    assert ds.i.tolist() == [5, 2]
    assert isinstance(ds.c, Categorical)


def test_dataset_ctor_from_dataframe_restores_categoricals():
    ds = Dataset({name: make() for name, make in CATEGORICALS.items()})
    ds2 = Dataset(ds.to_pandas())
    for name in CATEGORICALS:
        assert _cat_state(ds2[name]) == _cat_state(ds[name]), name


def test_apply_pandas_returns_numpy():
    result = FastArray([1, 2, 3]).apply_pandas(str, convert_dtype=False)
    assert isinstance(result, np.ndarray)
    assert result.dtype == object
    assert result.tolist() == ["1", "2", "3"]
    assert FastArray([1, 2, 3]).apply_pandas(lambda x: x * 2).tolist() == [2, 4, 6]


def test_empty_categoricals_roundtrip():
    for cat in (
        Categorical(FastArray([], dtype="S1")),
        Categorical(FastArray([], dtype=np.int8), categories=["a", "b"]),
    ):
        assert _cat_state(pandas_series_to_riptable(fastarray_to_pandas_series(cat))) == _cat_state(cat)


def test_nan_category_is_missing_in_pandas():
    s = fastarray_to_pandas_series(Categorical([1.0, np.nan, 2.0]))
    assert s.cat.categories.tolist() == [1.0, 2.0]
    assert s.isna().tolist() == [False, True, False]


def test_nan_category_and_filtered_warns():
    cat = Categorical([1, 3, 0, 2], categories=[1.5, 2.5, np.nan])
    with pytest.warns(UserWarning, match="NaN category"):
        s = fastarray_to_pandas_series(cat)
    result = pandas_series_to_riptable(s)
    assert result._fa.tolist() == [1, 3, 3, 2]
    assert np.isnan(result.category_array[2])

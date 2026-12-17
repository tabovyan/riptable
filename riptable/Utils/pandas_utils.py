"""
Utility function for rt.
These functions (may) have dependence on additional libraries and therefore should
_NOT_ be imported in __init__.py or any other such core (like rt_appconfig.py).
"""

__all__ = [
    "dataset_as_pandas_df",
    "dataset_from_pandas_df",
    "fastarray_to_pandas_series",
    "pandas_series_to_riptable",
]

import warnings
from typing import TYPE_CHECKING, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    # pandas is an optional dependency.
    try:
        import pandas as pd
    except ImportError:
        pass

from .. import TypeRegister, INVALID_DICT
from ..rt_dataset import Dataset
from ..rt_enum import CategoryMode


def dataset_from_pandas_df(df, tz="UTC"):
    """
    This function is deprecated, please use riptable.Dataset.from_pandas.

    Creates a riptable Dataset from a pandas DataFrame. Pandas categoricals
    and datetime arrays are converted to their riptable counterparts.
    Any timezone-unaware datetime arrays (or those using a timezone not
    recognized by riptable) are localized to the timezone specified by the
    tz parameter.

    Recognized pandas timezones:
        UTC, GMT, US/Eastern, and Europe/Dublin

    Parameters
    ----------
    df: DataFrame
        The pandas DataFrame to be converted
    tz: string
        A riptable-supported timezone ('UTC', 'NYC', 'DUBLIN', 'GMT')

    Returns
    -------
    Dataset

    See Also
    --------
    riptable.Dataset.from_pandas
    riptable.Dataset.to_pandas
    """
    warnings.warn(
        "dataset_from_pandas_df is deprecated and will be removed in future release, "
        "please use riptable.Dataset.from_pandas method",
        FutureWarning,
        stacklevel=2,
    )
    return Dataset.from_pandas(df, tz)


def dataset_as_pandas_df(ds):
    """
    This function is deprecated, please use riptable.Dataset.as_pandas_df method.

    Create a pandas DataFrame from a riptable Dataset.
    Will attempt to preserve single-key categoricals, otherwise will appear as
    an index array. Any bytestrings will be converted to unicode.

    Parameters
    ----------
    ds : Dataset
        The riptable Dataset to be converted.

    Returns
    -------
    DataFrame

    See Also
    --------
    riptable.Dataset.to_pandas
    """
    warnings.warn(
        "dataset_as_pandas_df is deprecated and will be removed in future release, "
        "please use riptable.Dataset.to_pandas method",
        FutureWarning,
        stacklevel=2,
    )
    return ds.to_pandas()


# ------------------------------------------------------------------------------------------
# Categorical metadata
#
# pandas has a single categorical concept (codes into a unique set of categories, with -1
# meaning missing). riptable Categoricals carry more state: a category mode (string/numeric
# array, dictionary/IntEnum mapping, multikey), a base index, the integer dtype of the codes,
# string kind of the categories (bytes vs. unicode), display sorting, an invalid category, etc.
#
# On export the pandas Categorical is made as faithful as pandas allows (e.g. a multikey
# Categorical gets tuple categories), and everything else is stored as JSON-serializable
# metadata in ``attrs`` under the ``"riptable"`` key:
#
#   Series.attrs["riptable"]    = {"version": 1, "categorical": <meta>}
#   DataFrame.attrs["riptable"] = {"version": 1, "columns": {<column name>: <meta>}}
#
# pandas propagates ``attrs`` from a DataFrame to its columns and through most operations.
# The metadata only describes the categories (never individual rows), so it stays valid when
# rows are filtered, sorted or concatenated. Each entry carries a fingerprint of the pandas
# categories; if the categories no longer match (renamed, added, column replaced, ...),
# the metadata is ignored and the Categorical is inferred from the pandas data alone.
# ------------------------------------------------------------------------------------------

_RT_ATTRS_KEY = "riptable"
_RT_META_VERSION = 1
_DICT_MODES = (CategoryMode.Dictionary, CategoryMode.IntEnum)


def _to_jsonable(value):
    """Convert a scalar to a plain python (JSON-serializable) value."""
    if isinstance(value, bytes):
        return value.decode("latin-1")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _categories_fingerprint(categories: "pd.Index") -> str:
    """
    Stable fingerprint of a pandas categories Index.

    Values are hashed via their object (string) representation so the fingerprint does not
    depend on the storage dtype (object vs. ``str``/Arrow) or datetime resolution.
    """
    import hashlib

    import pandas as pd

    values = np.asarray(categories.to_numpy(dtype=object), dtype=object)
    hashed = pd.util.hash_array(values, categorize=False)
    digest = hashlib.sha1(str(len(values)).encode())
    digest.update(np.ascontiguousarray(hashed).tobytes())
    return digest.hexdigest()[:16]


def _get_categorical_meta(series: "pd.Series") -> Optional[dict]:
    """Return riptable categorical metadata attached to a pandas Series (directly or via its DataFrame)."""
    attrs = getattr(series, "attrs", None)
    if not attrs:
        return None
    rt_attrs = attrs.get(_RT_ATTRS_KEY)
    if not isinstance(rt_attrs, dict):
        return None
    meta = rt_attrs.get("categorical")
    if meta is None:
        columns = rt_attrs.get("columns")
        if isinstance(columns, dict):
            name = series.name
            meta = columns.get(name)
            if meta is None and name is not None and not isinstance(name, str):
                # JSON round trips (e.g. parquet) turn keys into strings.
                meta = columns.get(str(name))
    return meta if isinstance(meta, dict) else None


def _validated_meta(meta: Optional[dict], categories: "pd.Index") -> Optional[dict]:
    """Return ``meta`` if it is applicable to the given pandas categories, otherwise None."""
    if not meta or meta.get("version") != _RT_META_VERSION:
        return None
    if meta.get("fingerprint") != _categories_fingerprint(categories):
        return None
    try:
        mode = CategoryMode[meta["mode"]]
    except (KeyError, TypeError):
        return None
    if mode in _DICT_MODES and len(meta.get("mapping_codes", ())) != len(categories):
        return None
    if mode not in _DICT_MODES and meta.get("base_index") not in (0, 1):
        return None
    return meta


def _bytes_to_unicode(arr: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    Decode a fixed-width bytes array to unicode.

    Returns the unicode array and the encoding used: 'ascii' when possible, otherwise 'utf-8',
    falling back to 'latin-1' (which can decode any byte sequence).
    """
    try:
        return arr.astype("U"), "ascii"
    except UnicodeDecodeError:
        pass
    try:
        return np.char.decode(arr, "utf-8"), "utf-8"
    except UnicodeDecodeError:
        return np.char.decode(arr, "latin-1"), "latin-1"


def _restore_key_dtype(arr, key_meta: dict):
    """Cast a category key array converted back from pandas to its original riptable dtype (when lossless)."""
    dtype_str = key_meta.get("dtype")
    if dtype_str is None or type(arr) is not TypeRegister.FastArray:
        # special arrays (DateTimeNano, TimeSpan, ...) are restored by the per-array conversion
        return arr
    try:
        dtype = np.dtype(dtype_str)
    except TypeError:
        return arr

    kind = arr.dtype.kind
    if dtype.kind == "S" and kind == "U":
        # bytes were exported as unicode (to_pandas(unicode=True)); encode them the same way
        try:
            arr = TypeRegister.FastArray(np.char.encode(arr._np, key_meta.get("encoding") or "ascii"))
        except UnicodeEncodeError:
            return arr  # categories that were added in pandas cannot be encoded, keep unicode
    elif dtype.kind == "U" and kind == "S":
        arr = arr.astype("U")
    elif dtype.kind in "biuf" and kind in "biuf":
        if arr.dtype != dtype:
            converted = arr.astype(dtype)
            if np.array_equal(converted._np, arr._np, equal_nan=kind == "f"):
                arr = converted
        return arr

    # pad strings back to their original width, never truncate
    if arr.dtype.kind == dtype.kind and dtype.kind in "SU" and arr.dtype.itemsize < dtype.itemsize:
        arr = arr.astype(dtype)
    return arr


def _codes_dtype(dtype_str: Optional[str], max_code: int) -> np.dtype:
    """Pick the dtype for categorical codes: the original one if it still fits, otherwise the smallest one."""
    from ..rt_enum import int_dtype_from_len

    if dtype_str is not None:
        try:
            dtype = np.dtype(dtype_str)
        except TypeError:
            dtype = None
        if dtype is not None and dtype.kind in "iu" and max_code <= np.iinfo(dtype).max:
            return dtype
    return np.dtype(int_dtype_from_len(max_code))


# ------------------------------------------------------------------------------------------
# riptable -> pandas
# ------------------------------------------------------------------------------------------
def _key_array_to_pandas_index(arr, unicode: bool, key_meta: dict) -> "pd.Index":
    import pandas as pd

    if unicode and arr.dtype.char == "S" and type(arr) is TypeRegister.FastArray:
        values, key_meta["encoding"] = _bytes_to_unicode(arr._np)
        return pd.Index(values)
    # categories cannot hold missing values, so keep riptable integer sentinels as plain integers
    return pd.Index(fastarray_to_pandas_series(arr, unicode=unicode, use_nullable=False))


def _categorical_to_pandas(cat, unicode: bool = True) -> Tuple["pd.Categorical", dict]:
    """
    Convert a riptable Categorical to a pandas Categorical plus the metadata needed to rebuild it.

    Returns
    -------
    (pandas.Categorical, dict)
    """
    import pandas as pd

    mode = CategoryMode(cat.category_mode)
    rt_codes = cat._fa._np
    meta = {
        "version": _RT_META_VERSION,
        "mode": mode.name,
        "base_index": None if cat.base_index is None else int(cat.base_index),
        "codes_dtype": rt_codes.dtype.name,
        "ordered": bool(cat.ordered),
        "sort_gb": bool(cat._sort_gb),
        "filtered_name": _to_jsonable(cat.filtered_name),
        "invalid_category": _to_jsonable(cat.invalid_category),
        "invalid_category_is_bytes": isinstance(cat.invalid_category, bytes),
    }

    if mode in _DICT_MODES:
        # Mapping (code -> name) with arbitrary, possibly sparse/negative codes.
        # pandas gets the names as categories; the codes are kept in the metadata, in category order.
        mapping = cat.category_mapping
        map_codes = np.fromiter(mapping.keys(), dtype=np.int64, count=len(mapping))
        names = [v.decode() if isinstance(v, bytes) else str(v) for v in mapping.values()]
        categories = pd.Index(names, dtype=None if names else object)

        values = rt_codes.astype(np.int64, copy=False)
        order = np.argsort(map_codes, kind="stable")
        sorted_codes = map_codes[order]
        pos = np.searchsorted(sorted_codes, values).clip(0, max(len(sorted_codes) - 1, 0))
        found = sorted_codes[pos] == values if len(sorted_codes) else np.zeros(len(values), dtype=bool)
        pd_codes = np.where(found, order[pos], -1)

        # Values not in the mapping display as '!<code>' and are filtered in riptable -> NaN in pandas.
        unmapped = np.unique(values[~found])
        if len(unmapped):
            meta["unmapped_code"] = int(unmapped[0])
            if len(unmapped) > 1:
                warnings.warn(
                    f"Categorical has {len(unmapped)} distinct codes not in its mapping {unmapped[:5].tolist()}; "
                    f"they all become NaN in pandas and will be restored as {int(unmapped[0])}.",
                    stacklevel=3,
                )
        meta["mapping_codes"] = map_codes.tolist()
        meta["keys"] = None
    else:
        key_dict = cat.category_dict
        meta["keys"] = [{"name": str(k), "dtype": v.dtype.str} for k, v in key_dict.items()]
        key_indexes = [_key_array_to_pandas_index(v, unicode, km) for km, v in zip(meta["keys"], key_dict.values())]
        if mode == CategoryMode.MultiKey:
            # pandas has no multikey categories; use tuples (a MultiIndex is not supported as categories)
            tuples = list(zip(*(idx.tolist() for idx in key_indexes)))
            categories = pd.Index(tuples, dtype=object, tupleize_cols=False)
        else:
            (categories,) = key_indexes

        base_index = meta["base_index"]
        pd_codes = rt_codes.astype(np.int64) - base_index
        # base-1 code 0 (Filtered) and any out of range code become missing (-1)
        pd_codes[(pd_codes < 0) | (pd_codes >= len(categories))] = -1

        # riptable allows NaN/NaT as a category (e.g. from float data), pandas does not:
        # drop it from the categories, its values become missing in pandas.
        nan_mask = np.asarray(categories.isna()) if mode != CategoryMode.MultiKey else None
        if nan_mask is not None and nan_mask.any():
            nan_positions = np.flatnonzero(nan_mask)
            is_filtered = pd_codes < 0
            is_nan_value = np.isin(pd_codes, nan_positions)
            if is_filtered.any() and is_nan_value.any():
                warnings.warn(
                    "Categorical has both Filtered values and a NaN category; both become NaN in pandas "
                    "and will be restored as the NaN category.",
                    stacklevel=3,
                )
            remap = np.where(nan_mask, -1, np.cumsum(~nan_mask) - 1)
            pd_codes = np.where(pd_codes >= 0, remap[pd_codes.clip(0)], -1)
            categories = categories[~nan_mask]
            meta["nan_categories"] = nan_positions.tolist()
            meta["missing_is_nan_category"] = bool(is_nan_value.any() or not is_filtered.any())

    dtype = pd.CategoricalDtype(categories, ordered=meta["ordered"])
    pd_cat = pd.Categorical.from_codes(pd_codes, dtype=dtype)
    meta["fingerprint"] = _categories_fingerprint(pd_cat.categories)
    return pd_cat, meta


# ------------------------------------------------------------------------------------------
# pandas -> riptable
# ------------------------------------------------------------------------------------------
def _categorical_from_pandas(
    pd_cat: "pd.Categorical", meta: Optional[dict] = None, tz: str = "UTC"
) -> TypeRegister.Categorical:
    """
    Convert a pandas Categorical to a riptable Categorical.

    If ``meta`` (as created by `_categorical_to_pandas`) matches the categories, the original riptable
    Categorical is reconstructed (mode, mapping, base index, codes dtype, string kind, ...).
    Otherwise a Categorical is inferred: tuple categories become a multikey Categorical,
    anything else a base-1 single key Categorical.
    """
    import pandas as pd

    from ..rt_grouping import Grouping

    categories = pd_cat.categories
    pd_codes = np.asarray(pd_cat.codes)
    is_missing = pd_codes < 0
    meta = _validated_meta(meta, categories)

    if meta is not None:
        mode = CategoryMode[meta["mode"]]
        ordered = bool(meta.get("ordered", pd_cat.ordered))
        sort_gb = bool(meta.get("sort_gb", False))
    else:
        is_tuples = (
            len(categories) > 0
            and categories.dtype == object
            and all(isinstance(x, tuple) for x in categories)
            and len({len(x) for x in categories}) == 1
        )
        mode = CategoryMode.MultiKey if is_tuples else CategoryMode.StringArray
        ordered = bool(pd_cat.ordered)
        sort_gb = False

    if mode in _DICT_MODES:
        map_codes = np.asarray(meta["mapping_codes"], dtype=np.int64)
        mapping = dict(zip(map_codes.tolist(), (str(x) for x in categories)))
        fill = meta.get("unmapped_code", 0)
        values = np.where(is_missing, fill, map_codes[np.where(is_missing, 0, pd_codes)] if len(map_codes) else fill)
        dtype = np.dtype(meta.get("codes_dtype", "int64"))
        if dtype.kind not in "iu" or not np.array_equal(values.astype(dtype), values):
            dtype = np.dtype(np.int64)
        grouping = Grouping(
            TypeRegister.FastArray(values.astype(dtype)),
            mapping,
            base_index=None,
            ordered=ordered,
            sort_display=sort_gb,
            categorical=False,
            unicode=True,
            _trusted=True,
        )
    else:
        key_meta = meta["keys"] if meta is not None else None
        if mode == CategoryMode.MultiKey:
            nkeys = len(categories[0])
            key_series = [pd.Series([t[i] for t in categories]) for i in range(nkeys)]
        else:
            key_series = [pd.Series(categories)]
        if not key_meta or len(key_meta) != len(key_series):
            key_meta = [{"name": f"key_{i}", "dtype": None} for i in range(len(key_series))]

        pd_codes = pd_codes.astype(np.int64)
        ncats = len(categories)
        nan_positions = meta.get("nan_categories") if meta is not None and mode != CategoryMode.MultiKey else None
        if nan_positions:
            # re-insert the NaN categories pandas could not hold (see _categorical_to_pandas)
            ncats += len(nan_positions)
            keep = np.ones(ncats, dtype=bool)
            keep[nan_positions] = False
            pd_codes = np.where(is_missing, -1, np.flatnonzero(keep)[pd_codes.clip(0)])
            if meta.get("missing_is_nan_category"):
                pd_codes[is_missing] = nan_positions[0]
                is_missing = pd_codes < 0
            full = categories
            for pos in nan_positions:
                full = full.insert(pos, np.nan)
            key_series = [pd.Series(full)]

        cats = {}
        for km, s in zip(key_meta, key_series):
            arr = pandas_series_to_riptable(s, tz=tz)
            cats[km["name"]] = _restore_key_dtype(arr, km)

        base_index = meta["base_index"] if meta is not None else 1
        if base_index == 0 and is_missing.any():
            # missing values were introduced in pandas; base-0 cannot represent them
            base_index = 1
        codes = pd_codes + base_index
        codes[is_missing] = 0
        dtype = _codes_dtype(meta.get("codes_dtype") if meta is not None else None, ncats + base_index)
        grouping = Grouping(
            TypeRegister.FastArray(codes.astype(dtype)),
            cats,
            base_index=base_index,
            ordered=ordered,
            sort_display=sort_gb,
            categorical=True,
            unicode=True,
            _trusted=True,
        )

    result = TypeRegister.Categorical(grouping)
    if meta is not None:
        cat_wrap = result._categories_wrap
        if meta.get("filtered_name") is not None:
            cat_wrap._filtered_name = meta["filtered_name"]
        invalid = meta.get("invalid_category")
        if invalid is not None:
            if isinstance(invalid, str) and meta.get("invalid_category_is_bytes"):
                invalid = invalid.encode("latin-1")
            cat_wrap._invalid_category = invalid
    return result


def _datetime_like_to_i8(values, kind: str) -> np.ndarray:
    """Return int64 nanoseconds (UTC for tz-aware) for datetime64/timedelta64 data of any resolution."""
    import pandas as pd

    index = pd.DatetimeIndex(values) if kind == "M" else pd.TimedeltaIndex(values)
    if hasattr(index, "as_unit"):  # pandas >= 2.0 supports non-nanosecond resolutions
        index = index.as_unit("ns")
    return np.array(index.asi8, dtype=np.int64)  # copy: pandas may hand out read-only views


def _writable_numpy(series: "pd.Series", dtype=None) -> np.ndarray:
    """Numpy array for a Series, copied if pandas returns a read-only view (copy-on-write)."""
    arr = series.to_numpy(dtype=dtype) if dtype is not None else series.to_numpy()
    if not arr.flags.writeable:
        arr = arr.copy()
    return arr


def pandas_series_to_riptable(series: Union["pd.Series", "pd.Categorical"], tz: str = "UTC") -> TypeRegister.FastArray:
    """
    Convert a pandas Series (or Categorical) to the equivalent riptable array.

    Categoricals that were created by riptable (see `fastarray_to_pandas_series` and
    `Dataset.to_pandas`) are restored to their original form using the riptable metadata
    in ``Series.attrs``.

    Parameters
    ----------
    series : pandas.Series or pandas.Categorical
    tz : str
        Fallback timezone for timezone-unaware datetimes.

    Returns
    -------
    FastArray or subclass (Categorical, DateTimeNano, TimeSpan)
    """
    import pandas as pd

    if isinstance(series, pd.Categorical):
        return _categorical_from_pandas(series, tz=tz)

    dtype = series.dtype
    dtype_kind = dtype.kind

    if isinstance(dtype, pd.CategoricalDtype):
        return _categorical_from_pandas(series.array, meta=_get_categorical_meta(series), tz=tz)
    elif isinstance(
        dtype,
        (
            pd.Int8Dtype,
            pd.Int16Dtype,
            pd.Int32Dtype,
            pd.Int64Dtype,
            pd.UInt8Dtype,
            pd.UInt16Dtype,
            pd.UInt32Dtype,
            pd.UInt64Dtype,
        ),
    ):
        sentinel = INVALID_DICT[dtype.numpy_dtype.num]
        return TypeRegister.FastArray(series.to_numpy(dtype=dtype.numpy_dtype, na_value=sentinel))
    elif dtype_kind == "M":
        try:
            _tz = str(dtype.tz)
        except AttributeError:
            _tz = tz
        if _tz == "None":
            _tz = tz
        return TypeRegister.DateTimeNano(_datetime_like_to_i8(series, "M"), from_tz="UTC", to_tz=_tz)
    elif dtype_kind == "m":
        i8 = _datetime_like_to_i8(series, "m")
        arr = TypeRegister.TimeSpan(i8.astype(np.float64))
        arr[i8 == pd.NaT.value] = arr.inv
        return arr
    elif dtype_kind == "O":
        # object columns, and pandas string dtypes (default for strings in pandas 3)
        if len(series) > 0:
            notnull = np.where(series.notnull())[0]
            all_null = len(notnull) == 0
            first_element = np.nan if all_null else series.iloc[notnull[0]]
            if isinstance(first_element, (int, float, np.number)):
                # An object array with number (int or float) in it probably means there is
                # NaN in it so convert to float64.
                new_col = np.asarray(series.to_numpy(dtype=object), dtype="f8")
            else:
                values = series.to_numpy(dtype=object)
                try:
                    new_col = np.asarray(values, dtype="S")
                except UnicodeEncodeError:
                    new_col = np.asarray(values, dtype="U")
        else:
            new_col = np.asarray(series.to_numpy(dtype=object), dtype="S")
        return TypeRegister.FastArray(new_col)
    else:
        return TypeRegister.FastArray(_writable_numpy(series))


def fastarray_to_pandas_series(
    arr: Union[TypeRegister.FastArray, TypeRegister.Categorical], unicode: bool = True, use_nullable: bool = True
) -> "pd.Series":
    """
    Convert a riptable array to a pandas Series.

    A `Categorical` of any category mode becomes a pandas categorical Series; the information
    pandas cannot represent is stored in ``Series.attrs["riptable"]`` so that
    `pandas_series_to_riptable` can restore the original Categorical.

    Parameters
    ----------
    arr : FastArray or subclass
    unicode : bool
        Convert byte strings to unicode. Defaults to True.
    use_nullable : bool
        Use pandas nullable integer dtypes for integer arrays. Defaults to True.

    Returns
    -------
    pandas.Series
    """
    import pandas as pd

    dtype = arr.dtype
    meta = None
    if isinstance(arr, TypeRegister.Categorical):
        pd_cat, meta = _categorical_to_pandas(arr, unicode=unicode)
        out = pd.Series(pd_cat)
    elif isinstance(arr, TypeRegister.DateTimeNano):
        utc_datetime = pd.DatetimeIndex(arr._np, tz="UTC")
        tz_datetime = utc_datetime.tz_convert(arr._timezone._to_tz)
        out = pd.Series(tz_datetime)
    elif isinstance(arr, TypeRegister.TimeSpan):
        out = pd.Series(arr._np, dtype="timedelta64[ns]")
    # TODO: riptable.DateSpan doesn't have a counterpart in pandas, what do we want to do?
    elif use_nullable and np.issubdtype(dtype, np.integer):
        # N.B. Has to use the same dtype for `isin` otherwise riptable will convert the dtype
        #      and the invalid value.
        is_invalid = arr.isin(TypeRegister.FastArray([INVALID_DICT[dtype.num]], dtype=dtype))
        # N.B. Have to make a copy of the array to numpy array otherwise pandas seg
        #      fault in DataFrame.
        out = pd.Series(pd.arrays.IntegerArray(np.array(arr), mask=np.asarray(is_invalid)))
    elif arr.dtype.char == "S":
        # pandas >= 3 would keep a fixed-width bytes dtype, which it only partially supports
        # (e.g. not in an Index); use unicode or python bytes objects as pandas < 3 did.
        out = pd.Series(_bytes_to_unicode(np.asarray(arr))[0] if unicode else np.asarray(arr).astype(object))
    else:
        out = pd.Series(np.asarray(arr))

    out.name = getattr(arr, "_name", None)
    if meta is not None:
        out.attrs[_RT_ATTRS_KEY] = {"version": _RT_META_VERSION, "categorical": meta}
    return out

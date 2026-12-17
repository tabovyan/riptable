"""
Conversion between riptable and pandas (pandas 3).

These functions (may) have dependence on additional libraries and therefore should
_NOT_ be imported in __init__.py or any other such core (like rt_appconfig.py).

Categoricals
------------
Pandas has a single categorical concept: 0-based codes into unique, non-null
categories, with -1 for missing. Riptable has string, numeric, dictionary
(``IntEnum`` mappings included) and multi-key modes, a base index of 0 or 1, a
filtered bin that is distinct from an invalid category, and dictionary codes
that are arbitrary integers rather than positions -- including codes with no
name at all. No encoding into ``pandas.Categorical`` alone can carry all of
that without either losing it or making the DataFrame unusable (categories
that are ``(code, label)`` tuples, say).

So the DataFrame gets both halves:

* a native ``pandas.Categorical`` per column -- labels for a dictionary,
  tuples for a multi-key, timestamps for a ``DateTimeNano``, -1 for filtered
  rows, and one category per unmapped dictionary code (spelled the way
  riptable displays it, e.g. ``!<999>``) so distinct unmapped codes do not
  collapse into a single NA; and
* the categorical *schema* in ``df.attrs["riptable"]`` (``Series.attrs`` for a
  lone Series): mode, base index, code dtype, category arrays or mapping,
  invalid category, and the flags. Never the rows.

Because only the schema is stored, the rows are always read back from the
DataFrame itself: filtering, sorting, concatenating, renaming, reordering
categories and removing unused ones in pandas all round-trip, and metadata
that no longer describes a column (a category riptable never had) is ignored
with a warning rather than trusted. ``attrs`` is propagated by most pandas
operations and by pickle, parquet and feather, but not by CSV; without it a
categorical still converts, as the plain pandas categorical it is.

The schema is one JSON string, category arrays base64 inside it. That is not
cosmetic: pandas compares ``attrs`` in ``merge``/``join``, where an ndarray
raises "truth value is ambiguous"; parquet drops attrs it cannot JSON-encode;
and pandas deep-copies ``attrs`` on every operation, which for a 10k-entry
mapping held as Python lists costs more than the conversion, and for a string
costs nothing. The memory is one copy of the categories (plus a third for
base64), independent of the number of rows.

Categories pandas cannot hold at all -- duplicates, or a null single-key
category such as NaN -- raise instead of being given placeholder labels.
"""

__all__ = [
    "dataset_as_pandas_df",
    "dataset_from_pandas_df",
    "fastarray_to_pandas_series",
    "pandas_series_to_riptable",
]

import base64
import datetime
import json
import struct
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    # pandas is an optional dependency.
    try:
        import pandas as pd
    except ImportError:
        pass

from .. import INVALID_DICT, TypeRegister
from ..rt_dataset import Dataset
from ..rt_enum import CategoryMode
from ..rt_grouping import Grouping
from ..rt_numpy import ismember, unique

# Key under which the categorical schema is stored in DataFrame/Series attrs,
# and the version of that schema. Bump the version when the layout changes;
# readers ignore a version they do not know and fall back to a plain conversion.
ATTRS_KEY = "riptable"
_METADATA_VERSION = 1


def dataset_from_pandas_df(df, tz="UTC"):
    """
    This function is deprecated, please use riptable.Dataset.from_pandas.

    Creates a riptable Dataset from a pandas DataFrame. See
    :meth:`riptable.Dataset.from_pandas`.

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

    Create a pandas DataFrame from a riptable Dataset. See
    :meth:`riptable.Dataset.to_pandas`.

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


# ---------------------------------------------------------------------------
# Categorical schema: encoding
# ---------------------------------------------------------------------------


def _encode_plain_array(arr: np.ndarray) -> Dict[str, Any]:
    arr = np.ascontiguousarray(np.asarray(arr))
    return {"dtype": arr.dtype.str, "data": base64.b64encode(arr.tobytes()).decode("ascii")}


def _decode_plain_array(desc: Dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(desc["dtype"])
    if dtype.kind not in "biufcSU":
        # Attrs can come from a file; an object dtype here would be pointers.
        raise ValueError(f"Unsupported category dtype {dtype!r} in riptable metadata.")
    return np.frombuffer(base64.b64decode(desc["data"]), dtype=dtype).copy()


def _encode_scalar(value: Any) -> Optional[Dict[str, Any]]:
    # An invalid category may be a str, bytes, int or float (NaN included);
    # going through an array keeps both the type and the exact value, and
    # stays JSON-serialisable.
    if value is None:
        return None
    return _encode_plain_array(np.asarray([value]))


def _decode_scalar(desc: Optional[Dict[str, Any]]) -> Any:
    return None if desc is None else _decode_plain_array(desc)[0].item()


def _encode_category_array(arr, unicode: bool) -> Dict[str, Any]:
    """Describe one array of unique categories, subclass and all."""
    desc: Dict[str, Any] = {"name": getattr(arr, "_name", None)}
    if isinstance(arr, TypeRegister.Categorical):
        # A multi-key key can itself be a categorical, so this recurses.
        desc["class"] = "Categorical"
        desc["codes"] = _encode_plain_array(np.asarray(arr._fa))
        desc["categorical"] = _categorical_metadata(arr, column=None, unicode=unicode)
        return desc
    for cls in (TypeRegister.DateTimeNano, TypeRegister.TimeSpan, TypeRegister.Date, TypeRegister.DateSpan):
        if isinstance(arr, cls):
            desc["class"] = cls.__name__
            desc["display_length"] = int(arr.display_length)
            break
    else:
        desc["class"] = "FastArray"
    if isinstance(arr, TypeRegister.DateTimeNano):
        desc["from_tz"] = arr._timezone._from_tz
        desc["to_tz"] = arr._timezone._to_tz
    desc.update(_encode_plain_array(np.asarray(arr)))
    return desc


def _decode_category_array(desc: Dict[str, Any]):
    cls_name = desc["class"]
    if cls_name == "Categorical":
        codes = _decode_plain_array(desc["codes"]).view(TypeRegister.FastArray)
        arr = _rebuild_categorical(desc["categorical"], codes, selected=None)
    else:
        # view(), not FastArray(): the constructor would flip unicode to bytes.
        data = _decode_plain_array(desc).view(TypeRegister.FastArray)
        if cls_name == "FastArray":
            arr = data
        elif cls_name == "DateTimeNano":
            # The integers are UTC nanoseconds. Construct them as such, then
            # restore where they came from, so nothing is shifted.
            arr = TypeRegister.DateTimeNano(data, from_tz="GMT", to_tz=desc["to_tz"])
            arr._timezone = TypeRegister.TimeZone(from_tz=desc["from_tz"], to_tz=desc["to_tz"])
        elif cls_name in ("TimeSpan", "Date", "DateSpan"):
            arr = getattr(TypeRegister, cls_name)(data)
        else:
            raise ValueError(f"Unsupported category class {cls_name!r} in riptable metadata.")
        if "display_length" in desc:
            arr._display_length = desc["display_length"]
    if desc.get("name") is not None:
        arr.set_name(desc["name"])
    return arr


def _code_positions(data, codes: List[int]):
    """Positions of dictionary codes, and which rows were found.

    Mapping codes need not fit the code array's dtype (int16 rows, a mapping
    for 100000), and uint64 rows do not fit int64, so the dtype is chosen for
    the codes there are. Negative mappings and uint64 rows together fit no
    numpy dtype at all; that one case goes through a dict.
    """
    for dtype in (data.dtype, np.dtype(np.int64), np.dtype(np.uint64)):
        info = np.iinfo(dtype)
        if all(info.min <= code <= info.max for code in codes) and (
            len(data) == 0 or (info.min <= int(np.min(data)) and int(np.max(data)) <= info.max)
        ):
            return ismember(data.astype(dtype, copy=False), np.asarray(codes, dtype=dtype).view(TypeRegister.FastArray))
    index = {code: i for i, code in enumerate(codes)}
    positions = np.asarray([index.get(int(code), -1) for code in data], dtype=np.int64)
    return positions >= 0, positions


def _unmapped_codes(cat, mapping_codes: List[int]) -> List[int]:
    """Dictionary codes used by the rows that have no name, sorted."""
    if len(cat) == 0:
        return []
    is_mapped, _ = _code_positions(cat._fa, mapping_codes)
    if bool(np.asarray(is_mapped).all()):
        return []
    return [int(code) for code in unique(cat._fa[~np.asarray(is_mapped)])]


def _categorical_metadata(cat, column: Optional[str], unicode: bool) -> Dict[str, Any]:
    wrap = cat._categories_wrap
    desc: Dict[str, Any] = {
        "column": column,
        "mode": int(cat.category_mode),
        "base_index": cat.base_index,
        "code_dtype": cat.dtype.str,
        "ordered": bool(cat.grouping.Ordered),
        "instance_ordered": cat._ordered,
        "sorted": cat._sorted,
        "categories_ordered": bool(wrap._ordered),
        "categories_sorted": bool(wrap._sorted),
        "sort_gb": bool(cat._sort_gb),
        "sort_display": bool(cat.grouping._sort_display),
        "invalid_category": _encode_scalar(cat.invalid_category),
        "filtered_name": cat.filtered_name,
        "locked": bool(cat._locked),
        "auto_add_categories": bool(cat._auto_add_categories),
        "unicode": bool(cat._unicode),
        "pandas_unicode": bool(unicode),
        "name": getattr(cat, "_name", None),
    }
    if cat.isenum:
        int_to_str = cat.grouping._enum._int_to_str_dict
        desc["mapping"] = {
            "int_to_str": [[int(code), label] for code, label in int_to_str.items()],
            # Aliases (two IntEnum names for one code) live only here.
            "str_to_int": [[label, int(code)] for label, code in cat.grouping._enum._str_to_int_dict.items()],
            "unmapped": _unmapped_codes(cat, [int(code) for code in int_to_str]),
        }
    else:
        if cat.ismultikey:
            keys = cat.category_dict
        else:
            # category_array, not grouping.uniquedict: category_add()/remove()
            # update the former and leave the grouping uniques stale.
            keys = {next(iter(cat.grouping.uniquedict), "key_0"): cat.category_array}
        desc["keys"] = [{"name": name, "array": _encode_category_array(arr, unicode)} for name, arr in keys.items()]
        desc["category_count"] = len(next(iter(keys.values())))
    return desc


def _decode_bytes(arr: np.ndarray) -> Optional[np.ndarray]:
    """Byte strings as unicode, or None if they are not valid UTF-8."""
    try:
        return arr.astype("U")
    except (UnicodeDecodeError, UnicodeEncodeError):
        return None


def _timespan_nanoseconds(arr) -> np.ndarray:
    data = np.asarray(arr, dtype=np.float64)
    finite = np.isfinite(data)
    if bool((finite & (data != np.trunc(data))).any()) or bool((np.abs(data[finite]) >= 2**63).any()):
        raise ValueError(
            "TimeSpan values that are not whole nanoseconds within int64 range have no "
            "pandas timedelta64[ns] counterpart."
        )
    nanos = np.where(finite, data, 0).astype(np.int64)
    nanos[~finite] = np.iinfo(np.int64).min  # NaT
    return nanos


def _pandas_category_index(arr, unicode: bool, pd):
    """One array of unique categories as pandas categories, dtype and all."""
    if isinstance(arr, TypeRegister.Categorical):
        return _categorical_row_labels(arr, unicode, pd)
    data = np.asarray(arr)
    if isinstance(arr, TypeRegister.DateTimeNano):
        return pd.DatetimeIndex(data.astype(np.int64), tz="UTC").tz_convert(arr._timezone._to_tz)
    if isinstance(arr, TypeRegister.TimeSpan):
        return pd.TimedeltaIndex(_timespan_nanoseconds(arr).astype("timedelta64[ns]"))
    if isinstance(arr, (TypeRegister.Date, TypeRegister.DateSpan)):
        days = data.astype(np.int64)
        days[data == INVALID_DICT[data.dtype.num]] = np.iinfo(np.int64).min  # NaT
        if isinstance(arr, TypeRegister.Date):
            return pd.DatetimeIndex(days.astype("datetime64[D]"))
        return pd.TimedeltaIndex(days.astype("timedelta64[D]"))
    if data.dtype.char == "S" and unicode:
        decoded = _decode_bytes(data)
        if decoded is not None:
            return decoded
    return np.array(data)


def _categorical_row_labels(cat, unicode: bool, pd) -> List[Any]:
    """The pandas label of every row; used for a categorical multi-key key."""
    desc = _categorical_metadata(cat, column=None, unicode=unicode)
    categories = _exported_category_list(desc, pd)
    return [None if code == -1 else categories[code] for code in _pandas_codes(cat, desc)]


def _dictionary_labels(desc: Dict[str, Any]) -> List[Any]:
    mapping = desc["mapping"]
    labels = [label for _code, label in mapping["int_to_str"]]
    taken = set(labels)
    for code in mapping["unmapped"]:
        # Riptable's own spelling for a code with no name, made unique if a
        # real label already looks like it.
        label = f"!<{code}>"
        while label in taken:
            label += " (unmapped)"
        taken.add(label)
        labels.append(label)
    if not desc["pandas_unicode"] and all(label.isascii() for label in labels):
        return [label.encode() for label in labels]
    return labels


def _exported_categories(desc: Dict[str, Any], pd):
    """The categories ``to_pandas`` put in the DataFrame, rebuilt from the schema.

    One source of truth for both directions: the reader compares the DataFrame
    it was handed against this, so the two cannot drift apart.
    """
    if "mapping" in desc:
        return _dictionary_labels(desc)
    keys = desc["keys"]
    if len(keys) == 1:
        return _pandas_category_index(_decode_category_array(keys[0]["array"]), desc["pandas_unicode"], pd)
    columns = [
        list(_pandas_category_index(_decode_category_array(key["array"]), desc["pandas_unicode"], pd)) for key in keys
    ]
    # Tuples, not joined strings: ("a_1", "2") and ("a", "1_2") are different
    # keys, and a timestamp or a NaN stays itself. Pandas will not take a
    # MultiIndex as categories.
    return list(zip(*columns))


def _exported_category_list(desc: Dict[str, Any], pd) -> List[Any]:
    return list(_exported_categories(desc, pd))


def _category_key(value: Any) -> Any:
    """A hashable identity for a pandas category, across dtypes and copies.

    Integers may come back wider than they left, NaN is not equal to itself,
    and a timestamp may change resolution in parquet, so plain equality is
    not enough to recognise a category.
    """
    if isinstance(value, tuple):
        return ("tuple", tuple(_category_key(item) for item in value))
    if value is None:
        return ("none",)
    if isinstance(value, (bool, np.bool_)):
        return ("bool", bool(value))
    if isinstance(value, (int, np.integer)):
        return ("int", int(value))
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return ("float", "nan")
        return ("float", struct.pack(">d", 0.0 if value == 0 else value))
    if isinstance(value, (str, np.str_)):
        return ("str", str(value))
    if isinstance(value, (bytes, np.bytes_)):
        return ("bytes", bytes(value))
    if isinstance(value, np.datetime64):
        return ("nat",) if np.isnat(value) else ("datetime", int(value.astype("datetime64[ns]").astype(np.int64)), "")
    if isinstance(value, np.timedelta64):
        return ("nat",) if np.isnat(value) else ("timedelta", int(value.astype("timedelta64[ns]").astype(np.int64)))
    # pandas Timestamp / Timedelta / NaT, without importing pandas here.
    if type(value).__name__ == "NaTType":
        return ("nat",)
    if isinstance(value, datetime.datetime):
        tz = str(value.tzinfo) if value.tzinfo is not None else ""
        # pandas Timestamp.value is nanoseconds whatever its resolution.
        nanos = int(value.value) if hasattr(value, "value") else _naive_nanoseconds(value)
        return ("datetime", nanos, tz)
    if isinstance(value, datetime.timedelta):
        if hasattr(value, "value"):
            return ("timedelta", int(value.value))
        return ("timedelta", (value.days * 86400 + value.seconds) * 10**9 + value.microseconds * 1000)
    if isinstance(value, datetime.date):
        return ("date", value.isoformat())
    return ("other", type(value).__name__, repr(value))


def _naive_nanoseconds(value: datetime.datetime) -> int:
    delta = value - datetime.datetime(1970, 1, 1)
    return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000 + getattr(value, "nanosecond", 0)


def _pandas_codes(cat, desc: Dict[str, Any]) -> np.ndarray:
    """Riptable codes as pandas positions, -1 for filtered rows."""
    data = np.asarray(cat._fa)
    if "mapping" in desc:
        all_codes = [code for code, _label in desc["mapping"]["int_to_str"]] + desc["mapping"]["unmapped"]
        if len(data) == 0:
            return np.empty(0, dtype=np.int64)
        _found, positions = _code_positions(cat._fa, all_codes)
        return np.asarray(positions)
    count = desc["category_count"]
    base = desc["base_index"] or 0
    if len(data):
        low, high = int(data.min()), int(data.max())
        # Base 1 reserves 0 for filtered; base 0 has no filtered bin.
        if low < 0 or high > count - 1 + base:
            raise ValueError(
                f"Categorical codes {low}..{high} are out of range for {count} categories "
                f"with base index {base}; pandas has no category to put them in."
            )
    if data.dtype.kind == "i":
        codes = np.array(data, copy=True)
        if base:
            codes -= base
        return codes
    return data.astype(np.int64) - base


def _categorical_to_pandas(cat, column: Optional[str], unicode: bool, pd) -> Tuple[Any, Dict[str, Any]]:
    desc = _categorical_metadata(cat, column=column, unicode=unicode)
    categories = _exported_categories(desc, pd)
    if "keys" in desc and len(desc["keys"]) == 1 and bool(np.asarray(pd.isna(categories)).any()):
        raise ValueError(
            "A null single-key category (NaN, NaT or an invalid date) has no pandas counterpart: "
            "pandas categories cannot be null, and missing rows are already -1."
        )
    try:
        # ordered=False always: riptable's flag means the categories are
        # sorted, pandas' means they are an ordinal ranking.
        result = pd.Categorical.from_codes(_pandas_codes(cat, desc), categories=categories, ordered=False)
    except ValueError as exc:
        if "unique" in str(exc):
            raise ValueError(
                "Duplicate categories have no pandas counterpart: pandas categories must be unique, "
                "so two riptable categories with the same value cannot be told apart."
            ) from exc
        raise
    return result, desc


def _rebuild_categorical(desc: Dict[str, Any], codes, selected: Optional[List[int]]):
    """A categorical from its schema and riptable codes.

    ``selected`` is the exported category index behind each category the
    DataFrame still has, in DataFrame order, or None for all of them.
    """
    if "mapping" in desc:
        entries = desc["mapping"]["int_to_str"]
        if selected is not None:
            # Removing every named category leaves only unmapped codes, and a
            # dictionary categorical with no mapping cannot be constructed.
            entries = [entries[i] for i in selected if i < len(entries)] or entries
        mapping = {int(code): label for code, label in entries}
        grouping = Grouping(
            codes, mapping, ordered=desc["ordered"], sort_display=desc["sort_gb"], categorical=False, _trusted=True
        )
        cat = TypeRegister.Categorical(grouping)
        cat.grouping._enum._int_to_str_dict = dict(mapping)
        cat.grouping._enum._str_to_int_dict = {
            label: int(code) for label, code in desc["mapping"]["str_to_int"] if int(code) in mapping
        }
    else:
        categories = {}
        for key in desc["keys"]:
            arr = _decode_category_array(key["array"])
            categories[key["name"]] = arr if selected is None else arr[np.asarray(selected, dtype=np.int64)]
        grouping = Grouping(
            codes,
            categories,
            base_index=desc["base_index"],
            ordered=desc["ordered"],
            sort_display=desc["sort_gb"],
            categorical=True,
            unicode=True,
            _trusted=True,
        )
        cat = TypeRegister.Categorical(grouping)
    wrap = cat._categories_wrap
    wrap._mode = CategoryMode(desc["mode"])
    wrap._ordered = desc["categories_ordered"]
    wrap._sorted = desc["categories_sorted"]
    wrap._invalid_category = _decode_scalar(desc["invalid_category"])
    wrap._filtered_name = desc["filtered_name"]
    wrap._auto_add_categories = desc["auto_add_categories"]
    cat._ordered = desc["instance_ordered"]
    cat._sorted = desc["sorted"]
    cat._sort_gb = desc["sort_gb"]
    cat.grouping._sort_display = desc["sort_display"]
    cat._unicode = desc["unicode"]
    cat._locked = desc["locked"]
    cat._auto_add_categories = desc["auto_add_categories"]
    if desc.get("name") is not None:
        cat.set_name(desc["name"])
    return cat


def _code_array(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Codes in the original dtype, widened only if they no longer fit."""
    if len(values) and dtype.kind in "iu":
        info = np.iinfo(dtype)
        if int(values.min()) < info.min or int(values.max()) > info.max:
            dtype = np.dtype(np.int64)
    return values.astype(dtype).view(TypeRegister.FastArray)


def _categorical_from_metadata(desc: Dict[str, Any], pd_cat, pd):
    """Rebuild from a schema if it still describes this column, else None.

    Every category the DataFrame has must be one riptable exported. A subset
    in another order is fine -- that is what remove_unused_categories() and
    reorder_categories() do -- but a new category has no riptable code, base
    index or key columns to go back to.
    """
    categories = _exported_categories(desc, pd)
    # A list is multi-key tuples or dictionary labels; pd.Index() would turn
    # the tuples into a MultiIndex, slowly, only to compare them.
    unchanged = (
        list(pd_cat.categories) == categories
        if isinstance(categories, list)
        else len(categories) == len(pd_cat.categories) and pd.Index(categories).equals(pd_cat.categories)
    )
    if unchanged:
        selected = list(range(len(categories)))
    else:
        index = {_category_key(label): i for i, label in enumerate(categories)}
        selected = []
        for label in pd_cat.categories:
            found = index.get(_category_key(label))
            if found is None:
                return None
            selected.append(found)
        if len(set(selected)) != len(selected):
            return None

    positions = np.asarray(pd_cat.codes, dtype=np.int64)
    missing = positions < 0
    dtype = np.dtype(desc["code_dtype"])
    desc = dict(desc)
    if "mapping" in desc:
        all_codes = [code for code, _label in desc["mapping"]["int_to_str"]] + desc["mapping"]["unmapped"]
        codes = _dictionary_codes(positions, missing, [all_codes[i] for i in selected], all_codes, dtype)
        if codes is None:
            return None
    else:
        base = desc["base_index"] or 0
        if base == 0 and bool(missing.any()):
            # Base 0 has no filtered bin to put a pandas NA in.
            warnings.warn(
                "Missing values were introduced in pandas, so this base index 0 categorical "
                "comes back with base index 1, which can hold them.",
                UserWarning,
                stacklevel=3,
            )
            base = desc["base_index"] = 1
        values = positions + base
        values[missing] = 0
        codes = _code_array(values, dtype)
    return _rebuild_categorical(desc, codes, selected=selected)


def _dictionary_codes(positions, missing, chosen: List[int], all_codes: List[int], dtype: np.dtype):
    """Pandas positions back to dictionary codes, in the original dtype if they fit."""
    if bool(missing.any()):
        # Missing was introduced in pandas. Unmapped codes are real categories
        # here, so use the dtype's invalid -- unless the mapping claims it.
        sentinel = int(INVALID_DICT[dtype.num])
        if sentinel in all_codes:
            return None
    else:
        sentinel = 0
    needed = chosen + [sentinel]
    wide = np.dtype(np.uint64) if min(needed) >= 0 and max(needed) > np.iinfo(np.int64).max else np.dtype(np.int64)
    values = np.empty(len(positions), dtype=wide)
    if chosen:
        values[~missing] = np.asarray(chosen, dtype=wide)[positions[~missing]]
    values[missing] = sentinel
    info = np.iinfo(dtype)
    if len(values) and not (info.min <= int(values.min()) and int(values.max()) <= info.max):
        dtype = wide  # a row was given a category whose code never fitted
    return values.astype(dtype).view(TypeRegister.FastArray)


def _metadata_descriptors(attrs: Any) -> List[Dict[str, Any]]:
    if not isinstance(attrs, dict):
        return []
    meta = attrs.get(ATTRS_KEY)
    if not isinstance(meta, dict) or meta.get("version") != _METADATA_VERSION:
        return []
    descriptors = meta.get("categoricals")
    if isinstance(descriptors, str):
        try:
            descriptors = json.loads(descriptors)
        except ValueError:
            return []
    return descriptors if isinstance(descriptors, list) else []


def _categorical_from_attrs(pd_cat, name: Any, attrs: Any, pd, descriptors: Optional[List[Dict[str, Any]]] = None):
    """The schema for this column, by name first and then by its categories.

    Matching on categories is what makes a renamed column work; it is only
    used when exactly one schema fits, so two identical columns cannot swap.
    """
    candidates = _metadata_descriptors(attrs) if descriptors is None else descriptors
    candidates = [desc for desc in candidates if isinstance(desc, dict)]
    if not candidates:
        return None

    def rebuild(desc):
        try:
            return _categorical_from_metadata(desc, pd_cat, pd)
        except (KeyError, TypeError, ValueError, IndexError):
            return None

    named = [desc for desc in candidates if desc.get("column") is not None and desc.get("column") == name]
    for desc in named:
        cat = rebuild(desc)
        if cat is not None:
            return cat
    if named:
        warnings.warn(
            f"Column {name!r} no longer matches its riptable metadata (its categories changed in "
            "pandas), so it is converted as a plain pandas categorical.",
            UserWarning,
            stacklevel=3,
        )
        return None
    matches = [cat for cat in (rebuild(desc) for desc in candidates) if cat is not None]
    return matches[0] if len(matches) == 1 else None


def _attrs_for(descriptors: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {ATTRS_KEY: {"version": _METADATA_VERSION, "categoricals": json.dumps(descriptors)}}


# ---------------------------------------------------------------------------
# Pandas 3 dtypes -> riptable
# ---------------------------------------------------------------------------


def _riptable_timezone(name: str, fallback: str) -> str:
    try:
        return TypeRegister.TimeZone.normalize_tz_to_tzdb_name(name)
    except ValueError:
        warnings.warn(
            f"Timezone {name!r} is not one riptable knows, so the timestamps are kept as UTC "
            f"nanoseconds and displayed in {fallback!r}.",
            UserWarning,
            stacklevel=3,
        )
        return fallback


def _nanoseconds(array) -> np.ndarray:
    # Pandas 3 no longer forces ns -- date_range() defaults to us -- so the
    # resolution has to be converted, not assumed. Out-of-range values raise
    # here instead of wrapping. asi8 is a view; copy it.
    return np.array(array.as_unit("ns").asi8, dtype=np.int64)


def _datetime_nano(array, fallback_tz: str):
    tz = getattr(array, "tz", None)
    name = _riptable_timezone(str(tz), fallback_tz) if tz is not None else fallback_tz
    return TypeRegister.DateTimeNano(_nanoseconds(array), from_tz="UTC", to_tz=name)


def _timespan(array):
    nanos = _nanoseconds(array)
    data = nanos.astype(np.float64)
    data[nanos == np.iinfo(np.int64).min] = np.nan
    return TypeRegister.TimeSpan(data)


def _string_array(values: np.ndarray, missing: np.ndarray, unicode: bool):
    """Object strings/bytes with None for missing, as a fixed-width array."""
    values = np.array(values, dtype=object, copy=True)
    if len(values) == 0:
        return np.empty(0, dtype="<U1" if unicode else "S1").view(TypeRegister.FastArray)
    present = values[~missing]
    if len(present) and isinstance(present[0], (bytes, np.bytes_)):
        values[missing] = b""
        result = np.asarray(values, dtype="S")
        if unicode:
            decoded = _decode_bytes(result)
            result = result if decoded is None else decoded
        return result.view(TypeRegister.FastArray)
    # Missing is riptable's invalid "", not the literals "nan" or "<NA>" that
    # casting a pandas 3 str column straight to bytes produces.
    values[missing] = ""
    values = np.asarray([item if isinstance(item, str) else str(item) for item in values], dtype=object)
    if not unicode:
        try:
            return np.asarray(values, dtype="S").view(TypeRegister.FastArray)
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return np.asarray(values, dtype="U").view(TypeRegister.FastArray)


def _array_from_values(values: List[Any], unicode: bool, tz: str, pd):
    """A column of Python objects, as found inside tuple categories."""
    missing = np.asarray([item is None or type(item).__name__ == "NaTType" for item in values])
    present = [item for item, gone in zip(values, missing) if not gone]
    if not present:
        return _string_array(np.asarray(values, dtype=object), missing, unicode)
    first = present[0]
    if isinstance(first, datetime.datetime):
        return _datetime_nano(pd.DatetimeIndex(values).array, tz)
    if isinstance(first, datetime.timedelta):
        return _timespan(pd.TimedeltaIndex(values).array)
    if isinstance(first, datetime.date):
        days = np.asarray(
            [0 if gone else (item - datetime.date(1970, 1, 1)).days for item, gone in zip(values, missing)],
            dtype=np.int32,
        )
        days[missing] = INVALID_DICT[np.dtype(np.int32).num]
        return TypeRegister.Date(days)
    if isinstance(first, (str, bytes, np.str_, np.bytes_)):
        return _string_array(np.asarray(values, dtype=object), missing, unicode)
    if isinstance(first, (bool, np.bool_)) and not bool(missing.any()):
        return np.asarray(values, dtype=bool).view(TypeRegister.FastArray)
    if all(isinstance(item, (int, np.integer)) and not isinstance(item, (bool, np.bool_)) for item in present):
        dtype = np.result_type(*[np.asarray(item) for item in present]) if present else np.dtype(np.int64)
        data = np.asarray([0 if gone else item for item, gone in zip(values, missing)], dtype=dtype)
        if bool(missing.any()):
            data[missing] = INVALID_DICT[dtype.num]
        return data.view(TypeRegister.FastArray)
    dtype = np.result_type(*[np.asarray(item) for item in present])
    if dtype.kind == "b":  # bools with a missing value
        dtype = np.dtype(np.float64)
    data = np.asarray([np.nan if gone else item for item, gone in zip(values, missing)], dtype=dtype)
    return data.view(TypeRegister.FastArray)


def _array_from_pandas_index(index, unicode: bool, tz: str, pd):
    """Categories, which pandas guarantees are unique and non-null."""
    if isinstance(index, pd.DatetimeIndex):
        return _datetime_nano(index.array, tz)
    if isinstance(index, pd.TimedeltaIndex):
        return _timespan(index.array)
    if isinstance(index, (pd.PeriodIndex, pd.IntervalIndex)):
        # No riptable counterpart; the label is what a cut() category means.
        return _string_array(
            np.asarray([str(item) for item in index], dtype=object), np.zeros(len(index), bool), unicode
        )
    dtype = index.dtype
    if isinstance(dtype, np.dtype) and dtype.kind not in "OU":
        return np.array(np.asarray(index)).view(TypeRegister.FastArray)
    if isinstance(dtype, np.dtype) and dtype.kind == "U" and unicode:
        return np.array(np.asarray(index)).view(TypeRegister.FastArray)
    values = index.to_numpy(dtype=object, na_value=None)
    if len(values) and isinstance(values[0], (str, bytes, np.str_, np.bytes_)):
        return _string_array(values, np.zeros(len(values), bool), unicode)
    if hasattr(dtype, "numpy_dtype"):
        return np.array(index.to_numpy(dtype=dtype.numpy_dtype)).view(TypeRegister.FastArray)
    return _array_from_values(list(values), unicode, tz, pd)


def _warn_if_ordered(pd_cat) -> None:
    if not pd_cat.ordered:
        return
    categories = list(pd_cat.categories)
    try:
        sorted_categories = sorted(categories)
    except TypeError:
        sorted_categories = None
    if sorted_categories != categories:
        warnings.warn(
            "This pandas categorical is ordered, and its ranking is not the sorted order of its "
            "categories. Riptable has no ordinal ranking -- its `ordered` means the categories are "
            "sorted -- so the ranking is lost; the categories and codes are kept as they are.",
            UserWarning,
            stacklevel=3,
        )


def categorical_from_pandas(
    pd_cat, unicode: bool = False, tz: str = "UTC", dtype=None, invalid=None, filter=None, sort_gb: bool = False
):
    """A plain ``pandas.Categorical`` as a riptable one, with no schema to go on.

    Base index 1, because pandas -1 is the filtered bin. Tuple categories
    become a multi-key categorical, which is what they describe.
    """
    import pandas as pd

    _warn_if_ordered(pd_cat)
    positions = np.asarray(pd_cat.codes, dtype=np.int64)
    values = positions + 1
    values[positions < 0] = 0
    if filter is not None:
        values[~np.asarray(filter, dtype=bool)] = 0
    if dtype is None:
        from ..rt_enum import int_dtype_from_len

        dtype = int_dtype_from_len(len(pd_cat.categories))
    codes = _code_array(values, np.dtype(dtype))

    categories = pd_cat.categories
    labels = list(categories)
    if labels and all(isinstance(label, tuple) for label in labels) and len({len(label) for label in labels}) == 1:
        keys = {
            f"key_{i}": _array_from_values([label[i] for label in labels], unicode, tz, pd)
            for i in range(len(labels[0]))
        }
        grouping = Grouping(codes, keys, base_index=1, categorical=True, unicode=True, _trusted=True)
        cat = TypeRegister.Categorical(grouping)
    else:
        cat = TypeRegister.Categorical(codes, _array_from_pandas_index(categories, unicode, tz, pd), base_index=1)
    if invalid is not None:
        cat._categories_wrap._invalid_category = invalid
    if sort_gb:
        cat._sort_gb = True
        cat.grouping._sort_display = not cat.ordered
    return cat


def pandas_series_to_riptable(
    series: Union["pd.Series", "pd.Categorical"],
    tz: str = "UTC",
    unicode: bool = False,
    _descriptors: Optional[List[Dict[str, Any]]] = None,
) -> TypeRegister.FastArray:
    """One pandas column as a riptable array.

    A categorical with riptable metadata in its attrs comes back as the
    categorical it was; see the module docstring.
    """
    import pandas as pd

    if isinstance(series, pd.Categorical):
        return categorical_from_pandas(series, unicode=unicode, tz=tz)

    dtype = series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        pd_cat = series.array
        cat = _categorical_from_attrs(pd_cat, series.name, series.attrs, pd, _descriptors)
        if cat is None:
            cat = categorical_from_pandas(pd_cat, unicode=unicode, tz=tz)
        if series.name is not None:
            cat.set_name(series.name)
        return cat
    if dtype.kind == "M":
        return _datetime_nano(series.array, tz)
    if dtype.kind == "m":
        return _timespan(series.array)
    if isinstance(dtype, pd.PeriodDtype) or isinstance(dtype, pd.IntervalDtype):
        values = np.asarray([str(item) for item in series], dtype=object)
        return _string_array(values, np.asarray(series.isna()), unicode)
    if isinstance(dtype, pd.BooleanDtype):
        if bool(series.isna().any()):
            raise ValueError(
                "Riptable boolean arrays do not support an invalid value, so they cannot be "
                "created from a pandas boolean column containing <NA>. Convert it to a "
                "categorical or a nullable integer first."
            )
        return np.array(series.to_numpy(dtype=bool)).view(TypeRegister.FastArray)
    if hasattr(dtype, "numpy_dtype") and dtype.kind in "iu":
        # Nullable integers: <NA> is riptable's invalid for that dtype.
        sentinel = INVALID_DICT[dtype.numpy_dtype.num]
        return np.array(series.fillna(sentinel).to_numpy(dtype=dtype.numpy_dtype)).view(TypeRegister.FastArray)
    if hasattr(dtype, "numpy_dtype") and dtype.kind == "f":
        return np.array(series.to_numpy(dtype=dtype.numpy_dtype, na_value=np.nan)).view(TypeRegister.FastArray)
    if dtype.kind == "O" or isinstance(dtype, pd.StringDtype):
        missing = np.asarray(series.isna())
        values = series.to_numpy(dtype=object, na_value=None)
        present = values[~missing]
        if len(present) and isinstance(present[0], (bool, np.bool_)) and not bool(missing.any()):
            return np.asarray(values, dtype=bool).view(TypeRegister.FastArray)
        if len(present) and isinstance(present[0], (int, float, bool, np.number, np.bool_)):
            # An object column of numbers (or bools) probably has a NaN in it.
            data = np.asarray([np.nan if gone else item for item, gone in zip(values, missing)], dtype=np.float64)
            return data.view(TypeRegister.FastArray)
        if len(present) and isinstance(present[0], (datetime.datetime, datetime.timedelta, datetime.date)):
            return _array_from_values(list(values), unicode, tz, pd)
        return _string_array(values, missing, unicode)
    result = np.array(series.to_numpy())
    if unicode and result.dtype.char == "S":
        decoded = _decode_bytes(result)
        result = result if decoded is None else decoded
    return result.view(TypeRegister.FastArray)


def _series_to_pandas(arr, column: Optional[str], unicode: bool, use_nullable: bool, pd):
    """One riptable column as a Series, plus its categorical schema if it has one."""
    descriptor = None
    if isinstance(arr, TypeRegister.Categorical):
        pd_cat, descriptor = _categorical_to_pandas(arr, column, unicode, pd)
        out = pd.Series(pd_cat)
    elif isinstance(arr, TypeRegister.DateTimeNano):
        out = pd.Series(pd.DatetimeIndex(np.asarray(arr).astype(np.int64), tz="UTC").tz_convert(arr._timezone._to_tz))
    elif isinstance(arr, TypeRegister.TimeSpan):
        out = pd.Series(pd.TimedeltaIndex(_timespan_nanoseconds(arr).astype("timedelta64[ns]")))
    # Date and DateSpan stay integer days: pandas would give them back as
    # timestamps and timedeltas, not as dates.
    elif use_nullable and np.issubdtype(arr.dtype, np.integer):
        is_invalid = np.asarray(arr) == INVALID_DICT[arr.dtype.num]
        out = pd.Series(pd.arrays.IntegerArray(np.array(arr), mask=is_invalid))
    elif unicode and arr.dtype.char == "S":
        decoded = _decode_bytes(np.asarray(arr))
        out = pd.Series(np.asarray(arr) if decoded is None else decoded)
    else:
        out = pd.Series(np.array(arr))
    out.name = column if column is not None else getattr(arr, "_name", None)
    return out, descriptor


def fastarray_to_pandas_series(
    arr: Union[TypeRegister.FastArray, TypeRegister.Categorical], unicode: bool = True, use_nullable: bool = True
) -> "pd.Series":
    """A riptable array as a pandas Series.

    A categorical carries its schema in ``Series.attrs``, so
    :func:`pandas_series_to_riptable` can give it back unchanged.
    """
    import pandas as pd

    out, descriptor = _series_to_pandas(arr, getattr(arr, "_name", None), unicode, use_nullable, pd)
    if descriptor is not None:
        out.attrs.update(_attrs_for([descriptor]))
    return out


def dataset_to_pandas(ds, unicode: bool = True, use_nullable: bool = True) -> "pd.DataFrame":
    import pandas as pd

    columns = {}
    descriptors = []
    for key, col in ds.items():
        columns[key], descriptor = _series_to_pandas(col, key, unicode, use_nullable, pd)
        if descriptor is not None:
            descriptors.append(descriptor)
    df = pd.DataFrame(columns)
    if descriptors:
        df.attrs.update(_attrs_for(descriptors))
    return df


def dataset_from_pandas(df, tz: str = "UTC") -> Dict[str, Any]:
    """Columns of a DataFrame, reading the categorical schema from its attrs."""
    descriptors = _metadata_descriptors(df.attrs)
    columns = list(df.columns)
    # A schema whose column is still here belongs to that column, so it is not
    # a candidate for a renamed one.
    return {
        key: pandas_series_to_riptable(
            df.iloc[:, i],
            tz=tz,
            _descriptors=[
                desc for desc in descriptors if desc.get("column") == key or desc.get("column") not in columns
            ],
        )
        for i, key in enumerate(columns)
    }

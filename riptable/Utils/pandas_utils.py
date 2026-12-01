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
from typing import TYPE_CHECKING, Union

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

# Keys used to preserve riptable Categorical metadata across pandas roundtrips.
# Pandas has fewer categorical concepts than riptable (only single-key list modes),
# so Dictionary / IntEnum / MultiKey modes plus base_index / ordered would otherwise
# be lost. We stash the info needed to reconstruct the original mode in
# DataFrame.attrs (per-column dict) and Series.attrs (single column) so that
# ``riptable -> pandas -> riptable`` preserves categoricals.
_RIPTABLE_CATEGORICAL_SER_KEY = "__riptable_categorical__"
_RIPTABLE_CATEGORICALS_DF_KEY = "__riptable_categoricals__"

# Multiplier to convert datetime/timedelta units to nanoseconds (pandas 3 default
# is us/ms/s, riptable DateTimeNano/TimeSpan are always ns).
_UNIT_TO_NS = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}


def _to_numpy(arr):
    """Convert pandas ExtensionArray / Index to numpy, handling pandas 3 StringArray."""
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "to_numpy"):
        try:
            return arr.to_numpy()
        except Exception:
            pass
    try:
        return np.asarray(arr)
    except Exception:
        return arr


def _datetime_series_to_ns(series):
    """
    Convert a pandas datetime Series (any unit s/ms/us/ns, naive or tz-aware)
    to int64 nanoseconds since epoch, preserving NaT as iNaT.

    Pandas 2 was always ns; pandas 3 defaults to us (and supports s/ms/us/ns).
    ``np.asarray(series, dtype='i8')`` returns values in the series' own unit,
    which riptable would misinterpret as ns (giving 1970 dates). Converting via
    ``.values.astype('datetime64[ns]')`` handles the scaling and NaT correctly.
    """
    import pandas as pd

    try:
        # tz-aware: convert to UTC first, then to ns.
        if hasattr(series.dtype, "tz") and series.dtype.tz is not None:
            # dt.tz_convert preserves NaT; .values is datetime64[unit] naive UTC.
            vals = series.dt.tz_convert("UTC").values
            return vals.astype("datetime64[ns]").astype("i8")
        else:
            return series.values.astype("datetime64[ns]").astype("i8")
    except Exception:
        # Fallback: old behavior (assumes ns). May be wrong for non-ns units
        # but better than crashing; callers can still proceed.
        return np.asarray(series, dtype="i8")


def _timedelta_series_to_ns(series):
    """
    Convert a pandas timedelta Series (any unit) to int64 nanoseconds,
    preserving NaT as iNaT. See _datetime_series_to_ns for rationale.
    """
    try:
        return series.values.astype("timedelta64[ns]").astype("i8")
    except Exception:
        return np.asarray(series, dtype="i8")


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


def _get_categorical_metadata(cat) -> dict:
    """
    Build a small dict describing a riptable Categorical so it can be
    reconstructed after a pandas roundtrip.

    Pandas only has single-key list categoricals (string/numeric). Dictionary,
    IntEnum and MultiKey modes plus base_index/ordered would otherwise be lost.
    The dict is stored in DataFrame.attrs / Series.attrs (in-memory only) and
    read back in pandas_series_to_riptable / Dataset.from_pandas.

    Only lightweight info is stored (mode, base_index, ordered, mapping /
    category_dict, singlekey categories for new-value detection). No row data
    (codes) is stored; reconstruction derives codes from the pandas data so
    filtering (subsets) still preserves the mode.
    """
    try:
        mode = int(cat.category_mode)
    except Exception:
        mode = int(CategoryMode.Default)
    try:
        base_index = cat.base_index
    except Exception:
        base_index = 1
    try:
        ordered = bool(cat.ordered)
    except Exception:
        ordered = False

    meta = {"mode": mode, "base_index": base_index, "ordered": ordered}

    # Single-key list modes need nothing else; pandas codes/cats + base_index/
    # ordered are sufficient to rebuild. Store original category dtype so S vs U
    # (and int/float widths) can be preserved.
    if mode in (int(CategoryMode.Default), int(CategoryMode.StringArray), int(CategoryMode.NumericArray)):
        try:
            carr = cat.category_array
            meta["category_dtype"] = str(carr.dtype)
        except Exception:
            pass
        return meta

    if mode in (int(CategoryMode.Dictionary), int(CategoryMode.IntEnum)):
        # Store int->str mapping for reverse lookup (pandas strings -> orig ints).
        try:
            mapping = dict(cat.category_mapping)
            # Ensure keys are plain ints and values plain strs for attrs safety.
            meta["mapping"] = {int(k): str(v) for k, v in mapping.items()}
        except Exception:
            pass
        # For IntEnum, also try to keep the enum class so we can rebuild true
        # IntEnum mode rather than falling back to Dictionary.
        if mode == int(CategoryMode.IntEnum):
            enum_cls = _try_get_enum_class(cat)
            if enum_cls is not None:
                meta["enum_class"] = enum_cls
        # Store singlekey categories (strings used in pandas) to detect new
        # values added in pandas that are not in the original mapping.
        try:
            sk = cat.as_singlekey()
            sk_cats = _to_numpy(sk.category_array)
            # Normalize to plain python strs for comparison (U vs S insensitive).
            meta["singlekey_categories"] = [str(x) if isinstance(x, (bytes, str, np.generic)) else x for x in list(sk_cats)]
            # bytes need decode for comparison with pandas U strings.
            meta["singlekey_categories"] = [
                c.decode() if isinstance(c, bytes) else str(c) if isinstance(c, np.generic) else c
                for c in meta["singlekey_categories"]
            ]
        except Exception:
            pass
        return meta

    if mode == int(CategoryMode.MultiKey):
        # Store multikey category dict (each key's categories) with original dtypes,
        # plus singlekey combined categories to detect new values.
        try:
            cdict = cat.category_dict
            stored = {}
            for k, v in cdict.items():
                arr = _to_numpy(v)
                # Keep as numpy array to preserve S/U/int dtypes for Grouping rebuild.
                stored[k] = np.asarray(arr)
            meta["category_dict"] = stored
            meta["col_names"] = list(cdict.keys())
        except Exception:
            pass
        try:
            sk = cat.as_singlekey()
            sk_cats = _to_numpy(sk.category_array)
            meta["singlekey_categories"] = [
                c.decode() if isinstance(c, bytes) else str(c) if isinstance(c, (str, np.generic)) else c
                for c in list(sk_cats)
            ]
        except Exception:
            pass
        return meta

    return meta


def _try_get_enum_class(cat):
    """
    Best-effort retrieval of the IntEnum class used to build a Categorical.
    Categorical stores only the mapping dicts, not the class, so this usually
    returns None unless the Categorical happens to carry the class. Callers
    should fall back to Dictionary mode when None.
    """
    # Common places an enum class could be attached; none are guaranteed.
    for attr in ("_enum_class", "enum_class", "_intenum", "_enum"):
        try:
            obj = getattr(cat, attr, None)
            if obj is not None:
                # GroupingEnum holds dicts, not the class; skip those.
                import enum as _enum_mod

                if isinstance(obj, type) and issubclass(obj, _enum_mod.IntEnum):
                    return obj
        except Exception:
            continue
    try:
        grouping = getattr(cat, "_grouping", None)
        if grouping is not None:
            genum = getattr(grouping, "_enum", None)
            if genum is not None:
                # GroupingEnum does not retain the original IntEnum class.
                pass
    except Exception:
        pass
    return None


def _pandas_categorical_parts(cat_accessor):
    """Return (codes ndarray int, categories ndarray) from pandas cat accessor, handling pandas 3."""
    codes = cat_accessor.codes
    categories = cat_accessor.categories
    codes = _to_numpy(codes)
    categories = _to_numpy(categories)
    codes = np.asarray(codes)
    categories = np.asarray(categories)
    return codes, categories


def _reconstruct_singlekey(pandas_codes, pandas_cats, base_index, ordered, category_dtype=None):
    """Rebuild a single-key Categorical preserving base_index/ordered/dtype."""
    import pandas as pd  # noqa: F401 (kept for symmetry, pandas already imported by caller)

    # Normalize categories to original dtype when possible (S vs U, int widths).
    cats = pandas_cats
    if category_dtype is not None:
        try:
            target = np.dtype(category_dtype)
            # Only cast when safe (same kind or S<->U strings). Avoid truncating ints.
            if target.char in "SU" and cats.dtype.char in "SUO":
                # Use S if original was S, else U.
                if target.char == "S":
                    # Encode U strings to S; fallback to original if fails (e.g., non-ascii).
                    try:
                        cats = np.asarray(cats).astype("S")
                    except Exception:
                        pass
                else:
                    try:
                        # If original was U but pandas gave S (unicode=False path), decode.
                        if cats.dtype.char == "S":
                            cats = np.asarray(cats).astype("U")
                    except Exception:
                        pass
            elif target.char in "biufc" and cats.dtype.char in "biufc":
                # Preserve int/float width when pandas widened (e.g., int32 -> int64).
                try:
                    # Only narrow if all values fit; otherwise keep pandas dtype.
                    if np.can_cast(cats.dtype, target, casting="safe") or (
                        np.asarray(cats) == np.asarray(cats).astype(target)
                    ).all():
                        cats = np.asarray(cats).astype(target)
                except Exception:
                    pass
        except Exception:
            pass

    if base_index == 0:
        # Base-0 has no Filtered; pandas should have no -1. If -1 appears (user
        # introduced NaN), fall back to base-1 to represent it as Filtered.
        if (pandas_codes == -1).any():
            codes = pandas_codes + 1  # -1 -> 0 Filtered
            return TypeRegister.Categorical(codes, cats, base_index=1, ordered=ordered)
        return TypeRegister.Categorical(np.asarray(pandas_codes), cats, base_index=0, ordered=ordered)
    else:
        # Base-1 (or None treated as 1 for singlekey): -1 (NaN) -> 0 Filtered.
        codes = np.asarray(pandas_codes) + 1
        return TypeRegister.Categorical(codes, cats, ordered=ordered)


def _reconstruct_dictionary(pandas_codes, pandas_cats, mapping, enum_class=None):
    """
    Rebuild Dictionary/IntEnum Categorical from pandas singlekey representation
    via reverse mapping (pandas strings -> original ints). Returns None if pandas
    contains values not in the original mapping (new values), signalling fallback
    to singlekey.
    """
    if not mapping:
        return None
    # Reverse: str -> int. Mapping values are strs; pandas cats are strs (U).
    # Normalize both sides to plain python str for comparison (bytes decode).
    rev = {}
    for k, v in mapping.items():
        key = v.decode() if isinstance(v, bytes) else str(v)
        rev[key] = int(k)

    # pandas_cats may be S/U/object/numeric; normalize to str for lookup, but
    # keep original mapping for numeric categories? Dictionary mappings are
    # always int->str, so pandas cats should be strings.
    pcats_norm = []
    for c in list(pandas_cats):
        if isinstance(c, bytes):
            pcats_norm.append(c.decode())
        elif isinstance(c, np.generic):
            try:
                pcats_norm.append(c.item() if c.dtype.char not in "SUO" else str(c))
            except Exception:
                pcats_norm.append(str(c))
        else:
            pcats_norm.append(c if isinstance(c, str) else str(c))

    # Detect new values not in original mapping.
    for c in pcats_norm:
        # NaN in categories should not happen (NaN is codes -1, not a category),
        # but guard anyway.
        try:
            import math

            if isinstance(c, float) and math.isnan(c):
                continue
        except Exception:
            pass
        if c not in rev:
            return None

    # Map each row's pandas string to original int.
    # pandas_codes: 0-based, -1 for NaN.
    orig_codes = np.empty(len(pandas_codes), dtype=np.int64)
    # Choose an invalid sentinel for NaN (not in mapping keys).
    keys = set(int(k) for k in mapping.keys())
    invalid_code = None
    for cand in [0, -1, min(keys, default=0) - 1, max(keys, default=0) + 1]:
        if cand not in keys:
            invalid_code = cand
            break
    if invalid_code is None:
        invalid_code = -999999

    for i, pc in enumerate(pandas_codes):
        if pc == -1:
            orig_codes[i] = invalid_code
        else:
            try:
                s = pcats_norm[int(pc)]
            except Exception:
                return None
            if s not in rev:
                return None
            orig_codes[i] = rev[s]

    # Widen/narrow codes dtype appropriately via Categorical constructor.
    if enum_class is not None:
        try:
            return TypeRegister.Categorical(orig_codes, enum_class)
        except Exception:
            pass
    try:
        return TypeRegister.Categorical(orig_codes, dict(mapping))
    except Exception:
        return None


def _reconstruct_multikey(pandas_codes, pandas_cats, category_dict, base_index, ordered):
    """
    Rebuild MultiKey Categorical from pandas singlekey codes + stored multikey
    category_dict. pandas_codes are 0-based singlekey codes (-1 for NaN);
    for MultiKey, singlekey _fa == original _fa, so new_fa = pandas_codes+1
    recovers original codes (0 Filtered preserved). Returns None if pandas
    contains new combined values not in the original singlekey categories
    (detected via pandas_cats vs stored singlekey categories by caller).
    """
    if not category_dict:
        return None
    try:
        from ..rt_grouping import Grouping
    except Exception:
        return None
    try:
        new_fa = np.asarray(pandas_codes) + 1  # -1 -> 0 Filtered
        # category_dict: dict name -> numpy array (preserving S/U/int dtypes).
        cats = {k: np.asarray(v) for k, v in category_dict.items()}
        grp = Grouping(
            new_fa,
            cats,
            base_index=base_index if base_index in (0, 1) else 1,
            ordered=ordered,
            categorical=True,
            _trusted=True,
        )
        return TypeRegister.Categorical(grp)
    except Exception:
        return None


def _try_reconstruct_categorical(pandas_codes, pandas_cats, pandas_ordered, meta):
    """
    Attempt to reconstruct the original Categorical mode from pandas data + metadata.
    Returns Categorical on success, None to fall back to default singlekey conversion.
    """
    if not isinstance(meta, dict) or "mode" not in meta:
        return None
    try:
        mode = int(meta["mode"])
    except Exception:
        return None
    base_index = meta.get("base_index", 1)
    ordered = bool(meta.get("ordered", pandas_ordered))

    # Single-key list modes: preserve base_index/ordered/dtype.
    if mode in (int(CategoryMode.Default), int(CategoryMode.StringArray), int(CategoryMode.NumericArray)):
        try:
            return _reconstruct_singlekey(pandas_codes, pandas_cats, base_index, ordered, meta.get("category_dtype"))
        except Exception:
            return None

    if mode in (int(CategoryMode.Dictionary), int(CategoryMode.IntEnum)):
        mapping = meta.get("mapping")
        if not mapping:
            return None
        # Detect new values: pandas cats must all be in mapping values.
        try:
            map_vals = set(v.decode() if isinstance(v, bytes) else str(v) for v in mapping.values())
            pcats = [c.decode() if isinstance(c, bytes) else str(c) if isinstance(c, (str, np.generic, bytes)) else c for c in list(pandas_cats)]
            # Allow NaN? Categories should not contain NaN; codes -1 represent NaN.
            for c in pcats:
                # Numeric categories for Dictionary? Dictionary is always int->str, so cats are strs.
                if c not in map_vals:
                    return None
        except Exception:
            return None
        try:
            return _reconstruct_dictionary(pandas_codes, pandas_cats, mapping, meta.get("enum_class"))
        except Exception:
            return None

    if mode == int(CategoryMode.MultiKey):
        # Detect new combined values: pandas cats must be subset of stored singlekey cats.
        try:
            stored_sks = meta.get("singlekey_categories")
            if stored_sks is not None:
                stored_set = set(stored_sks)
                pcats = [c.decode() if isinstance(c, bytes) else str(c) if isinstance(c, (str, np.generic)) else c for c in list(pandas_cats)]
                for c in pcats:
                    if c not in stored_set:
                        return None
            return _reconstruct_multikey(pandas_codes, pandas_cats, meta.get("category_dict"), base_index, ordered)
        except Exception:
            return None

    return None


def pandas_series_to_riptable(series: Union["pd.Series", "pd.Categorical"], tz: str = "UTC") -> TypeRegister.FastArray:
    import pandas as pd

    # If this Series carries riptable categorical metadata (from a prior
    # to_pandas), try to preserve the original mode.
    _meta = None
    try:
        if isinstance(series, pd.Series) and hasattr(series, "attrs"):
            _meta = series.attrs.get(_RIPTABLE_CATEGORICAL_SER_KEY)
    except Exception:
        _meta = None

    dtype = series.dtype
    dtype_kind = dtype.kind
    if hasattr(pd, "CategoricalDtype"):
        iscat = isinstance(dtype, pd.CategoricalDtype)
    else:
        iscat = dtype.num == 100

    iscat = iscat or isinstance(series, pd.Categorical)

    if iscat:
        if isinstance(series, pd.Categorical):
            # Direct Categorical has no attrs; use codes/categories directly.
            codes, categories = _pandas_categorical_parts(series)
            pandas_ordered = bool(getattr(series, "ordered", False))
            # No metadata available for bare Categorical; default singlekey.
            return TypeRegister.Categorical(codes + 1, categories=categories)
        else:
            cat = series.cat
            codes, categories = _pandas_categorical_parts(cat)
            pandas_ordered = bool(getattr(cat, "ordered", False))
            if _meta is not None:
                rebuilt = _try_reconstruct_categorical(codes, categories, pandas_ordered, _meta)
                if rebuilt is not None:
                    # Preserve name.
                    try:
                        rebuilt._name = series.name
                    except Exception:
                        pass
                    return rebuilt
            # Fallback: default singlekey (base-1). Preserve ordered when possible.
            try:
                return TypeRegister.Categorical(codes + 1, categories=categories, ordered=pandas_ordered)
            except Exception:
                return TypeRegister.Categorical(codes + 1, categories=categories)
    elif hasattr(pd, "Int8Dtype") and isinstance(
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
        return TypeRegister.FastArray(series.fillna(sentinel), dtype=dtype.numpy_dtype)
    elif dtype_kind == "M":
        try:
            _tz = str(dtype.tz)
        except AttributeError:
            _tz = tz
        # Pandas 3 may be s/ms/us (not ns); convert to ns for DateTimeNano.
        return TypeRegister.DateTimeNano(_datetime_series_to_ns(series), from_tz="UTC", to_tz=_tz)
    elif dtype_kind == "m":
        # Pandas 3 may be s/ms/us (not ns); convert to ns for TimeSpan.
        arr = TypeRegister.FastArray(_timedelta_series_to_ns(series))
        arr = TypeRegister.TimeSpan(arr)
        arr[arr == pd.NaT.value] = arr.inv
        return arr
    elif dtype_kind == "O":
        if len(series) > 0:
            notnull = np.where(series.notnull())[0]
            all_null = len(notnull) == 0
            first_element = np.nan if all_null else series.iloc[notnull[0]]
            if isinstance(first_element, (int, float, np.number)):
                # An object array with number (int or float) in it probably means there is
                # NaN in it so convert to float64.
                new_col = np.asarray(series, dtype="f8")
            else:
                try:
                    new_col = np.asarray(series, dtype="S")
                except UnicodeEncodeError:
                    new_col = np.asarray(series, dtype="U")
        else:
            new_col = np.asarray(series, dtype="S")
        return TypeRegister.FastArray(new_col)
    else:
        return TypeRegister.FastArray(series)


def fastarray_to_pandas_series(
    arr: Union[TypeRegister.FastArray, TypeRegister.Categorical], unicode: bool = True, use_nullable: bool = True
) -> "pd.Series":
    import pandas as pd

    def _to_unicode_if_string(arr):
        if arr.dtype.char == "S":
            arr = arr.astype("U")
        return arr

    dtype = arr.dtype
    if isinstance(arr, TypeRegister.Categorical):
        # Stash original metadata for roundtrip preservation before converting
        # lossy modes to singlekey. Pandas only understands single-key list modes.
        orig_cat = arr
        orig_meta = _get_categorical_metadata(orig_cat)

        if arr.category_mode in (CategoryMode.Default, CategoryMode.StringArray, CategoryMode.NumericArray):
            pass  # already compatible with pandas; no special handling needed
        elif arr.category_mode in (CategoryMode.Dictionary, CategoryMode.MultiKey, CategoryMode.IntEnum):
            # Pandas does not have a notion of a IntEnum, Dictionary, and Multikey category mode.
            # Encode dictionary codes to a monotonically increasing sequence and construct
            # pandas Categorical as if it was a string or numeric array category mode.
            # Original mode is preserved in attrs for roundtrip (see _get_categorical_metadata).
            old_category_mode = arr.category_mode
            arr = arr.as_singlekey()
            warnings.warn(
                f"Series  converted from {repr(CategoryMode(old_category_mode))} to {repr(CategoryMode(arr.category_mode))}.",
                stacklevel=2,
            )
        else:
            raise NotImplementedError(
                f"Dataset.to_pandas: Unhandled category mode {repr(CategoryMode(arr.category_mode))}"
            )

        base_index = 0 if arr.base_index is None else arr.base_index
        codes = np.asarray(arr) - base_index
        categories = _to_unicode_if_string(arr.category_array) if unicode else arr.category_array
        # NOTE: Do not pass ordered here; keep pandas unordered (historical behavior)
        # so that df == df2 comparisons in existing tests (ordered vs unordered)
        # keep working on pandas 3 (which is stricter about ordered mismatches).
        # Ordered is still preserved for riptable roundtrip via orig_meta.
        out = pd.Series(pd.Categorical.from_codes(codes, categories=categories))
        # Attach original metadata for roundtrip (Series.attrs survives direct
        # Series roundtrip; Dataset.to_pandas also copies it to DataFrame.attrs
        # since DataFrame dict ctor drops Series.attrs).
        try:
            out.attrs[_RIPTABLE_CATEGORICAL_SER_KEY] = orig_meta
        except Exception:
            pass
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
        # NOTE: not all versions of pandas have pd.arrays
        if hasattr(pd, "arrays"):
            arr = pd.arrays.IntegerArray(np.array(arr), mask=is_invalid)
        else:
            arr = np.array(arr)
        out = pd.Series(arr)
    elif unicode and arr.dtype.char == "S":
        out = pd.Series(arr.astype("U"))
    else:
        out = pd.Series(arr)

    out.name = getattr(arr, "_name", None)
    return out

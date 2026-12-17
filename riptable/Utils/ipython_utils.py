"""Custom IPython attribute completion: container keys first, in order.

This module has side effects on import. If ``DisplayOptions.CUSTOM_COMPLETION``
is True then this will disable IPython Jedi and register the completer below.

There used to be a monkey-patched copy of ``IPCompleter._complete`` here,
taken from IPython 7.10, because neither custom-completion approach IPython
offered then preserved ordering. IPython's matcher API v2 does: a matcher can
say its completions are ``ordered`` and suppress the built-in python matcher.
So that is all this is now, and IPython's own completion machinery -- magics,
files, dict keys, latex, custom completers -- is left alone.
"""

from typing import List, Optional, Tuple

from IPython import get_ipython
from IPython.core.completer import SimpleCompletion, SimpleMatcherResult, completion_matcher
from IPython.utils.generics import complete_object

import riptable

__all__ = ["enable_custom_attribute_completion"]

_MATCHER_ID = "riptable.attribute_matcher"


def _is_public(name: str) -> bool:
    """Returns True if a method is not protected, nor private; otherwise False."""
    return not name.startswith("_")


def _get_key_names(obj: object) -> List[str]:
    if hasattr(obj, "keys"):
        return obj.keys()
    return []


def _nested_container_matches(completer, text: str) -> Optional[Tuple[List[str], str]]:
    """Attribute matches for ``struct.dataset.``, which IPython will not evaluate.

    Its guarded evaluator refuses a custom ``__getattr__``, so a nested
    riptable container completes to nothing there. Walking container keys
    ourselves is the narrow version of that: a name in the namespace, then
    keys only, no calls, subscripts or arbitrary attributes.
    """
    parts = text.split(".")
    if len(parts) < 3 or not all(part.isidentifier() for part in parts[:-1]):
        return None
    obj = completer.namespace.get(parts[0], completer.global_namespace.get(parts[0]))
    for part in parts[1:-1]:
        if not isinstance(obj, riptable.TypeRegister.Struct) or part not in obj.keys():
            return None
        obj = obj[part]
    if obj is None:
        return None
    attr = parts[-1]
    words = complete_object(obj, dir(obj))
    return [f".{word}" for word in words if word.startswith(attr)], "." + attr


@completion_matcher(priority=10, identifier=_MATCHER_ID, api_version=2)
def _attribute_matcher(context) -> SimpleMatcherResult:
    """Attribute completions in the order ``complete_object`` gave them.

    The built-in python matcher returns the same matches unordered, so they
    get sorted alphabetically and a Dataset's columns end up scattered
    through its methods. This one suppresses it for attribute completion
    only; everything else is IPython's.
    """
    completer = get_ipython().Completer
    empty = SimpleMatcherResult(completions=[], suppress=False)
    if completer.use_jedi:
        # Jedi completions are reordered by riptable.rt_misc.autocomplete();
        # adding these too would offer both ".alpha" and "alpha".
        return empty
    text = completer._extract_code(context.text_until_cursor)
    if completer._determine_completion_context(text) != completer._CompletionContextType.ATTRIBUTE:
        return empty
    matches, fragment = completer._attr_matches(text, include_prefix=False, context=context)
    if not matches:
        nested = _nested_container_matches(completer, text)
        if nested is None:
            return empty
        matches, fragment = nested
    if not matches:
        return empty
    return SimpleMatcherResult(
        completions=[SimpleCompletion(match, type="attribute") for match in matches],
        matched_fragment=fragment,
        ordered=True,
        suppress={"IPCompleter.python_matcher"},
    )


def _set_custom_attribute_completion() -> None:
    @complete_object.register(object)
    def _attribute_method_completion(obj: object, existing_completions: List[str]) -> List[str]:
        if hasattr(obj, "_ipython_key_completions_"):
            key_names = obj._ipython_key_completions_()
        else:
            key_names = _get_key_names(obj)

        # Sorted keys first, then the sorted public attributes and methods.
        # Keys that are not strings (a numeric categorical's, say) cannot be
        # attribute names, so they are not offered as ones.
        keys = sorted((key for key in key_names if isinstance(key, str)), key=str.casefold)
        public = sorted(filter(_is_public, existing_completions), key=str.casefold)
        return list({name: None for name in keys + public})


def enable_custom_attribute_completion() -> None:
    """
    Register custom attribute completion, preserving its ordering.

    If an object has keys then the completion results will show the keys then
    any existing completions in case insensitive sorted order.

    Notable side effect - this will disable Jedi support since IPCompleter
    will prefer to use Jedi completions over any custom completer. Calling it
    again does nothing further.
    """
    completer = get_ipython().Completer
    completer.use_jedi = False
    _set_custom_attribute_completion()
    if not any(getattr(matcher, "matcher_identifier", None) == _MATCHER_ID for matcher in completer.custom_matchers):
        completer.custom_matchers.append(_attribute_matcher)


# Note, this module has side effects!
if riptable.TypeRegister.DisplayOptions.CUSTOM_COMPLETION:
    enable_custom_attribute_completion()

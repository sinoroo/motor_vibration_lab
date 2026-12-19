"""Compatibility shim: import ROSS without leaking Plotly global-state changes.

Documented exception (ADR-0001): this is the ONLY module allowed to import Plotly.
Numerical modules obtain ROSS through :func:`import_ross` and never import Plotly.

Why it exists
- ROSS 2.3.0 sets ``plotly.io.templates.default = "ross"`` at import time.
- With Plotly 7, registering ROSS's template can fail on removed Mapbox trace
  types; the guard below strips only those keys and only when that exact error occurs.

Contract
- After :func:`import_ross` returns *or raises*, ``plotly.io.templates.default``
  and ``type(plotly.io.templates).__setitem__`` are exactly what they were before.
- The ``"ross"`` template remains registered (additive, not a default change).
"""
from __future__ import annotations

import sys
from types import ModuleType
from typing import Callable, TypeVar

T = TypeVar("T")

_REMOVED_MAPBOX_TRACES = frozenset({"scattermapbox", "choroplethmapbox", "densitymapbox"})


def _strip_mapbox(value: object) -> object:
    if isinstance(value, dict):
        return {k: _strip_mapbox(v) for k, v in value.items() if k not in _REMOVED_MAPBOX_TRACES}
    if isinstance(value, list):
        return [_strip_mapbox(v) for v in value]
    return value


def with_plotly_template_guard(importer: Callable[[], T]) -> T:
    """Run ``importer`` with the narrow Mapbox guard installed; restore Plotly state afterwards."""
    import plotly.io as pio

    templates_cls = type(pio.templates)
    had_own_setitem = "__setitem__" in templates_cls.__dict__
    original_setitem = templates_cls.__setitem__
    original_default = pio.templates.default

    def guarded_setitem(self, key, value):
        try:
            return original_setitem(self, key, value)
        except (ValueError, TypeError) as exc:
            if "mapbox" not in str(exc):
                raise
            if hasattr(value, "to_plotly_json"):
                value = value.to_plotly_json()
            return original_setitem(self, key, _strip_mapbox(value))

    templates_cls.__setitem__ = guarded_setitem
    try:
        return importer()
    finally:
        if had_own_setitem:
            templates_cls.__setitem__ = original_setitem
        else:
            del templates_cls.__setitem__
        pio.templates.default = original_default


def import_ross() -> ModuleType:
    """Return the ``ross`` module, importing it under the Plotly guard on first use."""
    cached = sys.modules.get("ross")
    if cached is not None:
        return cached

    def _import() -> ModuleType:
        import ross

        return ross

    return with_plotly_template_guard(_import)

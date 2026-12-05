"""Deterministic typed value normalization, SemVer comparison, and RFC-6902 patch diffing."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pint
from packaging.version import InvalidVersion, Version

from memorymesh.domain.models import ValueType

__all__ = [
    "NormalizedValue",
    "compare_semver",
    "compute_json_patch",
    "normalize_value",
    "values_equal",
]

_UREG = pint.UnitRegistry()
_UREG.define("request = [request] = req = requests")

_NUMBER_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:,\d{3})*|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(.*)$"
)
_MULTI_PART_VERSION_RE = re.compile(r"v?(\d+(?:\.\d+)+(?:[-+._]?[a-zA-Z0-9]+)*)")
_SINGLE_PART_VERSION_RE = re.compile(r"(?:^|[\s:/_-])v?(\d+(?:[-+._]?[a-zA-Z0-9]+)*)\b")

_TRUE_TOKENS = frozenset({"true", "yes", "y", "1", "on", "enabled"})
_FALSE_TOKENS = frozenset({"false", "no", "n", "0", "off", "disabled"})
_ABS_TOL = 1e-12


@dataclass(frozen=True)
class NormalizedValue:
    """Canonicalized representation of a typed claim object value."""

    raw: Any
    canonical: Any
    value_type: ValueType
    unit: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.value_type, ValueType):
            object.__setattr__(self, "value_type", ValueType(self.value_type))


def _collapse_ws_lower(value: Any) -> str:
    return " ".join(str(value).strip().lower().split())


def _canonicalize_struct_node(node: Any) -> Any:
    if isinstance(node, dict):
        return {str(k): _canonicalize_struct_node(node[k]) for k in sorted(node, key=str)}
    if isinstance(node, list):
        return [_canonicalize_struct_node(item) for item in node]
    return node


def _normalize_duration(value: Any, canonical_unit: str | None) -> NormalizedValue:
    target_unit = canonical_unit or "second"
    if isinstance(value, bool):
        raise ValueError(f"Boolean cannot be normalized as DURATION: {value!r}")

    if isinstance(value, (int, float)):
        return NormalizedValue(value, float(value), ValueType.DURATION, unit=target_unit)

    if isinstance(value, pint.Quantity):
        converted = value.to(target_unit)
        return NormalizedValue(
            value, float(converted.magnitude), ValueType.DURATION, unit=str(converted.units)
        )

    if isinstance(value, str):
        text = value.strip()
        if not text or not any(ch.isdigit() for ch in text):
            raise ValueError(f"Cannot normalize {value!r} as DURATION")
        try:
            qty = _UREG.Quantity(text)
            if qty.dimensionless and str(qty.units) == "dimensionless":
                return NormalizedValue(
                    value, float(qty.magnitude), ValueType.DURATION, unit=target_unit
                )
            converted = qty.to(target_unit)
            return NormalizedValue(
                value, float(converted.magnitude), ValueType.DURATION, unit=str(converted.units)
            )
        except Exception as exc:
            raise ValueError(f"Cannot normalize {value!r} as DURATION") from exc

    raise ValueError(f"Unsupported DURATION value type: {type(value).__name__}")


def _normalize_number(value: Any, canonical_unit: str | None) -> NormalizedValue:
    if isinstance(value, bool):
        raise ValueError(f"Boolean cannot be normalized as NUMBER: {value!r}")

    if isinstance(value, (int, float)):
        return NormalizedValue(value, float(value), ValueType.NUMBER, unit=canonical_unit)

    if isinstance(value, pint.Quantity):
        return _quantity_to_normalized_number(value, value, canonical_unit)

    if isinstance(value, str):
        text = value.strip()
        if not text or not any(ch.isdigit() for ch in text):
            raise ValueError(f"Cannot normalize {value!r} as NUMBER")
        try:
            qty = _UREG.Quantity(text)
            if isinstance(qty, pint.Quantity) and isinstance(qty.magnitude, (int, float)):
                return _quantity_to_normalized_number(value, qty, canonical_unit)
        except Exception:
            pass

        match = _NUMBER_RE.match(text)
        if match is not None:
            num_str, trailing = match.groups()
            unit_str = _collapse_ws_lower(trailing) if trailing.strip() else canonical_unit
            return NormalizedValue(
                value, float(num_str.replace(",", "")), ValueType.NUMBER, unit=unit_str
            )

    raise ValueError(f"Cannot normalize {value!r} as NUMBER")


def _quantity_to_normalized_number(
    raw: Any,
    qty: pint.Quantity,
    canonical_unit: str | None,
) -> NormalizedValue:
    is_bare_dimensionless = qty.dimensionless and str(qty.units) == "dimensionless"
    if canonical_unit is not None:
        if is_bare_dimensionless:
            return NormalizedValue(raw, float(qty.magnitude), ValueType.NUMBER, unit=canonical_unit)
        converted = qty.to(canonical_unit)
        unit_name = None if str(converted.units) == "dimensionless" else str(converted.units)
        return NormalizedValue(raw, float(converted.magnitude), ValueType.NUMBER, unit=unit_name)

    if is_bare_dimensionless:
        return NormalizedValue(raw, float(qty.magnitude), ValueType.NUMBER, unit=None)

    base = qty.to_base_units()
    unit_name = None if str(base.units) == "dimensionless" else str(base.units)
    return NormalizedValue(raw, float(base.magnitude), ValueType.NUMBER, unit=unit_name)


def _extract_version(value: Any) -> Version:
    if isinstance(value, Version):
        return value
    if isinstance(value, NormalizedValue):
        value = value.canonical
    if isinstance(value, bool):
        raise ValueError(f"Boolean cannot be normalized as VERSION: {value!r}")

    text = str(value).strip()
    if not text:
        raise ValueError("Empty string cannot be normalized as VERSION")

    try:
        return Version(text)
    except InvalidVersion:
        pass

    for pattern in (_MULTI_PART_VERSION_RE, _SINGLE_PART_VERSION_RE):
        for match in pattern.finditer(text):
            candidate = match.group(1)
            try:
                return Version(candidate)
            except InvalidVersion:
                continue

    raise ValueError(f"Cannot normalize {value!r} as VERSION")


def _normalize_version(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    parsed = _extract_version(value)
    return NormalizedValue(value, str(parsed), ValueType.VERSION, unit=None)


def _normalize_bool(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    if isinstance(value, bool):
        return NormalizedValue(value, value, ValueType.BOOL, unit=None)
    if isinstance(value, int) and value in (0, 1):
        return NormalizedValue(value, bool(value), ValueType.BOOL, unit=None)
    if isinstance(value, str):
        token = _collapse_ws_lower(value)
        if token in _TRUE_TOKENS:
            return NormalizedValue(value, True, ValueType.BOOL, unit=None)
        if token in _FALSE_TOKENS:
            return NormalizedValue(value, False, ValueType.BOOL, unit=None)
    raise ValueError(f"Cannot normalize {value!r} as BOOL")


def _normalize_enum(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    return NormalizedValue(value, _collapse_ws_lower(value), ValueType.ENUM, unit=None)


def _normalize_string(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    return NormalizedValue(value, _collapse_ws_lower(value), ValueType.STRING, unit=None)


def _normalize_entity(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    return NormalizedValue(value, str(value).strip().lower(), ValueType.ENTITY, unit=None)


def _normalize_struct(value: Any, canonical_unit: str | None) -> NormalizedValue:
    del canonical_unit
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Cannot parse JSON for STRUCT value: {value!r}") from exc
    if not isinstance(parsed, (dict, list)):
        raise ValueError(f"STRUCT value must be dict, list, or JSON string, got {type(value).__name__}")
    return NormalizedValue(value, _canonicalize_struct_node(parsed), ValueType.STRUCT, unit=None)


_NORMALIZERS: dict[ValueType, Callable[[Any, str | None], NormalizedValue]] = {
    ValueType.DURATION: _normalize_duration,
    ValueType.NUMBER: _normalize_number,
    ValueType.VERSION: _normalize_version,
    ValueType.BOOL: _normalize_bool,
    ValueType.ENUM: _normalize_enum,
    ValueType.STRING: _normalize_string,
    ValueType.ENTITY: _normalize_entity,
    ValueType.STRUCT: _normalize_struct,
}


def normalize_value(
    value: Any,
    value_type: ValueType,
    canonical_unit: str | None = None,
) -> NormalizedValue:
    """Normalize a raw claim value according to its registered ValueType."""
    if value is None:
        raise ValueError("Cannot normalize None value")
    vtype = value_type if isinstance(value_type, ValueType) else ValueType(value_type)
    handler = _NORMALIZERS[vtype]
    return handler(value, canonical_unit)


def compare_semver(v1: Any, v2: Any) -> int:
    """Compare two version expressions and return -1, 0, or 1."""
    parsed1 = _extract_version(v1)
    parsed2 = _extract_version(v2)
    if parsed1 < parsed2:
        return -1
    if parsed1 > parsed2:
        return 1
    return 0


def values_equal(
    v1: NormalizedValue,
    v2: NormalizedValue,
    value_type: ValueType,
    rel_tol: float = 1e-4,
) -> bool:
    """Return True iff two normalized values are semantically equal under value_type."""
    vtype = value_type if isinstance(value_type, ValueType) else ValueType(value_type)
    n1 = v1 if isinstance(v1, NormalizedValue) and v1.value_type == vtype else normalize_value(
        v1.raw if isinstance(v1, NormalizedValue) else v1, vtype
    )
    n2 = v2 if isinstance(v2, NormalizedValue) and v2.value_type == vtype else normalize_value(
        v2.raw if isinstance(v2, NormalizedValue) else v2, vtype
    )

    if vtype in (ValueType.DURATION, ValueType.NUMBER):
        c1 = float(n1.canonical)
        c2 = float(n2.canonical)
        if n1.unit != n2.unit:
            if n1.unit is None or n2.unit is None:
                return False
            try:
                c2 = float(_UREG.Quantity(c2, n2.unit).to(n1.unit).magnitude)
            except Exception:
                return False
        return math.isclose(c1, c2, rel_tol=rel_tol, abs_tol=_ABS_TOL)

    if vtype == ValueType.VERSION:
        return compare_semver(n1, n2) == 0

    if vtype == ValueType.BOOL:
        return bool(n1.canonical) is bool(n2.canonical)

    return bool(n1.canonical == n2.canonical)


def _escape_json_pointer(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _values_identical(a: Any, b: Any) -> bool:
    # Avoid Python's True == 1 and False == 0 equivalence when diffing JSON values.
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return bool(a == b)


def _diff_dicts(
    old_map: dict[str, Any],
    new_map: dict[str, Any],
    prefix: str,
    ops: list[dict[str, Any]],
) -> None:
    for key in sorted(old_map.keys() | new_map.keys(), key=str):
        pointer = f"{prefix}/{_escape_json_pointer(str(key))}"
        in_old = key in old_map
        in_new = key in new_map
        if in_old and not in_new:
            ops.append({"op": "remove", "path": pointer})
        elif in_new and not in_old:
            ops.append({"op": "add", "path": pointer, "value": new_map[key]})
        else:
            old_val = old_map[key]
            new_val = new_map[key]
            if isinstance(old_val, dict) and isinstance(new_val, dict):
                _diff_dicts(old_val, new_val, pointer, ops)
            elif not _values_identical(old_val, new_val):
                ops.append({"op": "replace", "path": pointer, "value": new_val})


def compute_json_patch(old_qualifiers: dict[str, Any], new_qualifiers: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute a deterministic RFC-6902 JSON Patch transforming old_qualifiers into new_qualifiers."""
    ops: list[dict[str, Any]] = []
    _diff_dicts(old_qualifiers or {}, new_qualifiers or {}, "", ops)
    return ops

"""Veritas value normalization and conflict verification modules."""

from memorymesh.veritas.normalizer import (
    NormalizedValue,
    compare_semver,
    compute_json_patch,
    normalize_value,
    values_equal,
)

__all__ = [
    "NormalizedValue",
    "compare_semver",
    "compute_json_patch",
    "normalize_value",
    "values_equal",
]

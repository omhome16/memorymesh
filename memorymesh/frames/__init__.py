"""ATMS context scope lattice exports."""

from memorymesh.frames.lattice import (
    DEFAULT_DIMENSION_UNIVERSES,
    carve_out_remainder,
    context_fit,
    frame_specificity,
    frame_subsumes,
    frames_overlap,
)

__all__ = [
    "DEFAULT_DIMENSION_UNIVERSES",
    "carve_out_remainder",
    "context_fit",
    "frame_specificity",
    "frame_subsumes",
    "frames_overlap",
]

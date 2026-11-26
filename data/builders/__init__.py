"""Dataset builders for synthetic and external sources."""

from data.builders.synthetic_slices import (
    generate_slice,
    generate_synthetic_dataset,
    generate_synthetic_slices,
)

__all__ = [
    "generate_slice",
    "generate_synthetic_dataset",
    "generate_synthetic_slices",
]

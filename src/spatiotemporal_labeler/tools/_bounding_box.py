"""Bound spatial work while preserving the original image-edge semantics."""

import numpy as np


def foreground_slices(selection, margin=0):
    """Return the occupied box with a clipped halo; empty inputs keep full extent."""
    binary = np.asarray(selection, dtype=bool)
    padding = np.broadcast_to(np.asarray(margin, dtype=int), (binary.ndim,))
    occupied = [
        np.flatnonzero(np.any(binary, axis=tuple(
            other for other in range(binary.ndim) if other != axis
        )))
        for axis in range(binary.ndim)
    ]
    if any(not indices.size for indices in occupied):
        return tuple(slice(0, size) for size in binary.shape)
    return tuple(
        slice(max(0, int(indices[0]) - int(halo)),
              min(size, int(indices[-1]) + 1 + int(halo)))
        for indices, size, halo in zip(occupied, binary.shape, padding)
    )

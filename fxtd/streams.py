"""Random-number streams shared by the scalar and the batch engines.

Every seed owns one NumPy PCG64 generator.  Step ``t`` of a run consumes exactly ``width``
uniform numbers, row ``t`` of the stream, and each column has a fixed job (start state,
exploration coin, ...).  Two consequences:

* the scalar reference engine and the batch engine see the same numbers, so their tables can
  be compared bit for bit;
* every configuration that shares a seed sees the same numbers (common random numbers).  In
  prediction the trajectory does not depend on the value table, so the floating-point run and
  every fixed-point run of a seed follow the identical trajectory.
"""
from __future__ import annotations

import numpy as np


class UniformStream:
    """Rows of ``width`` uniform numbers in [0, 1) for one seed, read in order."""

    def __init__(self, seed: int, width: int, chunk: int = 4096):
        self._rng = np.random.default_rng(seed)
        self._width, self._chunk = width, chunk
        self._buf = None
        self._base = -chunk

    def row(self, t: int) -> np.ndarray:
        if t >= self._base + self._chunk:
            if t != self._base + self._chunk:
                raise ValueError("stream rows must be read in order")
            self._buf = self._rng.random((self._chunk, self._width))
            self._base = t
        if t < self._base:
            raise ValueError("stream rows must be read in order")
        return self._buf[t - self._base]


class StreamBank:
    """The same streams for many seeds at once: ``rows(t)`` has shape [n_seeds, width]."""

    def __init__(self, seeds, width: int, chunk: int = 4096):
        self._rngs = [np.random.default_rng(int(s)) for s in seeds]
        self._width, self._chunk = width, chunk
        self._buf = None
        self._base = -chunk

    def rows(self, t: int) -> np.ndarray:
        if t >= self._base + self._chunk:
            if t != self._base + self._chunk:
                raise ValueError("stream rows must be read in order")
            self._buf = np.stack([r.random((self._chunk, self._width)) for r in self._rngs])
            self._base = t
        if t < self._base:
            raise ValueError("stream rows must be read in order")
        return self._buf[:, t - self._base]

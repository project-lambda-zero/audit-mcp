"""Runtime patches over vendor packages.

We monkey-patch upstream packages (semble, vicinity, model2vec) only
when:

  1. The fix is a clear bug or memory-shape problem, not a feature
     request the upstream maintainers should own.
  2. The upstream fix would take longer than the operational impact
     tolerates.
  3. The patch is small enough to maintain in-tree without surprise.

Patches applied here run once at package import time. They are
idempotent — re-importing :mod:`audit_mcp` does not double-wrap or
re-patch.
"""
from __future__ import annotations

import logging

_log = logging.getLogger(__name__)

# Module-level set tracking which patches have already been applied
# so :func:`apply_all` is safe to call more than once (e.g. from a
# test fixture that imports audit_mcp twice in the same process).
_APPLIED: set[str] = set()


def patch_vicinity_cosine_float32() -> None:
    """Cast vicinity's ``CosineBasicBackend`` matmul to float32.

    Upstream ``vicinity.backends.basic.CosineBasicBackend._dist`` does::

        x_norm = normalize(x)
        sim = x_norm.dot(self._vectors.T)
        return 1 - sim

    On a ``(256, 306836)``-shape vectors array of float64, that matmul
    materialises a 599 MiB result matrix on every ``semantic_search``
    call. Under concurrent fan-out (the MASVS audit pattern dispatches
    ~50 children with 5 personas each, all querying the same large
    unified index), audit-mcp OOMs with::

        numpy._core._exceptions._ArrayMemoryError:
        Unable to allocate 599. MiB for an array with shape
        (256, 306836) and data type float64

    Cosine similarity on L2-normalised vectors does NOT benefit from
    float64 precision — float32 has 7 significant decimal digits,
    well past the relevance noise floor of semantic search. Casting
    halves the matrix to 300 MiB. The vectors get cast permanently
    on the first call, so the resident index footprint also drops by
    the same amount.

    Idempotent. Safe to call from any audit_mcp entrypoint.
    """
    key = "vicinity.backends.basic.CosineBasicBackend._dist"
    if key in _APPLIED:
        return
    try:
        import numpy as np  # noqa: PLC0415
        from vicinity.backends.basic import CosineBasicBackend  # noqa: PLC0415
        from vicinity.utils import normalize  # noqa: PLC0415
    except ImportError:
        _log.debug("vicinity not installed; skipping %s", key)
        return

    def _dist(self, x):
        """Cosine distance with float32 cast.

        First call also downcasts ``self._vectors`` to float32 so
        subsequent calls skip the cast. Cosine on normalised vectors
        is the only metric this backend handles; if vicinity grows
        another metric later that depends on float64, this patch
        must be revisited.
        """
        if self._vectors.dtype != np.float32:
            self._vectors = self._vectors.astype(np.float32)
        x_norm = normalize(x).astype(np.float32, copy=False)
        sim = x_norm.dot(self._vectors.T)
        return 1 - sim

    CosineBasicBackend._dist = _dist
    _APPLIED.add(key)
    _log.info("applied vendor patch: %s -> float32", key)


def apply_all() -> None:
    """Apply every vendor patch in this module.

    Called once at package import from :mod:`audit_mcp.__init__`. New
    patches go here so the import-time side effect stays one obvious
    function.
    """
    patch_vicinity_cosine_float32()

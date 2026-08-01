"""GPU-accelerated graph engine with automatic CPU fallback.

Converts trailmark's CodeGraph (Python dicts + lists) into a CSR sparse
adjacency matrix and runs BFS / reachability / blast radius via sparse
matrix-vector multiplication (SpMV).

GPU path: ``cupyx.scipy.sparse`` on NVIDIA GPUs via CuPy.
CPU path: ``scipy.sparse`` — same API, same results, ~16-56x slower
          on large graphs (benchmarked on RTX 3080).

The engine is built once at index time and reused for all queries.
Transfer to GPU happens once; subsequent SpMV operations stay on-device.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Any

import numpy as np
import scipy.sparse as sp_sparse

__all__ = ["GpuGraphEngine", "from_trailmark", "VIRTUAL_MAX_CANDIDATES"]

_log = logging.getLogger(__name__)

# Below this edge count, GPU transfer overhead exceeds the compute gain.
_GPU_THRESHOLD = 50_000

# Upper bound on same-name + virtual-name-match candidates iterated per
# ``callers_of`` / ``callees_of`` call. A single-letter obfuscated method
# name can collide with thousands of interface + implementation nodes and
# thousands of unresolved receiver-method call sites; without a cap the
# per-node BFS + virtual union blows past the per-tool wall-clock budget.
# Override via env ``AUDIT_MCP_VIRTUAL_MAX_CANDIDATES``.
_DEFAULT_VIRTUAL_MAX_CANDIDATES = 200


def _read_virtual_max_candidates() -> int:
    override = os.environ.get("AUDIT_MCP_VIRTUAL_MAX_CANDIDATES")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            _log.warning(
                "ignoring non-integer env override AUDIT_MCP_VIRTUAL_MAX_CANDIDATES=%r",
                override,
            )
    return _DEFAULT_VIRTUAL_MAX_CANDIDATES


VIRTUAL_MAX_CANDIDATES = _read_virtual_max_candidates()


def _virtual_truncated_sentinel(cap: int, total: int) -> dict[str, Any]:
    return {
        "id": "__virtual_truncated__",
        "name": "__virtual_truncated__",
        "resolution": "cap",
        "confidence": "n/a",
        "note": (
            f"virtual/same-name resolution capped at {cap} of {total} "
            "candidates; add the class qualifier to the name for exhaustive results"
        ),
    }


def _try_import_cupy() -> tuple[Any, Any, bool]:
    """Import CuPy + check CUDA availability. Returns (cp, gpu_sparse, ok)."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as gpu_sparse

        if not cp.cuda.is_available():
            return None, None, False
        # Quick sanity — can we actually create a sparse matrix?
        _test = gpu_sparse.csr_matrix(sp_sparse.eye(2, format="csr"))
        del _test
        return cp, gpu_sparse, True
    except (ImportError, RuntimeError, OSError):
        return None, None, False


class GpuGraphEngine:
    """Adaptive CPU/GPU graph traversal engine.

    All public methods accept and return node *names* (strings) so the
    caller never touches indices or sparse matrices. The conversion is
    internal.

    Parameters
    ----------
    adj_csr : scipy.sparse.csr_matrix
        Call-edge adjacency matrix (source → target). Shape ``(n, n)``.
    node_names : list[str]
        Ordered node names matching the matrix rows/columns.
    node_dicts : list[dict[str, Any]]
        Full trailmark node dicts (with location, complexity, etc.)
        in the same order as *node_names*. Returned in query results
        so callers get the same shape as ``engine.callers_of()``.
    force_cpu : bool
        If True, never use GPU even if available.
    """

    def __init__(
        self,
        adj_csr: sp_sparse.csr_matrix,
        node_names: list[str],
        node_dicts: list[dict[str, Any]],
        force_cpu: bool = False,
        name_to_indices: dict[str, list[int]] | None = None,
        unresolved_callers_by_name: dict[str, list[int]] | None = None,
        unresolved_out_names: dict[int, set[str]] | None = None,
    ) -> None:
        self._adj_cpu = adj_csr.astype(np.float32)
        self._adj_t_cpu = adj_csr.T.tocsr().astype(np.float32)  # transpose for callers
        self._names = node_names
        self._dicts = node_dicts
        self._name_to_idx: dict[str, int] = {n: i for i, n in enumerate(node_names)}
        # All indices per name (interface method + its implementations share a
        # bare obfuscated name); falls back to last-wins map when not supplied.
        self._name_to_indices: dict[str, list[int]] = name_to_indices or {
            n: [i] for i, n in enumerate(node_names)
        }
        # Name-based virtual-call resolution maps (see from_trailmark).
        self._unresolved_callers_by_name = unresolved_callers_by_name or {}
        self._unresolved_out_names = unresolved_out_names or {}
        self._n = len(node_names)

        # In-degree (precomputed for hub detection)
        self._in_degree: np.ndarray = np.array(
            self._adj_cpu.T.sum(axis=1), dtype=np.int32,
        ).ravel()

        # GPU state
        self._gpu = False
        self._cp: Any = None
        self._adj_gpu: Any = None
        self._adj_t_gpu: Any = None

        if not force_cpu and self._adj_cpu.nnz >= _GPU_THRESHOLD:
            cp, gpu_sparse, ok = _try_import_cupy()
            if ok:
                try:
                    t0 = time.monotonic()
                    self._adj_gpu = gpu_sparse.csr_matrix(self._adj_cpu)
                    self._adj_t_gpu = gpu_sparse.csr_matrix(self._adj_t_cpu)
                    self._cp = cp
                    self._gpu = True
                    _log.info(
                        "GPU graph engine: %d nodes, %d edges on CUDA (%.1fms transfer)",
                        self._n, self._adj_cpu.nnz,
                        (time.monotonic() - t0) * 1000,
                    )
                except (RuntimeError, MemoryError, OSError) as exc:
                    _log.warning("GPU transfer failed, falling back to CPU: %s", exc)
                    self._gpu = False

        if not self._gpu:
            _log.info(
                "GPU graph engine: %d nodes, %d edges on CPU%s",
                self._n, self._adj_cpu.nnz,
                " (below GPU threshold)" if self._adj_cpu.nnz < _GPU_THRESHOLD else "",
            )

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def using_gpu(self) -> bool:
        return self._gpu

    @property
    def node_count(self) -> int:
        return self._n

    @property
    def edge_count(self) -> int:
        return int(self._adj_cpu.nnz)

    def info(self) -> dict[str, Any]:
        return {
            "backend": "gpu" if self._gpu else "cpu",
            "nodes": self._n,
            "edges": self.edge_count,
            "gpu_threshold": _GPU_THRESHOLD,
        }

    # ------------------------------------------------------------------
    # Single BFS (callees / callers / reachable / ancestors)
    # ------------------------------------------------------------------

    def _resolve(self, name: str) -> int | None:
        return self._name_to_idx.get(name)

    def _idx_to_dicts(self, indices: np.ndarray) -> list[dict[str, Any]]:
        """Map a boolean or index array back to trailmark-shaped dicts."""
        if indices.dtype == bool:
            indices = np.where(indices)[0]
        return [self._dicts[i] for i in indices if 0 <= i < self._n]

    def _spmv_bfs(
        self,
        start_idx: int,
        adj: Any,
        max_depth: int,
    ) -> np.ndarray:
        """Single-source BFS via iterated SpMV. Returns a boolean visited array."""
        if self._gpu:
            cp = self._cp
            frontier = cp.zeros(self._n, dtype=cp.float32)
            frontier[start_idx] = 1.0
            visited = frontier.copy()
            for _ in range(max_depth):
                frontier = adj @ frontier
                frontier = (frontier > 0).astype(cp.float32)
                frontier = frontier * (1.0 - visited)
                if float(frontier.sum()) == 0:
                    break
                visited = cp.clip(visited + frontier, 0, 1)
            return cp.asnumpy(visited).astype(bool)
        else:
            frontier = np.zeros(self._n, dtype=np.float32)
            frontier[start_idx] = 1.0
            visited = frontier.copy()
            for _ in range(max_depth):
                frontier = adj @ frontier
                frontier = (frontier > 0).astype(np.float32)
                frontier = frontier * (1.0 - visited)
                if frontier.sum() == 0:
                    break
                visited = np.clip(visited + frontier, 0, 1)
            return visited.astype(bool)

    def _virtual_caller_dict(self, src_idx: int) -> dict[str, Any]:
        """Copy of a node dict tagged as a name-matched (virtual) caller."""
        d = dict(self._dicts[src_idx])
        d["resolution"] = "virtual:name-match"
        d["confidence"] = "inferred"
        return d

    @staticmethod
    def _fallback_name(name: str) -> str | None:
        """Trailing method name for a qualified query.

        ``name_to_indices`` and the unresolved-name maps are keyed by the
        bare trailing method name. A qualified query (``Class.method`` or
        ``pkg.Class.method``) -- the form an agent reads from decompiled
        code and passes to callers_of / callees_of -- otherwise resolves to
        nothing and reports a false "zero callers". Returns the trailing
        segment when ``name`` is qualified, else None.
        """
        trailing = _trailing_method_name(name)
        if trailing and trailing != name:
            return trailing
        return None

    def callees_of(self, name: str, include_virtual: bool = False) -> list[dict[str, Any]]:
        """Direct callees (depth=1 forward BFS).

        Unions every node that shares ``name`` (interface method + impls).
        With ``include_virtual``, also resolves this method's unresolved
        receiver-method calls (e.g. ``this.checker.mo69185a``) to every real
        method node with the matching name.

        Implementation: ``A.T @ v`` gives the true forward step (nodes v
        points TO = nodes v calls); the CSR was built ``rows=src, cols=tgt``.

        For pathologically ambiguous names (a single-letter obfuscated
        method colliding across an interface and many implementations, or
        an enormous virtual-name-match target list), the same-name and
        virtual expansions are capped at :data:`VIRTUAL_MAX_CANDIDATES`
        combined. When any truncation occurs, a single sentinel dict with
        ``id == "__virtual_truncated__"`` is appended so the caller can
        distinguish partial from exhaustive results.
        """
        key = (
            name if name in self._name_to_indices
            else (self._fallback_name(name) or name)
        )
        indices = self._name_to_indices.get(key) or (
            [self._resolve(key)] if self._resolve(key) is not None else []
        )
        if not indices:
            return []
        cap = VIRTUAL_MAX_CANDIDATES
        total_direct = len(indices)
        capped_indices = indices[:cap] if total_direct > cap else indices
        direct_truncated = total_direct > cap
        query = set(indices)
        adj_t = self._adj_t_gpu if self._gpu else self._adj_t_cpu
        found: dict[int, dict[str, Any]] = {}
        for idx in capped_indices:
            visited = self._spmv_bfs(idx, adj_t, max_depth=1)
            for i in np.where(visited)[0]:
                if i not in query:
                    found[int(i)] = self._dicts[int(i)]
        result = list(found.values())
        virtual_truncated = False
        virtual_total = 0
        virtual_cap = 0
        if include_virtual:
            seen = {d["id"] for d in result}
            # Budget the virtual expansion so total candidates iterated
            # (direct same-name indices + virtual-name-match targets) stays
            # under the cap. When ``direct_truncated`` already consumed the
            # full budget, no virtual candidates are visited.
            direct_consumed = len(capped_indices)
            remaining = max(0, cap - direct_consumed)
            # Enumerate every candidate virtual target ONCE so we can report
            # an accurate total for the sentinel.
            virtual_targets: list[int] = []
            v_seen: set[int] = set()
            for idx in capped_indices:
                for mname in self._unresolved_out_names.get(idx, ()):
                    for tgt in self._name_to_indices.get(mname, ()):
                        if tgt in query or tgt in v_seen:
                            continue
                        v_seen.add(tgt)
                        virtual_targets.append(tgt)
            virtual_total = len(virtual_targets)
            virtual_cap = min(virtual_total, remaining)
            for tgt in virtual_targets[:virtual_cap]:
                tid = self._dicts[tgt]["id"]
                if tid in seen:
                    continue
                seen.add(tid)
                result.append(self._virtual_caller_dict(tgt))
            virtual_truncated = virtual_total > virtual_cap
        if direct_truncated or virtual_truncated:
            reported_total = total_direct + virtual_total if include_virtual else total_direct
            reported_cap = len(capped_indices) + (virtual_cap if include_virtual else 0)
            result.append(_virtual_truncated_sentinel(reported_cap, reported_total))
        return result

    def callers_of(self, name: str, include_virtual: bool = False) -> list[dict[str, Any]]:
        """Direct callers (depth=1 backward BFS).

        Unions every node that shares ``name`` (an obfuscated interface
        method and its implementations collide on the bare name). With
        ``include_virtual``, also returns functions whose only call to this
        method is an unresolved receiver-method call (interface / DI
        dispatch), matched by trailing method name -- these are tagged
        ``resolution="virtual:name-match"`` / ``confidence="inferred"``.

        Uses the original (non-transposed) adjacency: ``A @ v`` gives
        predecessors of v, i.e. callers when edges are caller\u2192callee.

        For pathologically ambiguous names (a single-letter obfuscated
        method colliding across an interface and many implementations, or
        an enormous unresolved-caller list), the same-name and virtual
        expansions are capped at :data:`VIRTUAL_MAX_CANDIDATES` combined.
        When any truncation occurs, a single sentinel dict with
        ``id == "__virtual_truncated__"`` is appended so the caller can
        distinguish partial from exhaustive results.
        """
        key = (
            name if name in self._name_to_indices
            else (self._fallback_name(name) or name)
        )
        indices = self._name_to_indices.get(key) or (
            [self._resolve(key)] if self._resolve(key) is not None else []
        )
        if not indices:
            return []
        cap = VIRTUAL_MAX_CANDIDATES
        total_direct = len(indices)
        capped_indices = indices[:cap] if total_direct > cap else indices
        direct_truncated = total_direct > cap
        query = set(indices)
        adj = self._adj_gpu if self._gpu else self._adj_cpu
        found: dict[int, dict[str, Any]] = {}
        for idx in capped_indices:
            visited = self._spmv_bfs(idx, adj, max_depth=1)
            for i in np.where(visited)[0]:
                if i not in query:
                    found[int(i)] = self._dicts[int(i)]
        result = list(found.values())
        virtual_truncated = False
        virtual_total = 0
        virtual_cap = 0
        if include_virtual:
            seen = {d["id"] for d in result}
            direct_consumed = len(capped_indices)
            remaining = max(0, cap - direct_consumed)
            virtual_sources = self._unresolved_callers_by_name.get(key, ())
            virtual_total = len(virtual_sources)
            virtual_cap = min(virtual_total, remaining)
            for src_idx in virtual_sources[:virtual_cap]:
                if src_idx in query:
                    continue
                sid = self._dicts[src_idx]["id"]
                if sid in seen:
                    continue
                seen.add(sid)
                result.append(self._virtual_caller_dict(src_idx))
            virtual_truncated = virtual_total > virtual_cap
        if direct_truncated or virtual_truncated:
            reported_total = total_direct + virtual_total if include_virtual else total_direct
            reported_cap = len(capped_indices) + (virtual_cap if include_virtual else 0)
            result.append(_virtual_truncated_sentinel(reported_cap, reported_total))
        return result

    def reachable_from(self, name: str, max_depth: int = 20) -> list[dict[str, Any]]:
        """All transitively reachable callees (forward direction)."""
        idx = self._resolve(name)
        if idx is None:
            return []
        adj_t = self._adj_t_gpu if self._gpu else self._adj_t_cpu
        visited = self._spmv_bfs(idx, adj_t, max_depth)
        visited[idx] = False
        return self._idx_to_dicts(visited)

    def ancestors_of(self, name: str, max_depth: int = 20) -> list[dict[str, Any]]:
        """All transitive callers (backward direction)."""
        idx = self._resolve(name)
        if idx is None:
            return []
        adj = self._adj_gpu if self._gpu else self._adj_cpu
        visited = self._spmv_bfs(idx, adj, max_depth)
        visited[idx] = False
        return self._idx_to_dicts(visited)

    # ------------------------------------------------------------------
    # Batched BFS (blast radius, unreachable from entrypoints)
    # ------------------------------------------------------------------

    def _batched_bfs(
        self,
        start_indices: list[int],
        adj: Any,
        max_depth: int,
    ) -> np.ndarray:
        """Batched BFS: run ``len(start_indices)`` BFS traversals in one
        sparse matrix multiply per depth level.

        Returns a ``(n, k)`` boolean matrix where column *j* is the visited
        set for ``start_indices[j]``.
        """
        k = len(start_indices)
        if k == 0:
            return np.zeros((self._n, 0), dtype=bool)

        if self._gpu:
            cp = self._cp
            frontier = cp.zeros((self._n, k), dtype=cp.float32)
            for j, idx in enumerate(start_indices):
                frontier[idx, j] = 1.0
            visited = frontier.copy()
            for _ in range(max_depth):
                frontier = adj @ frontier
                frontier = (frontier > 0).astype(cp.float32)
                frontier = frontier * (1.0 - visited)
                if float(frontier.sum()) == 0:
                    break
                visited = cp.clip(visited + frontier, 0, 1)
            return cp.asnumpy(visited).astype(bool)
        else:
            frontier = np.zeros((self._n, k), dtype=np.float32)
            for j, idx in enumerate(start_indices):
                frontier[idx, j] = 1.0
            visited = frontier.copy()
            for _ in range(max_depth):
                frontier = adj @ frontier
                frontier = (frontier > 0).astype(np.float32)
                frontier = frontier * (1.0 - visited)
                if frontier.sum() == 0:
                    break
                visited = np.clip(visited + frontier, 0, 1)
            return visited.astype(bool)

    def blast_radius_batch(
        self,
        names: list[str],
        max_depth: int = 20,
    ) -> dict[str, int]:
        """Compute blast radius for multiple functions simultaneously.

        Returns ``{name: count_of_reachable_nodes}``.
        """
        indices = []
        valid_names = []
        for n in names:
            idx = self._resolve(n)
            if idx is not None:
                indices.append(idx)
                valid_names.append(n)
        if not indices:
            return {}

        adj = self._adj_gpu if self._gpu else self._adj_cpu
        visited = self._batched_bfs(indices, adj, max_depth)

        result: dict[str, int] = {}
        for j, name in enumerate(valid_names):
            col = visited[:, j]
            col[indices[j]] = False  # exclude self
            result[name] = int(col.sum())
        return result

    def unreachable_from(
        self,
        entrypoint_names: list[str],
        max_depth: int = 50,
    ) -> list[dict[str, Any]]:
        """Find all nodes NOT reachable from any entrypoint.

        Runs batched BFS from all entrypoints simultaneously, then
        returns nodes with zero coverage.
        """
        indices = [
            self._resolve(n) for n in entrypoint_names
            if self._resolve(n) is not None
        ]
        if not indices:
            return list(self._dicts)  # no entrypoints = everything unreachable

        adj = self._adj_gpu if self._gpu else self._adj_cpu
        visited = self._batched_bfs(indices, adj, max_depth)

        # Union across all columns: a node is reachable if ANY column is True
        reachable = visited.any(axis=1)
        # Entrypoints themselves are reachable
        for idx in indices:
            reachable[idx] = True
        unreachable_mask = ~reachable
        return self._idx_to_dicts(unreachable_mask)

    # ------------------------------------------------------------------
    # Hub detection (precomputed in-degree)
    # ------------------------------------------------------------------

    def hub_names(self, threshold: int = 100) -> frozenset[str]:
        """Return names of nodes with in-degree > threshold. O(1) after init."""
        mask = self._in_degree > threshold
        return frozenset(self._names[i] for i in np.where(mask)[0])

    def in_degree_of(self, name: str) -> int:
        idx = self._resolve(name)
        return int(self._in_degree[idx]) if idx is not None else 0


# ----------------------------------------------------------------------
# Constructor from trailmark engine
# ----------------------------------------------------------------------


def _trailing_method_name(target_id: str) -> str:
    """Extract the called method name from an unresolved call target.

    trailmark records an unresolved receiver-method call as the raw source
    expression. trailmark <=0.3.x stores it bare (``this.checker.mo69185a``,
    ``context.getPackageManager().getPackageInfo``); trailmark >=0.4 wraps it
    as a proxy node id ``proxy.unresolved:<raw-expr>``. The dispatched method
    is the final ``.`` segment of the raw expression, with any trailing
    call/generic syntax stripped. Returns "" when nothing usable can be
    extracted.
    """
    raw = target_id
    # Strip a proxy-node prefix (proxy.unresolved:<expr>, proxy.external:...)
    # so the leading ``proxy.<kind>`` dots don't get mistaken for the
    # receiver path. Only unresolved targets reach here, and their bare
    # (<=0.3.x) form carries no colon, so this is a no-op there.
    if ":" in raw:
        raw = raw.rsplit(":", 1)[-1]
    tail = raw.rsplit(".", 1)[-1] if "." in raw else raw
    # Drop argument / generic / subscript tails: foo(...), foo<...>, foo[...].
    for sep in ("(", "<", "[", " "):
        cut = tail.find(sep)
        if cut != -1:
            tail = tail[:cut]
    return tail.strip()


def from_trailmark(engine: Any) -> GpuGraphEngine | None:
    """Build a GpuGraphEngine from a trailmark QueryEngine.

    Extracts call edges from ``engine._store._graph``, maps node IDs to
    indices, builds a CSR adjacency matrix, and returns the engine.

    Returns None if the graph can't be accessed (incompatible trailmark
    version, empty graph, etc.).
    """
    try:
        graph = engine._store._graph
    except AttributeError:
        _log.warning("Cannot access trailmark graph — GPU engine unavailable")
        return None

    nodes = graph.nodes
    edges = graph.edges

    if not nodes:
        return None

    # Build index mapping: node_id → integer index.
    # Start with function/method nodes from the graph, then add phantom
    # nodes for call targets that don't exist as graph nodes (external
    # APIs, libc functions, etc.). Without phantoms we lose 80%+ of edges.
    func_kinds = {"function", "method"}
    ordered_ids: list[str] = []
    ordered_names: list[str] = []
    ordered_dicts: list[dict[str, Any]] = []
    id_to_idx: dict[str, int] = {}

    for nid, node in nodes.items():
        kind_val = getattr(node.kind, "value", str(node.kind))
        if kind_val not in func_kinds:
            continue
        idx = len(ordered_ids)
        ordered_ids.append(nid)
        ordered_names.append(getattr(node, "name", nid))
        id_to_idx[nid] = idx
        loc = getattr(node, "location", None)
        ordered_dicts.append({
            "id": nid,
            "name": getattr(node, "name", nid),
            "kind": kind_val,
            "location": {
                "file_path": getattr(loc, "file_path", "") if loc else "",
                "start_line": getattr(loc, "start_line", 0) if loc else 0,
                "end_line": getattr(loc, "end_line", 0) if loc else 0,
                "start_col": getattr(loc, "start_col", 0) if loc else 0,
                "end_col": getattr(loc, "end_col", 0) if loc else 0,
            },
            "parameters": getattr(node, "parameters", ()),
            "return_type": getattr(node, "return_type", None),
            "exception_types": getattr(node, "exception_types", ()),
            "cyclomatic_complexity": getattr(node, "cyclomatic_complexity", None),
            "branches": getattr(node, "branches", ()),
            "docstring": getattr(node, "docstring", None),
        })

    # Node ids that resolved to a real function/method (before phantoms are
    # appended below). Used to classify a call edge's target as resolved vs
    # unresolved for name-based virtual-call resolution.
    real_func_ids = set(id_to_idx)

    # Scan call edges and create phantom nodes for unknown targets/sources.
    for edge in edges:
        kind_val = getattr(edge.kind, "value", str(edge.kind))
        if kind_val != "calls":
            continue
        for nid_attr in ("source_id", "target_id"):
            nid = getattr(edge, nid_attr, "")
            if nid and nid not in id_to_idx:
                idx = len(ordered_ids)
                ordered_ids.append(nid)
                # Extract a short name from the qualified id (e.g. "nginx:ngx_getpid" → "ngx_getpid")
                short_name = nid.rsplit(":", 1)[-1] if ":" in nid else nid
                ordered_names.append(short_name)
                id_to_idx[nid] = idx
                ordered_dicts.append({
                    "id": nid,
                    "name": short_name,
                    "kind": "function",
                    "location": {"file_path": "", "start_line": 0, "end_line": 0, "start_col": 0, "end_col": 0},
                    "parameters": (),
                    "return_type": None,
                    "exception_types": (),
                    "cyclomatic_complexity": None,
                    "branches": (),
                    "docstring": None,
                })

    n = len(ordered_ids)
    if n == 0:
        return None

    # Build adjacency matrix from call edges
    rows: list[int] = []
    cols: list[int] = []
    for edge in edges:
        kind_val = getattr(edge.kind, "value", str(edge.kind))
        if kind_val != "calls":
            continue
        src = id_to_idx.get(getattr(edge, "source_id", ""))
        tgt = id_to_idx.get(getattr(edge, "target_id", ""))
        if src is not None and tgt is not None:
            rows.append(src)
            cols.append(tgt)

    data = np.ones(len(rows), dtype=np.float32)
    adj = sp_sparse.csr_matrix((data, (rows, cols)), shape=(n, n))

    # Name-based resolution for unresolved receiver-method calls. Obfuscated
    # Kotlin / jadx (and any interface- or DI-dispatched code) leaves a call
    # like ``this.checker.mo69185a`` unresolved: the receiver's declared type
    # is not tracked, so the edge target is the raw expression string, not the
    # concrete or interface method node. The resolved adjacency therefore
    # shows those methods as having zero callers even when they are called.
    # Record, per trailing method name, which functions make such a call so
    # callers_of(name, include_virtual=True) can surface them; and per source,
    # the trailing names it calls unresolved so callees_of can do the same.
    unresolved_callers_by_name: dict[str, list[int]] = {}
    unresolved_out_names: dict[int, set[str]] = {}
    for edge in edges:
        if getattr(edge.kind, "value", str(edge.kind)) != "calls":
            continue
        tgt_id = getattr(edge, "target_id", "")
        if not tgt_id or tgt_id in real_func_ids:
            continue  # resolved call -- already in the adjacency
        src_idx = id_to_idx.get(getattr(edge, "source_id", ""))
        if src_idx is None:
            continue
        mname = _trailing_method_name(tgt_id)
        if not mname:
            continue
        unresolved_callers_by_name.setdefault(mname, []).append(src_idx)
        unresolved_out_names.setdefault(src_idx, set()).add(mname)

    # All indices per bare name, so a query on an obfuscated method name that
    # collides across an interface + its implementations resolves to every
    # matching node instead of an arbitrary last-wins pick.
    name_to_indices: dict[str, list[int]] = {}
    for i, nm in enumerate(ordered_names):
        name_to_indices.setdefault(nm, []).append(i)

    _log.info(
        "from_trailmark: %d function nodes, %d call edges → CSR (%d nnz); "
        "%d unresolved-call names",
        n, len(rows), adj.nnz, len(unresolved_callers_by_name),
    )

    return GpuGraphEngine(
        adj_csr=adj,
        node_names=ordered_names,
        node_dicts=ordered_dicts,
        name_to_indices=name_to_indices,
        unresolved_callers_by_name=unresolved_callers_by_name,
        unresolved_out_names=unresolved_out_names,
    )

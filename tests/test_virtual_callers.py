"""Name-based virtual-call resolution in ``from_trailmark`` / ``GpuGraphEngine``.

Obfuscated Kotlin / jadx (and any interface- or DI-dispatched code) leaves a
call like ``this.checker.mo69185a`` unresolved: the parser cannot bind the
receiver's declared type, so the edge target is the raw receiver expression,
not the concrete or interface method node. The resolved call graph then shows
that method as having zero callers even when it is called.

These tests verify ``callers_of(name, include_virtual=True)`` surfaces such
callers by trailing method name, that resolved calls and bare-name ambiguity
are handled, and that ``include_virtual=False`` preserves the old
resolved-only behavior.
"""
from __future__ import annotations

from audit_mcp.gpu_graph import _trailing_method_name, from_trailmark


class _Kind:
    def __init__(self, value: str) -> None:
        self.value = value


class _Unit:
    def __init__(self, nid: str, name: str, kind: str = "method") -> None:
        self.id = nid
        self.name = name
        self.kind = _Kind(kind)
        self.location = None
        self.parameters = ()
        self.return_type = None
        self.exception_types = ()
        self.cyclomatic_complexity = 1
        self.branches = ()
        self.docstring = None


class _Edge:
    def __init__(self, source_id: str, target_id: str, kind: str = "calls") -> None:
        self.source_id = source_id
        self.target_id = target_id
        self.kind = _Kind(kind)
        self.confidence = _Kind("inferred")


class _Graph:
    def __init__(self, nodes: list[_Unit], edges: list[_Edge]) -> None:
        self.nodes = {n.id: n for n in nodes}
        self.edges = edges


class _Store:
    def __init__(self, graph: _Graph) -> None:
        self._graph = graph


class _Engine:
    def __init__(self, graph: _Graph) -> None:
        self._store = _Store(graph)


def _engine(nodes: list[_Unit], edges: list[_Edge]) -> _Engine:
    return _Engine(_Graph(nodes, edges))


def test_trailing_method_name() -> None:
    # trailmark <=0.3.x bare receiver expressions
    assert _trailing_method_name("this.checker.mo69185a") == "mo69185a"
    assert (
        _trailing_method_name("context.getPackageManager().getPackageInfo")
        == "getPackageInfo"
    )
    assert _trailing_method_name("Base64.decode") == "decode"
    assert _trailing_method_name("bare") == "bare"
    # trailmark >=0.4 proxy.unresolved:<expr> node ids
    assert _trailing_method_name("proxy.unresolved:this.dep.mo69185a") == "mo69185a"
    assert _trailing_method_name("proxy.unresolved:foo") == "foo"
    assert _trailing_method_name("proxy.unresolved:a.b().c") == "c"


def test_virtual_caller_resolves_proxy_node() -> None:
    """trailmark >=0.4 wraps an unresolved call as a proxy.unresolved node;
    the virtual resolver must still recover the caller by method name.
    """
    nodes = [
        _Unit("Impl:Impl.foo", "foo"),
        _Unit("Caller:Caller.bar", "bar"),
    ]
    edges = [_Edge("Caller:Caller.bar", "proxy.unresolved:this.dep.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    assert gpu.callers_of("foo", include_virtual=False) == []
    assert {d["id"] for d in gpu.callers_of("foo", include_virtual=True)} == {
        "Caller:Caller.bar",
    }


def test_virtual_caller_resolves_interface_dispatch() -> None:
    # Impl + Iface both declare foo (obfuscated names collide on the bare
    # name). Caller.bar calls it through an unresolved receiver expression.
    nodes = [
        _Unit("Impl:Impl.foo", "foo"),
        _Unit("Iface:Iface.foo", "foo"),
        _Unit("Caller:Caller.bar", "bar"),
    ]
    edges = [_Edge("Caller:Caller.bar", "this.dep.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    # Resolved-only: nothing references foo as a real node.
    assert gpu.callers_of("foo", include_virtual=False) == []
    # Virtual: the unresolved this.dep.foo call surfaces Caller.bar, tagged.
    virt = gpu.callers_of("foo", include_virtual=True)
    assert {d["id"] for d in virt} == {"Caller:Caller.bar"}
    assert virt[0]["resolution"] == "virtual:name-match"
    assert virt[0]["confidence"] == "inferred"


def test_resolved_call_still_found_without_virtual() -> None:
    nodes = [_Unit("A:A.foo", "foo"), _Unit("B:B.bar", "bar")]
    edges = [_Edge("B:B.bar", "A:A.foo")]  # resolved: target is a real node
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    assert {d["id"] for d in gpu.callers_of("foo", include_virtual=False)} == {
        "B:B.bar",
    }


def test_callees_virtual_resolves_to_all_impls() -> None:
    nodes = [
        _Unit("Impl:Impl.foo", "foo"),
        _Unit("Iface:Iface.foo", "foo"),
        _Unit("Caller:Caller.bar", "bar"),
    ]
    edges = [_Edge("Caller:Caller.bar", "this.dep.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    # Virtual resolution surfaces every real method node named foo.
    virt_ids = {d["id"] for d in gpu.callees_of("bar", include_virtual=True)}
    assert {"Impl:Impl.foo", "Iface:Iface.foo"} <= virt_ids
    # Resolved-only sees just the unresolved receiver expression (a phantom
    # node), never the concrete/interface method.
    resolved_ids = {d["id"] for d in gpu.callees_of("bar", include_virtual=False)}
    assert resolved_ids == {"this.dep.foo"}
    assert "Impl:Impl.foo" not in resolved_ids


def test_source_call_sites_finds_parser_dropped_call(tmp_path, monkeypatch) -> None:
    """The textual fallback finds a call the parser would drop entirely --
    a qualified-this receiver in a nested class -- and tags it uncertain.
    """
    from types import SimpleNamespace

    import audit_mcp.server as server

    (tmp_path / "Foo.java").write_text(
        "class Foo {\n"
        "  void bar() {\n"
        "    if (!Foo.this.dep.mo60993a(ctx)) { return; }\n"
        "  }\n"
        "}\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        server.index_manager._indexes, "idx-fallback",  # noqa: SLF001
        SimpleNamespace(root_path=str(tmp_path)),
    )
    sites = server._source_call_sites("idx-fallback", "mo60993a", limit=10)
    assert len(sites) == 1
    assert sites[0]["location"]["start_line"] == 3
    assert sites[0]["resolution"] == "source-match"
    assert sites[0]["confidence"] == "uncertain"
    assert sites[0]["kind"] == "source-call-site"


def test_source_call_sites_unknown_index_is_empty(monkeypatch) -> None:
    import audit_mcp.server as server
    assert server._source_call_sites("no-such-index", "foo", limit=10) == []


def test_bare_name_ambiguity_unions_all_nodes() -> None:
    # Two distinct real methods share the bare name foo; a resolved caller of
    # each must both be found (a last-wins name map would drop one).
    nodes = [
        _Unit("A:A.foo", "foo"),
        _Unit("B:B.foo", "foo"),
        _Unit("C:C.x", "x"),
        _Unit("D:D.y", "y"),
    ]
    edges = [_Edge("C:C.x", "A:A.foo"), _Edge("D:D.y", "B:B.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    assert {d["id"] for d in gpu.callers_of("foo", include_virtual=False)} == {
        "C:C.x", "D:D.y",
    }


def test_callers_of_bare_name_bounded_by_cap(monkeypatch) -> None:
    """An obfuscated bare name colliding across many same-name nodes must not
    fan the per-node BFS out unbounded. The engine caps the same-name +
    virtual expansion at ``VIRTUAL_MAX_CANDIDATES`` and appends exactly one
    sentinel dict so callers can distinguish partial from exhaustive results.
    """
    from audit_mcp import gpu_graph

    monkeypatch.setattr(gpu_graph, "VIRTUAL_MAX_CANDIDATES", 3)

    # 5 real methods share the bare name foo (interface + 4 impls, or a
    # deeply obfuscated single-letter name); X.bar calls the first of them.
    nodes = [
        _Unit("A:A.foo", "foo"),
        _Unit("B:B.foo", "foo"),
        _Unit("C:C.foo", "foo"),
        _Unit("D:D.foo", "foo"),
        _Unit("E:E.foo", "foo"),
        _Unit("X:X.bar", "bar"),
    ]
    edges = [_Edge("X:X.bar", "A:A.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None

    result = gpu.callers_of("foo", include_virtual=True)
    ids = [d["id"] for d in result]

    # Real caller of the (still-visited) A.foo must be found.
    assert "X:X.bar" in ids
    # Sentinel must be present exactly once, tagged as a cap event.
    assert ids.count("__virtual_truncated__") == 1
    sentinel = next(d for d in result if d["id"] == "__virtual_truncated__")
    assert sentinel["name"] == "__virtual_truncated__"
    assert sentinel["resolution"] == "cap"
    assert sentinel["confidence"] == "n/a"
    assert "capped at" in sentinel["note"]
    # The reported cap/total in the note must reflect real numbers, not zeros.
    assert "of 5" in sentinel["note"]  # total_direct == 5
    # Bounded output: at most cap (3) real caller entries + 1 sentinel.
    real_entries = [d for d in result if d["id"] != "__virtual_truncated__"]
    assert len(real_entries) <= 3


def test_callers_of_below_cap_returns_no_sentinel(monkeypatch) -> None:
    """When same-name and virtual candidates fit under the cap, the sentinel
    must not appear -- shape is unchanged from the pre-cap behavior.
    """
    from audit_mcp import gpu_graph

    monkeypatch.setattr(gpu_graph, "VIRTUAL_MAX_CANDIDATES", 3)

    # 2 same-name nodes (< cap=3), 1 concrete caller, no virtual edges.
    nodes = [
        _Unit("A:A.foo", "foo"),
        _Unit("B:B.foo", "foo"),
        _Unit("X:X.bar", "bar"),
    ]
    edges = [_Edge("X:X.bar", "A:A.foo")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None

    result = gpu.callers_of("foo", include_virtual=True)
    assert {d["id"] for d in result} == {"X:X.bar"}
    assert not any(d["id"] == "__virtual_truncated__" for d in result)


def test_callees_of_bare_name_bounded_by_cap(monkeypatch) -> None:
    """Symmetric guard on the forward direction: ambiguous bare-name
    resolution on callees_of also caps its expansion and emits the sentinel.
    """
    from audit_mcp import gpu_graph

    monkeypatch.setattr(gpu_graph, "VIRTUAL_MAX_CANDIDATES", 3)

    # 5 same-name methods bar; the first one has a resolved outgoing edge.
    nodes = [
        _Unit("A:A.bar", "bar"),
        _Unit("B:B.bar", "bar"),
        _Unit("C:C.bar", "bar"),
        _Unit("D:D.bar", "bar"),
        _Unit("E:E.bar", "bar"),
        _Unit("H:H.helper", "helper"),
    ]
    edges = [_Edge("A:A.bar", "H:H.helper")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None

    result = gpu.callees_of("bar", include_virtual=True)
    ids = [d["id"] for d in result]

    assert "H:H.helper" in ids
    assert ids.count("__virtual_truncated__") == 1
    sentinel = next(d for d in result if d["id"] == "__virtual_truncated__")
    assert sentinel["resolution"] == "cap"
    assert sentinel["confidence"] == "n/a"
    assert "of 5" in sentinel["note"]


def test_callers_qualified_name_resolves_via_trailing_fallback() -> None:
    # Agents query the qualified form they read from decompiled code
    # (Class.method / pkg.Class.method), but name_to_indices and the
    # unresolved-name maps are keyed by the bare trailing name. A qualified
    # query must fall back to the trailing method name instead of reporting a
    # false "zero callers" (the wiring bug that made a panel unanimously and
    # wrongly call a live signature check dead code).
    nodes = [
        _Unit("hq0:C16753d.mo69185a", "mo69185a"),
        _Unit("gg0:C15635b.mo60993a", "mo60993a"),
    ]
    edges = [_Edge("gg0:C15635b.mo60993a", "this.checker.mo69185a")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    expected = {"gg0:C15635b.mo60993a"}
    bare = gpu.callers_of("mo69185a", include_virtual=True)
    assert {d["id"] for d in bare} == expected
    qualified = gpu.callers_of("C16753d.mo69185a", include_virtual=True)
    assert {d["id"] for d in qualified} == expected
    assert qualified[0]["resolution"] == "virtual:name-match"
    fq = gpu.callers_of("hq0.C16753d.mo69185a", include_virtual=True)
    assert {d["id"] for d in fq} == expected


def test_callees_qualified_name_resolves_via_trailing_fallback() -> None:
    nodes = [
        _Unit("gg0:C15635b.mo60993a", "mo60993a"),
        _Unit("hq0:C16753d.mo69185a", "mo69185a"),
    ]
    edges = [_Edge("gg0:C15635b.mo60993a", "this.checker.mo69185a")]
    gpu = from_trailmark(_engine(nodes, edges))
    assert gpu is not None
    resolved = gpu.callees_of("C15635b.mo60993a", include_virtual=True)
    assert "hq0:C16753d.mo69185a" in {d["id"] for d in resolved}

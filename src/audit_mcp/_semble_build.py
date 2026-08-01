"""Standalone semble-build worker — runs in a separate Python process.

Invoked as ``python -m audit_mcp._semble_build <root_path> <cache_path>``.
Loads the potion-code-16M model, builds a SembleIndex from ``root_path``,
and saves it to ``cache_path`` (a directory, via ``SembleIndex.save``).
Exits 0 on success, non-zero on failure with a one-line error on stderr.

Why a separate process: the parent audit_mcp's single uvicorn worker
serves HTTP traffic. The semble build is pure-Python CPU work that holds
the GIL for minutes (firefox-scale: ~85 min). Running it in the parent
process — even in a daemon thread — slows every other HTTP call because
the GIL gets passed back and forth. A separate process has its own GIL,
its own memory, and exits cleanly once done.

The parent's lightweight poller thread checks process.poll() periodically,
loads the resulting pickle into parent memory on success, and updates
the IndexEntry's semble_status field. No IPC channel needed — pickle on
disk is the protocol.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

_log = logging.getLogger("audit_mcp.semble_build")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a semble index for one repo")
    parser.add_argument("root_path", help="Source repo root")
    parser.add_argument("cache_path", help="Output .pkl path")
    parser.add_argument(
        "--model-dir", default=None,
        help="Local potion-code-16M dir; defaults to ~/.semble-models/potion-code-16M",
    )
    args = parser.parse_args()

    root_path = args.root_path
    cache_path = Path(args.cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    model_dir = args.model_dir
    if model_dir is None:
        env_dir = os.environ.get("AUDIT_MCP_SEMBLE_MODEL_DIR", "")
        if env_dir:
            model_dir = env_dir
        else:
            default = Path.home() / ".semble-models" / "potion-code-16M"
            if default.is_dir():
                model_dir = str(default)

    # semble 0.5.x ``from_path`` takes a ``model_path`` (a local model dir OR
    # a Hugging Face name) and loads the StaticModel itself; a local dir
    # avoids a network fetch. This replaces the old model=StaticModel(...)
    # argument that 0.2.x used.
    model_path = (
        model_dir if (model_dir and Path(model_dir).is_dir())
        else "minishlab/potion-code-16M"
    )

    try:
        from semble import SembleIndex
    except ImportError as exc:
        print(f"semble import failed: {exc}", file=sys.stderr)
        return 2

    t0 = time.time()
    try:
        sidx = SembleIndex.from_path(root_path, model_path=model_path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"semble build failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    print(f"semble built in {time.time() - t0:.1f}s", file=sys.stderr)

    # Persist via semble's own on-disk format -- ``save`` writes a directory
    # (bm25_index, chunks.json, metadata.json, semantic_index). Replaces the
    # old raw pickle, which no longer round-trips a 0.5.x SembleIndex (its
    # vicinity semantic backend is not plain-pickle-safe). ``load_from_disk``
    # on the parent side reads this directory back.
    t0 = time.time()
    try:
        sidx.save(cache_path)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"semble save failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5
    print(f"semble saved in {time.time() - t0:.1f}s to {cache_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Trailmark MCP — code graph server wrapping Trail of Bits Trailmark."""
from __future__ import annotations

__version__ = "0.1.0"

# Apply vendor monkey-patches at import time. See _vendor_patches for
# the rationale per patch. Kept as a separate module so the patch list
# stays inspectable and easy to revert if upstream lands the fix.
from audit_mcp._vendor_patches import apply_all as _apply_vendor_patches  # noqa: E402

_apply_vendor_patches()

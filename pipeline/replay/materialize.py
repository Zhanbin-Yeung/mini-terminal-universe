"""Write a replay record's E0 into a directory for stage 2 (agentic completion).

Only files with observed content are written; path-only files are never
filled with invented content. Everything the completion agent should know
about (including path-only and partial files) goes into the inventory.
"""
from __future__ import annotations

import json
import os
import posixpath

DEFAULT_POLICY = {
    "include_external": False,     # files outside the workspace root (e.g. /tmp, /etc)
    "include_uncertain": False,    # origin unconfirmed (first seen after an opaque command); 17/30 real on the sample
    "include_low_confidence": True,  # content read after an opaque command that may have changed it
    "write_partial": True,         # write partial contents (prefixes, ranges, gapped)
}


def select_entries(record: dict, policy: dict | None = None) -> list[dict]:
    pol = {**DEFAULT_POLICY, **(policy or {})}
    out = []
    for e in record.get("e0", []):
        if e["scope"] != "workspace" and not pol["include_external"]:
            continue
        if e["origin"] == "uncertain" and not pol["include_uncertain"]:
            continue
        if e["confidence"] == "low" and not pol["include_low_confidence"] and e["content"] is not None:
            e = {**e, "content": None, "completeness": "path_only"}
        out.append(e)
    return out


def _target(root_dir: str, ws_root: str, path: str) -> str:
    """Workspace files go under root_dir/<relative path>; external ones under root_dir/_external/<abs>."""
    if path == ws_root or path.startswith(ws_root.rstrip("/") + "/"):
        rel = posixpath.relpath(path, ws_root)
        return os.path.join(root_dir, *rel.split("/"))
    return os.path.join(root_dir, "_external", *path.lstrip("/").split("/"))


def materialize(record: dict, dir: str, policy: dict | None = None, inventory_name: str | None = None) -> list[dict]:
    """Write E0 into `dir` (mapped so that dir == workspace root, e.g. /app).

    Returns the inventory: one item per selected E0 entry with path, completeness,
    whether it was written, and partial details. If `inventory_name` is given the
    inventory is also written as JSON next to `dir` (never inside it, so it does
    not pollute the workspace).
    """
    pol = {**DEFAULT_POLICY, **(policy or {})}
    ws_root = record.get("workspace_root") or "/app"
    root_dir = os.path.abspath(dir)
    os.makedirs(root_dir, exist_ok=True)
    for d in record.get("e0_dirs", []):
        if d == ws_root or d.startswith(ws_root.rstrip("/") + "/"):
            os.makedirs(_target(root_dir, ws_root, d), exist_ok=True)
    inventory = []
    for e in select_entries(record, pol):
        written = False
        tgt = _target(root_dir, ws_root, e["path"])
        if not os.path.abspath(tgt).startswith(root_dir + os.sep):
            continue  # defensive: never escape the target directory
        content = e["content"]
        if content is not None and (e["completeness"] == "full" or pol["write_partial"]):
            if os.path.isdir(tgt):
                continue
            os.makedirs(os.path.dirname(tgt), exist_ok=True)
            with open(tgt, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
                f.write(content)
            written = True
        inventory.append({
            "path": e["path"],
            "completeness": e["completeness"],
            "partial_kind": e.get("partial_kind"),
            "start_line": e.get("start_line"),
            "written": written,
            "size": (e.get("meta") or {}).get("size"),
            "origin": e["origin"],
            "exact": e.get("exact"),
            "whitespace_sensitive": bool(e.get("whitespace_sensitive")),
        })
    if inventory_name:
        with open(os.path.join(os.path.dirname(root_dir), inventory_name), "w") as f:
            json.dump(inventory, f, indent=1)
    return inventory

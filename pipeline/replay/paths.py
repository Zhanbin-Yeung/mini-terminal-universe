"""Path normalization shared by the replay modules."""
from __future__ import annotations

import posixpath


def norm(p: str) -> str:
    """normpath, but also collapse a leading '//' (POSIX lets normpath keep it).

    Joining find/ls output onto a root of '/' would otherwise yield '//app/x', which
    breaks scope checks and de-duplication.
    """
    p = posixpath.normpath(p)
    if p.startswith("//"):
        p = "/" + p.lstrip("/")
    return p

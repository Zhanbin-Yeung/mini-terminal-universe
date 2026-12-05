"""The random env subset that gets Single-WS, the verifier and R1+ (u < 0.5). Dependency-free on purpose.

An env is in the p-subset iff u(key) < p, with u = sha256(key + SALT) mapped to [0, 1). Subsets are nested
(p=0.25 is a subset of p=0.5) and independent of run order. The salt is fixed: changing it changes the subset.
"""
from __future__ import annotations

import hashlib

SALT = "mtu-m3-v1"


def u_of(key: str) -> float:
    return int(hashlib.sha256((key + SALT).encode()).hexdigest()[:16], 16) / 16 ** 16

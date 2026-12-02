"""Unit-normalising, one way everywhere (float32, contiguous)."""

from __future__ import annotations

import torch


def unit(x: torch.Tensor) -> torch.Tensor:
    """x / ‖x‖ as float32. A zero vector has no direction: ValueError."""
    x = x.float()
    n = x.norm()
    if n == 0:
        raise ValueError("cannot normalise a zero vector")
    return (x / n).contiguous()


def unit_rows(m: torch.Tensor) -> torch.Tensor:
    """Each row / its norm (float32); all-zero rows stay zero (e.g. unused lens atoms)."""
    m = m.float()
    n = m.norm(dim=-1, keepdim=True)
    return (m / torch.where(n > 0, n, torch.ones_like(n))).contiguous()

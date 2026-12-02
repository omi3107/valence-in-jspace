"""Where a lens layer's residual lives (`lens.hook`, set by the pilot P4; spec 04).

The Backend reads and edits block OUTPUTS only. `block_output`: layer l = output of block l.
`block_input`: the input of block l = the output of block l - 1 (layer 0 has none).
Every stage (pilot, h1, h2, erases) uses these helpers, so they never disagree.
"""

from __future__ import annotations

from vibecheck.config import lookup

HOOKS = ("block_output", "block_input")


def hook_of(config) -> str:
    hook = lookup(config, "lens.hook", hint=" (set after the pilot)")
    check(hook)
    return hook


def check(hook: str) -> None:
    if hook not in HOOKS:
        raise ValueError(f"unknown lens.hook {hook!r}; expected one of {HOOKS}")


def read_block(layer: int, hook: str) -> int | None:
    """The block whose output holds layer `layer`'s residual under `hook`; None if there is none."""
    check(hook)
    block = layer - 1 if hook == "block_input" else layer
    return block if block >= 0 else None


def residual_blocks(layers: list[int], hook: str) -> dict[int, int]:
    """{lens layer: block whose OUTPUT we read}. Refuses a layer with no block (block_input at 0)."""
    out = {layer: read_block(layer, hook) for layer in layers}
    if any(b is None for b in out.values()):
        raise ValueError("lens.hook = block_input has no residual at lens layer 0 (no previous block)")
    return out
